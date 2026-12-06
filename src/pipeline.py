"""Unattended training pipeline: wait -> finish downloads -> manifest -> train -> evaluate -> calibrate -> report.

python -m src.pipeline [stage2|stage3]      (default stage3)

Runs as its own process so it survives the Claude Code chat closing. Every step is resumable: if the
PC restarts, start it again; finished downloads, the manifest and trained epochs are kept.
Only one pipeline may run at a time (two would both train): a second one exits at once.
Logs: reports/pipeline.log (this script), reports/download_pipeline.log, and per stage <tag> (v2, v3):
reports/build_manifest_<tag>.log, train_<tag>.log (+ .err.log), eval_<tag>.log, calibrate_<tag>.log.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

PY = sys.executable
STAGE2_DOWNLOADS = ["openfake", "openfake_more", "openfake_test", "openfake_reddit"]  # src.download_data names
STAGES = {
    # downloads, finished shards expected per data/raw/<folder>/.done, the model training starts from,
    # and where the evaluation goes (reports/ for stage 2, as before)
    "stage2": {"config": "configs/config.yaml", "tag": "v2", "downloads": STAGE2_DOWNLOADS,
               "expected": {"openfake": 28, "openfake_test": 2, "openfake_reddit": 1},
               "init_from": "checkpoints/best.pt", "eval_dir": "reports", "baseline": "reports/stage1"},
    # stage 3 writes its new sets into data/raw/openfake: 28 + 6 OpenFake, 20 + 30 + 15 + 8 Rapidata, 2 CF
    "stage3": {"config": "configs/stage3.yaml", "tag": "v3",
               "downloads": STAGE2_DOWNLOADS + ["openfake_more2", "rapidata_mj", "rapidata_ideogram",
                                                "rapidata_recraft", "rapidata_flux2", "cf_commercial"],
               "expected": {"openfake": 109, "openfake_test": 2, "openfake_reddit": 1},
               "init_from": "checkpoints/v2/best.pt", "eval_dir": "reports/v3", "baseline": "reports"},
}
WAIT_FOR = ("src.train", "src.download_data", "src.evaluate", "src.build_manifest", "src.calibrate",
            "src.expert")  # never overlap these
TRAIN_TRIES = 3
LOG = Path("reports/pipeline.log")


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def python_procs():
    """(pid, command line) of running python processes, without touching them; None if the query failed."""
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
                                  "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }"],
                                 capture_output=True, text=True, timeout=120).stdout
        else:
            out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    procs = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit() and (os.name == "nt" or "python" in cmd.lower()):
            procs.append((int(pid), cmd))
    # this pipeline is always in the list itself, so an empty list means the query failed
    return procs or None


def _runs(cmd, module):
    return re.search(rf'-m"?\s+"?{re.escape(module)}(?=[\s"]|$)', cmd) is not None


def busy(modules):
    """PIDs (not this process or its venv launcher) running `-m <module>`; None if processes can't be listed."""
    procs = python_procs()
    if procs is None:
        return None
    me = {os.getpid(), os.getppid()}
    return sorted({(m, pid) for pid, cmd in procs for m in modules if pid not in me and _runs(cmd, m)})


def run(args, log_name=None, env_extra=None):
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "60", **(env_extra or {})}
    log(f"run: python {' '.join(args)}" + (f"  (log reports/{log_name})" if log_name else ""))
    if log_name:
        with open(f"reports/{log_name}", "a", encoding="utf-8") as out, \
             open(f"reports/{log_name.replace('.log', '.err.log')}", "a", encoding="utf-8") as err:
            rc = subprocess.run([PY, "-u", *args], stdout=out, stderr=err, env=env).returncode
    else:
        rc = subprocess.run([PY, "-u", *args], env=env).returncode
    log(f"  exit code {rc}")
    return rc


def shards_done(folder):
    """Finished shards; a marker that says 'claimed <pid>' is a shard still (or never) being worked on."""
    d = Path("data/raw") / folder / ".done"
    if not d.exists():
        return 0
    return sum(1 for m in d.iterdir() if not m.read_text(errors="ignore").startswith("claimed"))


def main(stage="stage3"):
    st = STAGES[stage]
    CONFIG, tag, EXPECTED = st["config"], st["tag"], st["expected"]
    LOG.parent.mkdir(exist_ok=True)
    other = busy(["src.pipeline"])
    if other is None or other:
        log(f"another src.pipeline is running ({other}) or processes can't be listed: exiting "
            "(two pipelines would both train)")
        return 1
    log(f"pipeline started: {stage}")
    cfg = yaml.safe_load(open(CONFIG))

    # 1) wait until no training, download, manifest build or evaluation is running
    said = None
    while True:
        b = busy(WAIT_FOR)
        if b == []:
            break
        if b != said:
            log(f"waiting for: {b}" if b is not None else "waiting: can't list processes, retrying")
            said = b
        time.sleep(60)
    log("no training, download, manifest build or evaluation running")

    # 2) finish any download that didn't complete (download_data skips finished shards; up to 3 tries)
    for attempt in range(3):
        if all(shards_done(f) >= n for f, n in EXPECTED.items()):
            break
        log(f"downloads incomplete {({f: shards_done(f) for f in EXPECTED})}, downloading (try {attempt + 1}/3)")
        run(["-m", "src.download_data", *st["downloads"]], "download_pipeline.log")
    for f, n in EXPECTED.items():
        log(f"{f}: {shards_done(f)}/{n} shards done")
    if any(shards_done(f) < n for f, n in EXPECTED.items()):
        # e.g. no network or no disk space left: better a model trained on slightly less data than none
        log("WARNING: downloads still incomplete after 3 tries; training on the data that is on disk")
    log(f"disk free: {shutil.disk_usage('.').free / 1e9:.1f} GB")

    # 3) manifest + label sanity check (folders real_* / real hold real photos, every other folder fakes)
    if run(["-m", "src.build_manifest", CONFIG], f"build_manifest_{tag}.log") != 0:
        log(f"STOP: build_manifest failed (see reports/build_manifest_{tag}.err.log)")
        return 1
    df = pd.read_csv(cfg["data"]["manifest"])
    of = df[df.source.str.startswith("openfake")]
    folder = of.path.str.rsplit("/", n=2).str[-2]
    real_folder = folder.str.startswith("real_") | (folder == "real")
    wrong = of[real_folder != (of.binary == 0)]
    if len(of) == 0 or len(wrong):
        log(f"STOP: OpenFake label check failed ({len(of)} rows, {len(wrong)} with folder/label mismatch, "
            f"e.g. {wrong.path.head(3).tolist()})")
        return 1
    log(f"manifest: {len(df):,} images; OpenFake {len(of):,} (label check OK); "
        f"per source/split: {df.groupby(['source', 'split']).size().to_dict()}")

    # 4) training: resume if a run was interrupted, retry after a crash
    last = cfg["train"]["last_checkpoint"]
    for attempt in range(TRAIN_TRIES):
        if Path(last).exists():
            args = ["-m", "src.train", CONFIG, "--resume"]
        else:
            args = ["-m", "src.train", CONFIG, "--init-from", st["init_from"]]
        rc = run(args, f"train_{tag}.log", {"TQDM_MININTERVAL": "30"})
        if rc == 0:
            break
        log(f"training exited with code {rc} (try {attempt + 1}/{TRAIN_TRIES}); see reports/train_{tag}.err.log")
        time.sleep(120)
    else:
        log(f"STOP: training failed 3 times; fix the error, then rerun `python -m src.pipeline {stage}` to resume")
        return 1

    # 5) evaluation (one retry)
    ckpt = cfg["train"]["checkpoint"]
    for attempt in range(2):
        rc = run(["-m", "src.evaluate", CONFIG, ckpt, st["eval_dir"]], f"eval_{tag}.log")
        if rc == 0:
            break
    if rc != 0:
        log(f"WARNING: evaluation failed (see reports/eval_{tag}.err.log); calibrating anyway")

    # 6) confidence calibration for the app (fit on val -> <checkpoint>.calib.json, then a read-only report
    #    on the test sets). Not fatal: without the file the app uses the raw scores and threshold 0.5.
    calib = str(Path(ckpt).with_suffix(".calib.json"))
    if run(["-m", "src.calibrate", CONFIG, ckpt], f"calibrate_{tag}.log") == 0:
        run(["-m", "src.calibrate", CONFIG, ckpt, "--split", "test",
             "--sources", "openfake_test,openfake_reddit"], f"calibrate_{tag}.log")
        # the whole-image scan's own calibration (added to the same JSON), then its test report
        if run(["-m", "src.calibrate", CONFIG, ckpt, "--scan"], f"calibrate_{tag}.log") == 0:
            run(["-m", "src.calibrate", CONFIG, ckpt, "--scan", "--split", "test",
                 "--sources", "openfake_test,openfake_reddit"], f"calibrate_{tag}.log")
    else:
        log(f"WARNING: calibration failed (see reports/calibrate_{tag}.err.log); the app works without it")

    # 7) benchmark card, compared with the previous stage (pandas only, seconds)
    if rc == 0:
        run(["-m", "src.report", st["eval_dir"], "--calib", calib, "--baseline", st["baseline"],
             "--manifest", cfg["data"]["manifest"], "--title", f"Benchmark card ({stage})", "--readme-snippet"],
            f"report_{tag}.log")
    log("pipeline finished" if rc == 0 else "pipeline finished, but evaluation failed")
    return rc


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
