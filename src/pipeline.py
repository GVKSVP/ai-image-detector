"""Unattended stage-2 pipeline: wait -> finish downloads -> manifest -> train on everything -> evaluate.

python -m src.pipeline

Runs as its own process so it survives the Claude Code chat closing. Each step is resumable,
so if the PC restarts, just start it again: finished downloads, the manifest and trained epochs are kept.
Logs: reports/pipeline.log (this script), reports/train_v2.log (+ .err.log), reports/eval_v2.log.
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

PY = sys.executable
DOWNLOADS = ["openfake", "openfake_more", "openfake_test", "openfake_reddit"]  # src.download_data names
# finished shards expected per data/raw/<folder>/.done (openfake_more writes into openfake: 20 + 8)
EXPECTED = {"openfake": 28, "openfake_test": 2, "openfake_reddit": 1}
STAGE1_BEST = "checkpoints/best.pt"
CONFIG = "configs/config.yaml"
LOG = Path("reports/pipeline.log")


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def python_cmdlines():
    """Command lines of running python processes, without touching them."""
    if os.name != "nt":
        out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
        return [l for l in out.splitlines() if "python" in l]
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]


def running(module):
    return any(f"-m {module}" in c or f"-m\" \"{module}" in c or f'"{module}"' in c for c in python_cmdlines())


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


def main():
    LOG.parent.mkdir(exist_ok=True)
    log("pipeline started")

    # 1) wait for stage-1 training and the downloads that are already running
    while running("src.train") or running("src.download_data"):
        time.sleep(60)
    log("no training or download running")

    # 2) finish any download that didn't complete (download_data skips finished shards; up to 3 tries)
    for attempt in range(3):
        if all(shards_done(f) >= n for f, n in EXPECTED.items()):
            break
        log(f"downloads incomplete {({f: shards_done(f) for f in EXPECTED})}, downloading (attempt {attempt + 1})")
        run(["-m", "src.download_data", *DOWNLOADS], "download_pipeline.log")
    for f, n in EXPECTED.items():
        log(f"{f}: {shards_done(f)}/{n} shards done")
        if shards_done(f) < n:
            log(f"STOP: {f} download incomplete")
            return 1

    # 3) manifest + label sanity check
    if run(["-m", "src.build_manifest"], "build_manifest_v2.log") != 0:
        log("STOP: build_manifest failed")
        return 1
    df = pd.read_csv("data/manifest.csv")
    of = df[df.source.str.startswith("openfake")]
    folder = of.path.str.rsplit("/", n=2).str[-2]
    wrong = of[folder.str.startswith("real_") != (of.binary == 0)]
    if len(of) == 0 or len(wrong):
        log(f"STOP: OpenFake label check failed ({len(of)} rows, {len(wrong)} with folder/label mismatch)")
        return 1
    log(f"manifest: {len(df):,} images; OpenFake {len(of):,} (label check OK)")

    # 4) stage-2 training (resume if it was interrupted)
    if Path("checkpoints/v2/last.pt").exists():
        args = ["-m", "src.train", CONFIG, "--resume"]  # continue the interrupted stage-2 run
    else:
        args = ["-m", "src.train", CONFIG, "--init-from", STAGE1_BEST]
    if run(args, "train_v2.log", {"TQDM_MININTERVAL": "30"}) != 0:
        log("STOP: training failed (see reports/train_v2.err.log); rerun `python -m src.pipeline` to resume")
        return 1

    # 5) evaluation of the stage-2 model
    rc = run(["-m", "src.evaluate", CONFIG], "eval_v2.log")
    log("pipeline finished" if rc == 0 else "STOP: evaluation failed")
    return rc


if __name__ == "__main__":
    sys.exit(main())
