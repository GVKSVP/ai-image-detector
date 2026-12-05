"""Download all datasets from Hugging Face and extract images to disk.

Layout written:  data/raw/<source>/<split>/<generator-or-real-or-fake>/<shard>_<n>.<ext>
Image bytes are written exactly as stored (never re-encoded), so compression
artifacts are preserved. Each parquet shard is deleted after extraction.

python -m src.download_data            # all datasets
python -m src.download_data cifake     # just one
python -m src.download_data openfake openfake_test openfake_reddit   # the OpenFake subsets
python -m src.download_data openfake --from-end --avoid-log data/download_openfake.log
    # helper: a 2nd process that takes shards from the END of the list and never touches the shard
    # that the process writing that log is downloading, so both run at once without duplicates

Speed: each shard is fetched with DOWNLOAD_PARTS (default 8) parallel HTTP range requests and
checked against its SHA-256 from the Hub. Resume: a shard counts as done when data/raw/<ds>/.done/<shard>
exists; a shard being worked on has a marker "claimed <pid>" (other processes skip it). Image names
start with the shard name, so re-extracting a shard after a crash overwrites instead of duplicating.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# hf-xet (the Rust downloader) crashes on Windows with OS error 1450 "Insufficient
# system resources" and then hangs. Plain HTTP downloads are used instead.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url

RAW = Path("data/raw")
# Where parquet shards are downloaded before extraction. Override with DOWNLOAD_TMP if a
# previous run left a stuck process holding a lock in the default folder.
TMP = Path(os.environ.get("DOWNLOAD_TMP", "data/_tmp"))
PARTS = int(os.environ.get("DOWNLOAD_PARTS", "8"))  # parallel HTTP connections per shard


def _safe(name) -> str:
    """Folder-safe generator name (OpenFake model strings like 'flux.1-dev', 'sd-1.5-dreamshaper')."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "")).strip("._") or "unknown"


def _openfake_folder(r) -> str:
    # reals -> real_<source> (laion, pexels, docci, imagenet); fakes -> the generator name
    return f"real_{_safe(r['model'])}" if r["label"] == "real" else _safe(r["model"])


# name -> (repo, shard prefixes to fetch, split rename, function(row) -> folder name[, {prefix: max shards}])
# A shard limit picks that many shards evenly spaced over the sorted list (OpenFake shards are shuffled,
# so any subset is a fair mix of real photos and generators).
DATASETS = {
    # CIFAKE: label 0 = FAKE (Stable Diffusion 1.4), 1 = REAL
    "cifake": ("dragonintelligence/CIFAKE-image-dataset", ("data/train-", "data/test-"), {},
               lambda r: "real" if r["label"] == 1 else "sd14"),
    # Tiny-GenImage: generator 0 = Real, 1..8 = ADM, BigGAN, GLIDE, Midjourney, SD14, SD15, VQDM, Wukong
    "genimage": ("TheKernel01/Tiny-GenImage", ("data/train-", "data/validation-"), {"validation": "val"},
                 lambda r: ["real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM",
                            "Wukong"][r["generator"]]),
    # ArtiFact subset: label 0 = ai (generator unknown), 1 = real
    "artifact": ("mvkvc/artifact-100k", ("data/train-", "data/test-"), {},
                 lambda r: "real" if r["label"] == 1 else "fake"),
    # Kaggle "AI vs Human generated images": label 1 = AI. Only train has labels.
    "kaggle": ("Ransaka/ai-vs-human-generated-dataset", ("data/train-",), {},
               lambda r: "fake" if r["label"] == 1 else "real"),
    # OpenFake (CC-BY-NC-4.0): modern generators (DALL-E 3, GPT-Image, Midjourney 6/7, Imagen, Flux, SDXL, SD3.5...).
    # label = "real"/"fake", model = generator name (or real source: laion, pexels, docci, imagenet).
    # 20 of 608 train shards (~4.5 GB, ~4k images each).
    "openfake": ("ComplexDataLab/OpenFake", ("core/train-",), {}, _openfake_folder, {"core/train-": 20}),
    # More OpenFake train shards (added for the stage-2 "best model" run): see _openfake_more. Written into
    # data/raw/openfake (same source as above, see OUT_DIR); file names never clash (they start with the shard name).
    "openfake_more": ("ComplexDataLab/OpenFake", ("core/train-",), {}, _openfake_folder, lambda f: _openfake_more(f)),
    # Test only: generators NOT in OpenFake train (held-out), reals from DOCCI + ImageNet. 2 of 13 shards.
    "openfake_test": ("ComplexDataLab/OpenFake", ("core/test-",), {}, _openfake_folder, {"core/test-": 2}),
    # Test only: in-the-wild images from Reddit (platform compression, unknown generators). 1 of 5 shards.
    "openfake_reddit": ("ComplexDataLab/OpenFake", ("reddit/test-",), {},
                        lambda r: "real" if r["label"] == "real" else "fake", {"reddit/test-": 1}),
}

# Datasets written into another dataset's folder (they are extra shards of the same source).
OUT_DIR = {"openfake_more": "openfake"}
OPENFAKE_MORE = 8  # extra OpenFake train shards on top of the first 20 (~5.7 GB on disk each)

# Only these columns are read while extracting (OpenFake also has long prompt/metadata columns).
NEEDED_COLUMNS = {"image", "label", "model", "generator"}


def ext_of(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    return ".img"


def extract(shard: Path, out_root: Path, split: str, folder_of, prefix: str) -> int:
    """Write every image of a parquet shard as <prefix>_<n>.<ext>; returns the image count."""
    pf = pq.ParquetFile(shard)
    cols = [c for c in pf.schema_arrow.names if c in NEEDED_COLUMNS]
    n = 0
    # small batches: OpenFake images average ~1-2 MB, keep RAM low while training runs
    for batch in pf.iter_batches(batch_size=32, columns=cols):
        for r in batch.to_pylist():
            img = r["image"]
            b = img["bytes"] if isinstance(img, dict) else img
            if not b:
                continue
            d = out_root / split / folder_of(r)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{prefix}_{n:05d}{ext_of(b)}").write_bytes(b)
            n += 1
    return n


def pick_evenly(files, limits):
    """Keep at most limits[prefix] shards per prefix, evenly spaced (deterministic). Other files are kept."""
    keep = [f for f in files if not any(f.startswith(p) for p in limits)]
    for p, n in limits.items():
        group = [f for f in files if f.startswith(p)]
        if n < len(group):
            group = [group[int(i * len(group) / n)] for i in range(n)]
        keep += group
    return sorted(keep)


def _openfake_more(files):
    """OPENFAKE_MORE extra OpenFake train shards that never overlap the first 20: the evenly spaced
    40-shard pick contains the 20-shard pick (every 2nd one), so the other 20 are new; take
    OPENFAKE_MORE of those, evenly spread over the whole list."""
    first = set(pick_evenly(files, {"core/train-": 20}))
    extra = [f for f in pick_evenly(files, {"core/train-": 40}) if f not in first]
    n = min(OPENFAKE_MORE, len(extra))
    return [extra[int(k * len(extra) / n)] for k in range(n)]


# ---------- fast, verified download ----------

def fast_download(repo: str, filename: str, dest: Path, sha256=None, parts=PARTS) -> Path:
    """Download one file with `parts` parallel HTTP range requests (the CDN limits speed per
    connection), retrying each range from where it stopped; then verify size and SHA-256."""
    url = hf_hub_url(repo, filename, repo_type="dataset")
    meta = get_hf_file_metadata(url)
    size, loc = meta.size, [meta.location]
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with open(part, "wb") as fh:
        fh.truncate(size)
    got, lock = [0], threading.Lock()

    def get_range(a, b):
        pos, err = a, None
        for attempt in range(10):
            try:
                with requests.get(loc[0], headers={"Range": f"bytes={pos}-{b}"}, stream=True, timeout=60) as r:
                    if r.status_code in (401, 403):  # signed CDN link expired: resolve a new one
                        loc[0] = get_hf_file_metadata(url).location
                        raise IOError(f"HTTP {r.status_code}")
                    if r.status_code != 206:
                        raise IOError(f"HTTP {r.status_code}")
                    with open(part, "r+b") as fh:
                        fh.seek(pos)
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                            pos += len(chunk)
                            with lock:
                                got[0] += len(chunk)
                if pos > b:
                    return
                err = IOError("connection closed early")
            except Exception as e:  # network hiccup: retry this range from `pos`
                err = e
            time.sleep(min(30, 2 ** attempt))
        raise IOError(f"bytes {a}-{b} failed at {pos}: {err}")

    step = -(-size // parts)
    ranges = [(a, min(a + step, size) - 1) for a in range(0, size, step)]
    t0, stop = time.time(), threading.Event()

    def progress():
        while not stop.wait(60):
            print(f"    {got[0] / 1e9:.2f}/{size / 1e9:.2f} GB, {got[0] / (time.time() - t0) / 1e6:.1f} MB/s", flush=True)

    threading.Thread(target=progress, daemon=True).start()
    try:
        with ThreadPoolExecutor(len(ranges)) as ex:
            list(ex.map(lambda ab: get_range(*ab), ranges))
    finally:
        stop.set()
    if part.stat().st_size != size or got[0] < size:
        raise IOError(f"incomplete download: {got[0]} of {size} bytes")
    if sha256:
        h = hashlib.sha256()
        with open(part, "rb") as fh:
            for blk in iter(lambda: fh.read(16 << 20), b""):
                h.update(blk)
        if h.hexdigest() != sha256:
            part.unlink()
            raise IOError("sha256 mismatch")
    os.replace(part, dest)
    secs = time.time() - t0
    print(f"    {size / 1e9:.2f} GB in {secs:.0f} s ({size / secs / 1e6:.1f} MB/s), "
          f"{'sha256 ok' if sha256 else 'no sha256 to check'}", flush=True)
    return dest


def download(repo: str, f: str, tmp_dir: Path, sha256=None) -> Path:
    try:
        return fast_download(repo, f, tmp_dir / f, sha256)
    except Exception as e:
        print(f"    fast download failed ({e}); falling back to hf_hub_download", flush=True)
        return Path(hf_hub_download(repo, f, repo_type="dataset", local_dir=tmp_dir))


# ---------- shard claims (several processes can work on one dataset) ----------

def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)  # signal 0 only checks that the process exists (never do this on Windows: it kills)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by another user
        return True
    return True


def marker_state(marker: Path) -> str:
    """'missing', 'done' (empty or 'done'; older versions write an empty file), 'claimed' (a live
    process works on it) or 'stale' (the claiming process is gone: the shard must be redone)."""
    if not marker.exists():
        return "missing"
    txt = marker.read_text(errors="ignore").strip()
    if not txt.startswith("claimed"):
        return "done"
    try:
        return "claimed" if _pid_alive(int(txt.split()[1])) else "stale"
    except (IndexError, ValueError):
        return "stale"


def claim(marker: Path) -> bool:
    """Atomically create the marker as 'claimed <pid>'. Older versions of this script only check
    that the marker exists, so they skip claimed shards too."""
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as fh:
        fh.write(f"claimed {os.getpid()}")
    return True


def other_current(log_path, name):
    """The shard file another process started last (= is working on, until its marker exists), from its log."""
    try:
        hits = re.findall(rf"\[{re.escape(name)}\] \d+/\d+ downloading (\S+)", Path(log_path).read_text(errors="ignore"))
    except OSError:
        return None
    return hits[-1] if hits else None


def lfs_sha256(sibling):
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    return lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)


def fetch(name: str, from_end=False, avoid_log=None):
    repo, prefixes, rename, folder_of, *opt = DATASETS[name]
    out = RAW / OUT_DIR.get(name, name)
    done_dir = out / ".done"
    done_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = TMP / (f"{name}_from_end" if from_end else name)  # never shared between processes
    siblings = HfApi().dataset_info(repo, files_metadata=True).siblings
    sha = {s.rfilename: lfs_sha256(s) for s in siblings}
    nbytes = {s.rfilename: s.size or 0 for s in siblings}
    files = sorted(f for f in sha if f.endswith(".parquet") and f.startswith(prefixes))
    if opt:
        files = opt[0](files) if callable(opt[0]) else pick_evenly(files, opt[0])
    order = list(enumerate(files, 1))
    if from_end:
        order.reverse()
    for i, f in order:
        marker = done_dir / Path(f).name
        state = marker_state(marker)
        if state == "stale":  # a crashed run claimed it: redo (same file names, so no duplicates)
            print(f"[{name}] {i}/{len(files)} was left unfinished by a stopped process, redoing", flush=True)
            marker.unlink(missing_ok=True)
        elif state != "missing":
            continue
        # The process writing avoid_log may be an older version that marks a shard only when it is
        # finished: never take the shard it is downloading. It checks the marker right before it logs
        # a shard, so after claiming, wait and look again in case it started this one just before us.
        if avoid_log and other_current(avoid_log, name) == f:
            continue
        # disk guard: the shard and its extracted images both exist until the shard is deleted, plus a margin
        need, free = 2 * nbytes.get(f, 0) + 10e9, shutil.disk_usage(out).free
        if free < need:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise SystemExit(f"[{name}] STOPPED before {f}: {free / 1e9:.1f} GB free on disk, "
                             f"{need / 1e9:.1f} GB needed. Free some space and run again (finished shards are kept).")
        if not claim(marker):
            continue
        if avoid_log:
            time.sleep(5)
            if other_current(avoid_log, name) == f:
                marker.unlink(missing_ok=True)
                continue
        try:
            split = Path(f).name.split("-")[0]
            split = rename.get(split, split)
            print(f"[{name}] {i}/{len(files)} downloading {f}", flush=True)
            local = download(repo, f, tmp_dir, sha.get(f))
            n = extract(local, out, split, folder_of, Path(f).stem)
            local.unlink()
            marker.write_text("done")
            print(f"[{name}]   extracted {n:,} images", flush=True)
        except BaseException:
            marker.unlink(missing_ok=True)  # release the claim so a rerun redoes this shard
            raise
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[{name}] DONE", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    avoid = argv[argv.index("--avoid-log") + 1] if "--avoid-log" in argv else None
    names = [a for a in argv if not a.startswith("--") and a != avoid]
    for n in (names or DATASETS):
        fetch(n, from_end="--from-end" in argv, avoid_log=avoid)
