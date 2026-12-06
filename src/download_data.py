"""Download all datasets from Hugging Face and extract images to disk.

Layout written:  data/raw/<source>/<split>/<generator-or-real-or-fake>/<shard>_<n>.<ext>
Image bytes are written exactly as stored (never re-encoded), so compression
artifacts are preserved. Each parquet shard is deleted after extraction.

python -m src.download_data            # all datasets
python -m src.download_data cifake     # just one
python -m src.download_data openfake openfake_test openfake_reddit   # the OpenFake subsets
python -m src.download_data openfake --from-end
    # a 2nd process that takes shards from the END of the list; shard claims keep the two apart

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


def _model_folder(r) -> str:  # fake-only sets labeled per image (Rapidata pairs, CommunityForensics)
    return _safe(r.get("model") or r.get("model_name"))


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
    # ---- Stage 3: fakes of the generators stage 2 caught least (Recraft, Ideogram, FLUX.2, Midjourney) ----
    # Rapidata human-preference sets (CDLA-permissive-2.0): every row holds 2 images, each labeled with
    # its model (image1/model1, image2/model2); ~half are the set's own model, the rest ~20 other generators.
    "rapidata_recraft": ("Rapidata/Recraft-v3-24-7-25_t2i_human_preference", ("data/train-",), {},
                         _model_folder, {"data/train-": 20}),
    "rapidata_ideogram": ("Rapidata/Ideogram-V2_t2i_human_preference", ("data/train-",), {},
                          _model_folder, {"data/train-": 30}),
    "rapidata_flux2": ("Rapidata/Flux-2-pro_t2i_human_preference", ("data/train-",), {},
                       _model_folder, {"data/train-": 15}),
    "rapidata_mj": ("Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3", ("data/train",), {},
                    _model_folder, {"data/train": 8}),
    # CommunityForensics commercial (CC-BY-4.0): Midjourney 5.2/6.1, Ideogram, Firefly, Imagen 3, DALL-E 2/3,
    # FLUX. 2 files of 5.6 / 10.9 GB, one row group each (read as a stream, see extract).
    "cf_commercial": ("OwensLab/CommunityForensics", ("data/commercial/",), {}, _model_folder),
    # More OpenFake train shards: more real photos (LAION, Pexels) to balance the new fakes above.
    "openfake_more2": ("ComplexDataLab/OpenFake", ("core/train-",), {}, _openfake_folder, lambda f: _openfake_more2(f)),
}

# Datasets written into another dataset's folder. Stage-3 fakes go into OpenFake's folder (source "openfake"),
# so training balances them against OpenFake's real photos and MatchJpeg uses those photos' JPEG qualities.
OUT_DIR = {"openfake_more": "openfake", "openfake_more2": "openfake", "rapidata_recraft": "openfake",
           "rapidata_ideogram": "openfake", "rapidata_flux2": "openfake", "rapidata_mj": "openfake",
           "cf_commercial": "openfake"}
OPENFAKE_MORE = 8  # extra OpenFake train shards on top of the first 20 (~5.7 GB on disk each)
OPENFAKE_MORE2 = 6  # stage 3: 6 more, never overlapping the 28 above

# Only these columns are read while extracting (OpenFake also has long prompt/metadata columns).
NEEDED_COLUMNS = {"image", "label", "model", "generator", "image_data", "model_name",
                  "image1", "image2", "model1", "model2"}


def ext_of(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    return ".img"


def _images(r: dict):
    """(image, row) pairs of one parquet row: one image, or two for paired sets (image1/model1, image2/model2)."""
    if "image1" in r:
        for k in ("1", "2"):
            yield r[f"image{k}"], {**r, "model": r[f"model{k}"]}
    else:
        yield r.get("image") or r.get("image_data"), r


def extract(shard: Path, out_root: Path, split: str, folder_of, prefix: str) -> int:
    """Write every image of a parquet shard as <prefix>_<n>.<ext>; returns the image count."""
    # buffer_size: read the file as a stream, so a shard stored as one huge row group (CommunityForensics:
    # 10.9 GB) is not loaded into RAM at once; small batches keep RAM low (images are ~1-2 MB)
    pf = pq.ParquetFile(shard, buffer_size=1 << 24, pre_buffer=False)
    cols = [c for c in pf.schema_arrow.names if c in NEEDED_COLUMNS]
    n = 0
    for batch in pf.iter_batches(batch_size=16, columns=cols):
        for row in batch.to_pylist():
            for img, r in _images(row):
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


def _openfake_more2(files):
    """OPENFAKE_MORE2 more OpenFake train shards, none of them among the 28 already used."""
    used = set(pick_evenly(files, {"core/train-": 20})) | set(_openfake_more(files))
    extra = [f for f in pick_evenly(files, {"core/train-": 40}) if f not in used]
    n = min(OPENFAKE_MORE2, len(extra))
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


def lfs_sha256(sibling):
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    return lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)


def fetch(name: str, from_end=False):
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
        # stage-3 sets share OpenFake's folder: their names start with the dataset name, so neither the
        # markers nor the image files can collide with OpenFake's (which keep their old names)
        tag = Path(f).stem if name.startswith("openfake") else f"{name}-{Path(f).stem}"
        marker = done_dir / f"{tag}.parquet"
        state = marker_state(marker)
        if state == "stale":  # a crashed run claimed it: redo (same file names, so no duplicates)
            print(f"[{name}] {i}/{len(files)} was left unfinished by a stopped process, redoing", flush=True)
            marker.unlink(missing_ok=True)
        elif state != "missing":
            continue
        # disk guard: the shard and its extracted images both exist until the shard is deleted, plus a margin
        need, free = 2 * nbytes.get(f, 0) + 10e9, shutil.disk_usage(out).free
        if free < need:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise SystemExit(f"[{name}] STOPPED before {f}: {free / 1e9:.1f} GB free on disk, "
                             f"{need / 1e9:.1f} GB needed. Free some space and run again (finished shards are kept).")
        if not claim(marker):
            continue
        try:
            split = re.match(r"[a-z]*", Path(f).name).group(0) or "train"  # train-..., train_0001-..., HFCF_... (no split)
            split = rename.get(split, split)
            print(f"[{name}] {i}/{len(files)} downloading {f}", flush=True)
            local = download(repo, f, tmp_dir, sha.get(f))
            n = extract(local, out, split, folder_of, tag)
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
    names = [a for a in argv if not a.startswith("--")]
    for n in (names or DATASETS):
        fetch(n, from_end="--from-end" in argv)
