"""Download all datasets from Hugging Face and extract images to disk.

Layout written:  data/raw/<source>/<split>/<generator-or-real-or-fake>/<n>.<ext>
Image bytes are written exactly as stored (never re-encoded), so compression
artifacts are preserved. Each parquet shard is deleted after extraction.

python -m src.download_data            # all datasets
python -m src.download_data cifake     # just one
"""
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# hf-xet (the Rust downloader) crashes on Windows with OS error 1450 "Insufficient
# system resources" and then hangs. Plain HTTP downloads are slower but reliable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

RAW = Path("data/raw")
# Where parquet shards are downloaded before extraction. Override with DOWNLOAD_TMP if a
# previous run left a stuck process holding a lock in the default folder.
TMP = Path(os.environ.get("DOWNLOAD_TMP", "data/_tmp"))

# name -> (repo, shard prefixes to fetch, split rename, function(row) -> folder name)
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
}


def ext_of(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    return ".img"


def extract(shard: Path, out_root: Path, split: str, folder_of, start: int) -> int:
    pf = pq.ParquetFile(shard)
    n = start
    for batch in pf.iter_batches(batch_size=256):
        for r in batch.to_pylist():
            img = r["image"]
            b = img["bytes"] if isinstance(img, dict) else img
            if not b:
                continue
            d = out_root / split / folder_of(r)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{n:07d}{ext_of(b)}").write_bytes(b)
            n += 1
    return n


def fetch(name: str):
    repo, prefixes, rename, folder_of = DATASETS[name]
    out = RAW / name
    done_dir = out / ".done"
    done_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.endswith(".parquet") and f.startswith(prefixes))
    counter = sum(1 for _ in out.rglob("*") if _.is_file() and _.parent != done_dir)
    for i, f in enumerate(files, 1):
        marker = done_dir / Path(f).name
        if marker.exists():
            continue
        split = Path(f).name.split("-")[0]
        split = rename.get(split, split)
        print(f"[{name}] {i}/{len(files)} downloading {f}", flush=True)
        local = Path(hf_hub_download(repo, f, repo_type="dataset", local_dir=TMP / name))
        before = counter
        counter = extract(local, out, split, folder_of, counter)
        local.unlink()
        marker.touch()
        print(f"[{name}]   extracted {counter - before:,} images (total {counter:,})", flush=True)
    shutil.rmtree(TMP / name, ignore_errors=True)
    print(f"[{name}] DONE", flush=True)


if __name__ == "__main__":
    for n in (sys.argv[1:] or DATASETS):
        fetch(n)
