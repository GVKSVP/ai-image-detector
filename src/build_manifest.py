"""Scan all datasets once and write one CSV: path, binary, generator, source, split.

Expected layout (created by src.download_data):
    data/raw/<source>/<split>/<folder>/<image>
where <folder> is "real", "fake" (generator unknown) or a generator name (SD14, Midjourney, BigGAN...).
Your own test set: data/raw/own_test/<generator-or-real>/<image>   (always split = test)

Run:  python -m src.build_manifest
"""
import hashlib
import os
from pathlib import Path

import pandas as pd
import yaml

from src.labels import GEN_TO_IDX, IGNORE, generator_from_name

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".img"}
SPLITS = {"train": "train", "val": "val", "validation": "val", "test": "test"}
# Folders left out: "tiny-random-*" are random-weight test models in OpenFake (pure noise, not real generators).
SKIP_FOLDER_PREFIXES = ("tiny-random",)


def skipped(folder: Path) -> bool:
    return folder.name.lower().startswith(SKIP_FOLDER_PREFIXES)


def _hash(path: str, head_only: bool) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        if head_only:
            h.update(f.read(1 << 16))
        else:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
    return h.hexdigest()


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Exact duplicate files (identical bytes, in or across datasets) are kept once.
    Why: a training image that is also a test image inflates the test score, and the same file labeled
    both real and fake is contradictory. The copy kept is the one in test, else val, else train; if the
    copies disagree on real/fake, all are dropped. Cheap: only files with an equal size are read."""
    size = df.path.map(os.path.getsize)
    if not size.duplicated().any():
        return df
    cand = df[size.duplicated(keep=False)].assign(size=size)
    cand["head"] = cand.path.map(lambda p: _hash(p, head_only=True))
    cand = cand[cand.duplicated(["size", "head"], keep=False)]
    big = cand["size"] > (1 << 16)  # files up to 64 KB are fully covered by the head hash
    cand["key"] = cand["head"]
    cand.loc[big, "key"] = cand.loc[big, "path"].map(lambda p: _hash(p, head_only=False))
    cand = cand[cand.duplicated(["size", "key"], keep=False)]
    if cand.empty:
        return df
    rank = cand.split.map({"test": 0, "val": 1, "train": 2})
    cand = cand.assign(rank=rank).sort_values(["size", "key", "rank"])
    groups = cand.groupby(["size", "key"])
    conflict = groups.binary.transform("nunique") > 1
    keep_first = ~cand.duplicated(["size", "key"], keep="first")
    drop = cand.index[conflict | ~keep_first]
    print(f"\nexact duplicates: {len(cand):,} files in {groups.ngroups:,} groups; dropping {len(drop):,} "
          f"({int(conflict.sum()):,} in groups with conflicting real/fake labels)")
    print(df.loc[drop].groupby(["source", "split"]).size().rename("dropped").to_string())
    return df.drop(index=drop)


def images(folder: Path):
    return (p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def auto_split(path: Path, val_pct: int) -> str:
    h = int(hashlib.md5(str(path).encode()).hexdigest(), 16) % 100
    return "val" if h < val_pct else "train"


def row(path, gen, source, split):
    return {"path": str(path).replace("\\", "/"),
            "binary": 0 if gen == "real" else 1,
            "generator": GEN_TO_IDX[gen] if gen else IGNORE,
            "source": source, "split": split}


def scan_source(name: str, root: Path, val_pct: int, test_only=False):
    if test_only:  # own_test/<generator>/img
        for d in (d for d in root.iterdir() if d.is_dir() and not skipped(d)):
            gen = generator_from_name(d.name)
            for p in images(d):
                yield row(p, gen, name, "test")
        return
    for split_dir in (d for d in root.iterdir() if d.is_dir() and d.name.lower() in SPLITS):
        split = SPLITS[split_dir.name.lower()]
        for gdir in (d for d in split_dir.iterdir() if d.is_dir() and not skipped(d)):
            gen = generator_from_name(gdir.name)
            for p in images(gdir):
                # sources without a val split get a deterministic 5% carved out of train
                s = auto_split(p, val_pct) if split == "train" and not (root / "val").exists() else split
                yield row(p, gen, name, s)


def main(cfg_path="configs/config.yaml"):
    cfg = yaml.safe_load(open(cfg_path))["data"]
    rows = []
    # feedback: images the app's users corrected ("Wrong?" buttons), saved by api/main.py /feedback
    for name in ("cifake", "genimage", "artifact", "kaggle", "openfake", "openfake_test", "openfake_reddit", "weak_test",
                 "real_test", "own_test", "feedback"):
        root = Path(cfg.get(name) or "")
        if not cfg.get(name) or not root.exists() or not any(root.iterdir()):
            print(f"[skip] {name}: {root} not found / empty")
            continue
        n0 = len(rows)
        rows.extend(scan_source(name, root, cfg["val_percent"], test_only=(name == "own_test")))
        print(f"[ok]   {name}: {len(rows) - n0:,} images")
    df = drop_duplicates(pd.DataFrame(rows)).reset_index(drop=True)
    Path(cfg["manifest"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg["manifest"], index=False)
    print("\nimages per source/split/binary:")
    print(df.groupby(["source", "split", "binary"]).size().unstack(fill_value=0).to_string())

    # Folder -> class mapping report, to check the name rules in src/labels.py
    names = {i: g for g, i in GEN_TO_IDX.items()} | {IGNORE: "unknown"}
    mp = (df.assign(folder=df.path.str.rsplit("/", n=2).str[-2], cls=df.generator.map(names))
            .groupby(["source", "folder", "binary", "cls"]).size().rename("images").reset_index())
    out = Path(cfg["manifest"]).with_name("generator_mapping.csv")
    mp.to_csv(out, index=False)
    print(f"\nfolder -> class mapping written to {out}")
    print("\nimages per generator class (train split):")
    print(df[df.split == "train"].generator.map(names).value_counts().to_string())


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
