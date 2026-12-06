"""Teach the detector a new generator from a few example images, without retraining.

Put 10-50 images of one generator in data/custom_generators/<name>/ (one folder per generator) and
reload (API: POST /generators/reload, or restart). Every image becomes a fingerprint: the model's
768-number description of it (the backbone features both heads read). An upload then "matches" a
custom generator when its fingerprint is close enough to that generator's average fingerprint.

How close is "close enough" is set per generator so that false matches stay rare: the cutoff is the
higher of
  - the 10th percentile of the examples' own similarity (each left out of the average in turn), and
  - the 99th percentile of reference images' similarity (real photos + known generators, stored in
    <checkpoint>.refs.npz by `python -m src.fingerprints build-refs`), so at most ~1% of them match.
Without a reference file only the first rule applies (looser): the API reports that in /generators.

python -m src.fingerprints build-refs [config] [checkpoint] [--per-class 150]
"""
import sys
from pathlib import Path

import numpy as np

CUSTOM_DIR = Path("data/custom_generators")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_IMAGES = 8
SELF_PCT, REF_PCT = 10, 99


def _unit(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def refs_path(ckpt_path) -> Path:
    return Path(ckpt_path).with_suffix(".refs.npz")


class FingerprintBank:
    """embed(list of image bytes) -> (n, d) array of features, from the predictor's model."""

    def __init__(self, embed, ckpt_path, root=CUSTOM_DIR):
        self.embed, self.root, self.items = embed, Path(root), {}
        p = refs_path(ckpt_path)
        self.refs = _unit(np.load(p)["features"]) if p.exists() else None

    def reload(self) -> dict:
        items, skipped = {}, {}
        for d in sorted(p for p in self.root.glob("*") if p.is_dir()) if self.root.exists() else []:
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
            if len(files) < MIN_IMAGES:
                skipped[d.name] = f"{len(files)} images, needs at least {MIN_IMAGES}"
                continue
            e = _unit(self.embed([f.read_bytes() for f in files]))
            proto = _unit(e.mean(0))
            # leave-one-out: each example against the average of the others (no self-similarity bonus)
            loo = _unit(e.sum(0, keepdims=True) - e)
            own = np.sum(e * loo, 1)
            cut = float(np.percentile(own, SELF_PCT))
            ref_cut = float(np.percentile(self.refs @ proto, REF_PCT)) if self.refs is not None else None
            items[d.name] = {"proto": proto, "threshold": max(cut, ref_cut or -1.0), "n": len(files),
                             "self_cut": round(cut, 4), "ref_cut": None if ref_cut is None else round(ref_cut, 4)}
        self.items = items
        return self.summary(skipped)

    def summary(self, skipped=None) -> dict:
        return {"folder": self.root.as_posix(), "reference_file": self.refs is not None,
                "generators": {k: {"images": v["n"], "threshold": round(v["threshold"], 4)} for k, v in self.items.items()},
                **({"skipped": skipped} if skipped else {})}

    def match(self, feature):
        """Best custom generator for one image: {name, similarity, threshold, match}, or None if there are none."""
        if not self.items:
            return None
        f = _unit(feature)
        best = max(self.items, key=lambda k: float(f @ self.items[k]["proto"]))
        sim, thr = float(f @ self.items[best]["proto"]), self.items[best]["threshold"]
        return {"name": best, "similarity": round(sim, 4), "threshold": round(thr, 4), "match": sim >= thr}


def build_refs(cfg="configs/config.yaml", ckpt="checkpoints/v2/best.pt", per_class=150):
    """Reference fingerprints: real photos and every known generator from the val split, saved beside the checkpoint."""
    import pandas as pd
    import yaml

    from src.predictor import Predictor

    m = pd.read_csv(yaml.safe_load(open(cfg))["data"]["manifest"])
    v = m[m.split == "val"]
    pick = v.groupby(["binary", "generator"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), per_class), random_state=0))
    pred = Predictor(ckpt)
    feats = pred.embed([open(p, "rb").read() for p in pick.path])
    np.savez_compressed(refs_path(ckpt), features=feats.astype(np.float16),
                        binary=pick.binary.values, generator=pick.generator.values)
    print(f"{len(pick)} reference fingerprints -> {refs_path(ckpt)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] != "build-refs":
        sys.exit(__doc__)
    per = int(a[a.index("--per-class") + 1]) if "--per-class" in a else 150
    build_refs(*[x for x in a[1:] if not x.startswith("--") and x != str(per)], per_class=per)
