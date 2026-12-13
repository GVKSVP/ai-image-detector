"""Second expert: a small CNN that reads an image's finest pixel noise at its native resolution.

Why: the main model (CLIP ViT) sees the image resized to 224 px. Many generator traces (upsampling
patterns, the missing camera sensor noise, VAE decoder texture) live in the finest pixels, and resizing
wipes them out. This expert never resizes (except images smaller than its crop): it high-pass filters
the pixels (fixed SRM-style filters, as in steganalysis) and a ResNet-18 reads the residual. The two
models make different mistakes, and a logistic regression fitted on val ("stacking") combines them.

python -m src.expert train [config]                    -> expert.checkpoint (default checkpoints/expert/best.pt)
python -m src.expert fuse  [config] [main checkpoint]  -> fits the combination on the val logits of the main
       model's whole-image scan (cache from `src.calibrate --scan`) and writes it into <main>.calib.json
       under "expert". It is only switched on ("use": true) if it beats the main model alone on val.
python -m src.expert fuse [config] [main checkpoint] --split test [--sources a,b]   report only
python -m src.expert fuse [config] [main checkpoint] --wild   fit on the val set + the in-the-wild val set
       (`src.calibrate --scan --wild`); on only if it gains >= 0.002 AUC on the wild part and loses nothing
       on the standard part.

Training yields the GPU: if a `src.train` or `src.build_manifest` process starts (the stage pipeline), it
saves its state and exits; `train` again resumes.
"""
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.augment import TEST_CONDITIONS, MatchJpeg, RandomCorruption, apply_condition
from src.data import ManifestDataset, balanced_sampler, open_rgb, real_jpeg_qualities

DEFAULTS = {"backbone": "resnet18.a1_in1k", "crop": 256, "batch_size": 64, "epochs": 4, "steps_per_epoch": 3000,
            "lr": 1e-3, "weight_decay": 0.05, "robust_aug_prob": 0.5, "num_workers": 4, "val_per_source": 1500,
            "checkpoint": "checkpoints/expert/best.pt", "last_checkpoint": "checkpoints/expert/last.pt"}
YIELD_TO = ("src.train", "src.build_manifest")  # the stage pipeline's GPU / memory heavy steps
CHECK_EVERY = 300  # steps between checks for those


def config(cfg_path) -> dict:
    cfg = yaml.safe_load(open(cfg_path))
    return {**DEFAULTS, **(cfg.get("expert") or {})}, cfg


# ------------------------------------------------------------------ model
def highpass_bank() -> torch.Tensor:
    """3 fixed high-pass filters per color channel: horizontal and vertical 2nd order, and the SRM 'KV'."""
    h = np.zeros((5, 5), np.float32)
    h[2, 1:4] = [1, -2, 1]
    kv = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12
    k = np.stack([h / 2, h.T / 2, kv])  # (3, 5, 5)
    return torch.from_numpy(np.concatenate([k] * 3))[:, None]  # (9, 1, 5, 5): groups=3, 3 filters per channel


class NoiseExpert(nn.Module):
    def __init__(self, backbone=DEFAULTS["backbone"], pretrained=True):
        super().__init__()
        self.register_buffer("hp", highpass_bank())
        self.norm = nn.BatchNorm2d(9)
        self.net = timm.create_model(backbone, pretrained=pretrained, in_chans=9, num_classes=1)

    def forward(self, x):  # x: RGB in 0..1
        r = F.conv2d(x * 255, self.hp, padding=2, groups=3).clamp(-8, 8)  # truncate: edges matter less than noise
        return self.net(self.norm(r)).squeeze(1)


def load_expert(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = NoiseExpert(ck["backbone"], pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


# ------------------------------------------------------------------ pixels
def _fit_min(img: Image.Image, crop: int) -> Image.Image:
    """Images smaller than the crop are scaled up (the only resizing this expert does)."""
    w, h = img.size
    if min(w, h) >= crop:
        return img
    s = crop / min(w, h)
    return img.resize((max(crop, round(w * s)), max(crop, round(h * s))), Image.BICUBIC)


def expert_views(img: Image.Image, crop: int) -> list:
    """Inference: the center and the 4 corners at native resolution, as tensors (0..1)."""
    img = _fit_min(img, crop)
    w, h = img.size
    boxes = [((w - crop) // 2, (h - crop) // 2), (0, 0), (w - crop, 0), (0, h - crop), (w - crop, h - crop)]
    return [TF.to_tensor(img.crop((x, y, x + crop, y + crop))) for x, y in boxes]


class NativeCrop:
    """Training / validation transform: corruptions (train), then a native-resolution crop. Picklable."""

    def __init__(self, crop, train, robust_p=0.5):
        self.crop, self.train = crop, train
        self.corrupt = RandomCorruption(robust_p) if train else None

    def __call__(self, img):
        if self.corrupt:
            img = self.corrupt(img)
        img = _fit_min(img, self.crop)
        w, h, c = *img.size, self.crop
        x, y = (random.randint(0, w - c), random.randint(0, h - c)) if self.train else ((w - c) // 2, (h - c) // 2)
        img = img.crop((x, y, x + c, y + c))
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return TF.to_tensor(img)


# ------------------------------------------------------------------ training
def _yield_now():
    from src.pipeline import busy
    b = busy(YIELD_TO)
    return bool(b)  # None (can't list processes) does not stop training


def _save(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    for _ in range(20):  # Windows: antivirus can block the rename for a moment
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(3)
    print(f"WARNING: could not rename {tmp} -> {path}; the new file stays as {tmp}", flush=True)


@torch.no_grad()
def _validate(model, loader, device, sources):
    from sklearn.metrics import roc_auc_score
    model.eval()
    z, y = [], []
    for x, yb, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            z.append(model(x.to(device, non_blocking=True)).float().cpu())
        y.append(yb)
    z, y = torch.cat(z).numpy(), torch.cat(y).numpy()
    out = {"auc": float(roc_auc_score(y, z)), "acc": float(((z > 0) == y).mean()), "per_source": {}}
    for s in sorted(set(sources)):
        k = sources == s
        if len(set(y[k])) == 2:
            out["per_source"][s] = round(float(roc_auc_score(y[k], z[k])), 4)
    model.train()
    return out


def train(cfg_path="configs/stage3.yaml"):
    ec, cfg = config(cfg_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(cfg["data"]["manifest"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    va = pd.concat(g.sample(min(len(g), ec["val_per_source"]), random_state=0) for _, g in va.groupby("source"))
    va = va.reset_index(drop=True)
    quals = real_jpeg_qualities(tr) if cfg["train"].get("match_png_jpeg", True) else {}
    n = ec["steps_per_epoch"] * ec["batch_size"]
    train_loader = DataLoader(
        ManifestDataset(tr, NativeCrop(ec["crop"], True, ec["robust_aug_prob"]), match_jpeg=MatchJpeg(quals) if quals else None),
        batch_size=ec["batch_size"], sampler=balanced_sampler(tr, cfg["data"]["source_weights"], n),
        num_workers=ec["num_workers"], pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(
        ManifestDataset(va, NativeCrop(ec["crop"], False), match_jpeg=MatchJpeg(quals, deterministic=True) if quals else None),
        batch_size=ec["batch_size"] * 2, num_workers=min(2, ec["num_workers"]), pin_memory=True)
    print(f"expert {ec['backbone']} crop {ec['crop']} | train {len(tr):,} | val {len(va):,} | {device}", flush=True)

    model = NoiseExpert(ec["backbone"], pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=ec["lr"], weight_decay=ec["weight_decay"])
    total, warm = ec["epochs"] * ec["steps_per_epoch"], 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    epoch, step, best = 0, 0, -1.0
    if Path(ec["last_checkpoint"]).exists():
        st = torch.load(ec["last_checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
        epoch, step, best = st["epoch"], st["step"], st["best"]
        print(f"resume: epoch {epoch + 1}, step {step}, best val AUC {best:.4f}", flush=True)
    meta = {"backbone": ec["backbone"], "crop": ec["crop"]}

    def save_last(e, s):
        _save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
               "scaler": scaler.state_dict(), "epoch": e, "step": s, "best": best, **meta}, ec["last_checkpoint"])

    bce = nn.BCEWithLogitsLoss()
    model.train()
    while epoch < ec["epochs"]:
        t0, run = time.time(), 0.0
        for x, yb, _ in train_loader:
            if step >= ec["steps_per_epoch"]:
                break
            x, yb = x.to(device, non_blocking=True), yb.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = bce(model(x).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
            step += 1
            if step % CHECK_EVERY == 0:
                print(f"epoch {epoch + 1}/{ec['epochs']} step {step}/{ec['steps_per_epoch']} loss {run:.3f} "
                      f"{step / (time.time() - t0):.2f} it/s", flush=True)
                if _yield_now():
                    save_last(epoch, step)
                    print("the stage pipeline started training / building the manifest: state saved, stopping "
                          "(run `python -m src.expert train` again to resume)", flush=True)
                    return 2
        v = _validate(model, val_loader, device, va.source.values)
        print(f"epoch {epoch + 1}: val AUC {v['auc']:.4f} acc {v['acc']:.4f} per source {v['per_source']}", flush=True)
        if v["auc"] > best:
            best = v["auc"]
            _save({"model": model.state_dict(), "epoch": epoch + 1, "val": v, **meta}, ec["checkpoint"])
            print(f"  saved best -> {ec['checkpoint']}", flush=True)
        epoch, step = epoch + 1, 0
        save_last(epoch, step)
    print(f"done: best val AUC {best:.4f}", flush=True)
    return 0


# ------------------------------------------------------------------ combination with the main model
class _ExpertSet(Dataset):
    def __init__(self, paths, conds, crop):
        self.paths, self.conds, self.crop = list(paths), list(conds), crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = apply_condition(open_rgb(self.paths[i]), self.conds[i], self.paths[i])
            return torch.stack(expert_views(img, self.crop)), True
        except Exception:
            return torch.zeros(5, 3, self.crop, self.crop), False


@torch.no_grad()
def expert_logits(model, crop, paths, conds, device, workers=4):
    out = []
    for x, _ in DataLoader(_ExpertSet(paths, conds, crop), batch_size=16, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            z = model(x.view(-1, *x.shape[2:]).to(device)).float().view(len(x), -1).mean(1)
        out.append(z.cpu())
    return torch.cat(out).numpy()


def fuse(cfg_path="configs/config.yaml", main_ckpt=None, split="val", sources=None, wild=False):
    import json

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    from src.calibrate import choose_band, fit_modes, print_modes, sigmoid

    ec, cfg = config(cfg_path)
    main_ckpt = main_ckpt or cfg["train"]["checkpoint"]
    calib_path = Path(main_ckpt).with_suffix(".calib.json")
    calib = json.loads(calib_path.read_text())
    tb = calib["scan"]["binary_temperature"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_expert(ec["checkpoint"], device)
    stamp = np.array([str(Path(ec["checkpoint"]).resolve()), str(ck.get("epoch")), str(ck.get("val", {}).get("auc"))])

    def load_set(tag):  # the main model's cached scan logits + the expert's logits on the same images
        cache = Path(main_ckpt).with_suffix(f".{split}{tag}_scan_logits.npz")
        if not cache.exists():
            raise SystemExit(f"needs {cache}: run python -m src.calibrate {cfg_path} {main_ckpt} --scan"
                             + (" --wild --sources openfake" if tag else "")
                             + (" --split test --sources ..." if split == "test" else ""))
        d = dict(np.load(cache, allow_pickle=False))
        if sources:
            k = np.isin(d["source"], sources)
            d = {key: v[k] for key, v in d.items()}
        ecache = Path(main_ckpt).with_suffix(f".{split}{tag}_expert_logits.npz")
        old = np.load(ecache) if ecache.exists() else None
        if old is not None and "stamp" in old and np.array_equal(old["stamp"], stamp) and np.array_equal(old["path"], d["path"]):
            return d, old["logit"]  # same images, same expert checkpoint
        print(f"expert on {len(d['path'])} images ...", flush=True)
        ze = expert_logits(model, ck["crop"], d["path"], d["condition"], device)
        np.savez(ecache, logit=ze, path=d["path"], stamp=stamp)
        return d, ze

    d, ze = load_set("")
    d["subset"] = np.full(len(d["path"]), "standard")
    if wild:
        # --wild: also the in-the-wild val set (src.calibrate --wild); the fit uses both, each is judged alone
        dw, zw = load_set("_wild")
        dw["subset"] = np.full(len(dw["path"]), "wild")
        keys = ("logit", "binary", "source", "path", "condition", "subset")
        d = {k: np.concatenate([d[k], dw[k]]) for k in keys}
        d["source"] = np.where(d["subset"] == "wild", np.char.add(d["source"].astype(str), "_wild"), d["source"])
        ze = np.concatenate([ze, zw])
    y, zm = d["binary"].astype(int), d["logit"]
    X = np.stack([zm, ze], 1)

    def rates(p, yy):  # AI caught at 1/3/5% of reals flagged
        r = {}
        for f in (0.01, 0.03, 0.05):
            thr = np.quantile(p[yy == 0], 1 - f)
            r[f"caught_at_{int(f * 100)}pct_reals"] = round(float((p[yy == 1] > thr).mean()), 4)
        return r

    def report(p_main, p_fused, label):
        rows = {}
        for s in ["overall"] + sorted(set(d["source"])):
            k = np.ones(len(y), bool) if s == "overall" else d["source"] == s
            if len(set(y[k])) < 2:
                continue
            rows[s] = {"auc_main": round(float(roc_auc_score(y[k], p_main[k])), 4),
                       "auc_fused": round(float(roc_auc_score(y[k], p_fused[k])), 4),
                       "auc_expert": round(float(roc_auc_score(y[k], ze[k])), 4),
                       "main": rates(p_main[k], y[k]), "fused": rates(p_fused[k], y[k])}
            r = rows[s]
            print(f"{label}{s:16s} AUC main {r['auc_main']:.4f} | expert alone {r['auc_expert']:.4f} | fused {r['auc_fused']:.4f}"
                  f" | AI caught at 3% reals flagged: {r['main']['caught_at_3pct_reals']:.3f} -> {r['fused']['caught_at_3pct_reals']:.3f}")
        return rows

    p_main = sigmoid(zm / tb)
    if split == "test":
        ex = calib.get("expert")
        if not ex:
            raise SystemExit(f"{calib_path} has no expert section: run the fit on val first")
        p_f = sigmoid(X @ np.array(ex["weights"]) + ex["bias"])
        report(p_main, p_f, "test ")
        folders = pd.Series([Path(x).parent.name for x in d["path"]])
        t = pd.DataFrame({"folder": folders, "y": y, "main": p_main, "fused": p_f})
        thr_m, thr_f = (np.quantile(t[c][t.y == 0], 0.97) for c in ("main", "fused"))
        g = t[t.y == 1].groupby("folder").agg(n=("y", "size"), main=("main", lambda v: (v > thr_m).mean()),
                                               fused=("fused", lambda v: (v > thr_f).mean()))
        print("\nAI caught per generator at 3% reals flagged (main -> fused):")
        print(g.to_string(float_format=lambda v: f"{v:.2f}"))
        if ex.get("modes"):
            print("\nAlert levels with the expert (cut-offs fitted on val):")
            print_modes(ex["modes"], p_f, y, label="  ")
        return
    lr = LogisticRegression(C=10.0)
    p_cv = cross_val_predict(lr, X, y, cv=5, method="predict_proba")[:, 1]  # honest: each image scored by a fit without it
    rows = report(p_main, p_cv, "val (5-fold) ")
    lr.fit(X, y)
    band, band_stats = choose_band(p_cv, y)
    gain = rows["overall"]["auc_fused"] - rows["overall"]["auc_main"]
    use = gain >= 0.002
    if wild:  # on with the in-the-wild set only if it gains there and costs nothing on the standard val
        subs = {}
        for sub in ("standard", "wild"):
            k = d["subset"] == sub
            subs[sub] = float(roc_auc_score(y[k], p_cv[k]) - roc_auc_score(y[k], p_main[k]))
            print(f"val (5-fold) {sub:8s} AUC gain {subs[sub]:+.4f}")
        gain = subs["wild"]
        use = subs["wild"] >= 0.002 and subs["standard"] >= 0.0
        rows["subset_gain"] = {k: round(v, 4) for k, v in subs.items()}
    calib["expert"] = {"checkpoint": Path(ec["checkpoint"]).as_posix(), "expert_epoch": ck.get("epoch"),
                       "weights": [float(w) for w in lr.coef_[0]], "bias": float(lr.intercept_[0]),
                       "uncertain_band": band, "modes": fit_modes(p_cv, y, band), "use": bool(use),
                       "val_auc_gain": round(gain, 4),
                       "metrics": {"val_cv": rows, "band": band_stats}}
    calib_path.write_text(json.dumps(calib, indent=2))
    print(f"weights main {lr.coef_[0][0]:.3f}, expert {lr.coef_[0][1]:.3f}, bias {lr.intercept_[0]:.3f}; "
          f"band {band}; val AUC gain {gain:+.4f} -> {'ON' if use else 'off (not better enough)'}; wrote {calib_path}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("train", "fuse"):
        sys.exit(__doc__)
    opts = {k: a[a.index(k) + 1] for k in ("--split", "--sources") if k in a}
    pos = [x for x in a[1:] if not x.startswith("--") and x not in opts.values()]
    if a[0] == "train":
        sys.exit(train(*pos[:1]))
    fuse(*pos[:2], split=opts.get("--split", "val"),
         sources=opts["--sources"].split(",") if "--sources" in opts else None, wild="--wild" in a)
