"""Train the detector.

python -m src.train                              # fresh run (configs/config.yaml)
python -m src.train configs/config.yaml --resume # continue after an interruption
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.augment import MatchJpeg
from src.data import ManifestDataset, balanced_sampler, build_transforms, real_jpeg_qualities
from src.labels import IGNORE
from src.model import Detector


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, ys, gp, gy = [], [], [], []
    for x, yb, yg in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            lb, lg = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(lb.float()).cpu()); ys.append(yb)
        gp.append(lg.argmax(1).cpu()); gy.append(yg)
    p, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    g, t = torch.cat(gp).numpy(), torch.cat(gy).numpy()
    known = t != IGNORE
    return {
        "acc": float(((p > 0.5) == y).mean()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "gen_acc": float((g[known] == t[known]).mean()) if known.any() else float("nan"),
    }


def main(cfg_path="configs/config.yaml", resume=False):
    cfg = yaml.safe_load(open(cfg_path))
    tc, mc, dc = cfg["train"], cfg["model"], cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    df = pd.read_csv(dc["manifest"])
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    if len(val_df) > 20000:  # keep validation quick
        val_df = val_df.groupby("source", group_keys=False).apply(lambda g: g.sample(min(len(g), 5000), random_state=0))
    print(f"train {len(train_df):,} | val {len(val_df):,} | device {device}")

    model = Detector(mc["backbone"], mc["pretrained"], mc["dropout"]).to(device)
    dcfg = model.data_config()
    mean, std, size = dcfg["mean"], dcfg["std"], tc["image_size"]

    # Remove the PNG-vs-JPEG shortcut (GenImage: real = JPEG, fake = PNG). See augment.MatchJpeg.
    quals = real_jpeg_qualities(train_df) if tc.get("match_png_jpeg", True) else []
    if quals:
        qs = sorted(quals)
        print(f"match_png_jpeg: PNGs get JPEG quality drawn from {len(qs)} real photos "
              f"(min {qs[0]}, median {qs[len(qs) // 2]}, max {qs[-1]})")
    train_match, val_match = (MatchJpeg(quals), MatchJpeg(quals, deterministic=True)) if quals else (None, None)

    n_samples = tc["steps_per_epoch"] * tc["batch_size"]
    train_loader = DataLoader(
        ManifestDataset(train_df, build_transforms(size, mean, std, True, tc["robust_aug_prob"]),
                        match_jpeg=train_match),
        batch_size=tc["batch_size"], sampler=balanced_sampler(train_df, dc["source_weights"], n_samples),
        num_workers=tc["num_workers"], pin_memory=True, drop_last=True, persistent_workers=tc["num_workers"] > 0)
    val_loader = DataLoader(ManifestDataset(val_df, build_transforms(size, mean, std, False), match_jpeg=val_match),
                            batch_size=tc["batch_size"] * 2, num_workers=tc["num_workers"], pin_memory=True)

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": tc["lr_backbone"]},
        {"params": list(model.binary_head.parameters()) + list(model.gen_head.parameters()), "lr": tc["lr_heads"]},
    ], weight_decay=tc["weight_decay"])
    total = tc["epochs"] * tc["steps_per_epoch"]
    warm = min(500, total // 10)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(ignore_index=IGNORE, label_smoothing=0.05)

    # ---- Resume (python -m src.train <config> --resume) ----
    # Prefers the full-state checkpoint (last.pt: model + optimizer + scheduler + scaler).
    # Falls back to the weights-only best checkpoint: then the LR schedule is fast-forwarded
    # and a short re-warmup lets the fresh optimizer settle.
    last_path = tc.get("last_checkpoint") or str(Path(tc["checkpoint"]).with_name(Path(tc["checkpoint"]).stem + "_last.pt"))
    start_epoch, best, offset, rewarm, state = 0, -1.0, 0, 0, None
    if resume:
        src = last_path if Path(last_path).exists() else tc["checkpoint"]
        state = torch.load(src, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        start_epoch = state["epoch"]
        best = state.get("best", val_score(state["val"]))
        if "optimizer" not in state:
            offset, rewarm = start_epoch * tc["steps_per_epoch"], 200
        print(f"resume: {src} after epoch {start_epoch} (best score {best:.4f}, "
              f"{'full state' if 'optimizer' in state else 'weights only, LR fast-forwarded + 200-step re-warmup'})")

    def lr_factor(s):
        g = s + offset  # global step across the whole run
        f = (g + 1) / warm if g < warm else 0.5 * (1 + math.cos(math.pi * (g - warm) / (total - warm)))
        return f * min(1.0, (s + 1) / rewarm) if rewarm else f

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    if state is not None and "optimizer" in state:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
    state = None  # free memory

    meta = {"backbone": mc["backbone"], "image_size": size, "mean": mean, "std": std, "png_jpeg_qualities": quals}
    Path(tc["checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, tc["epochs"]):
        model.train()
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{tc['epochs']}")
        for x, yb, yg in bar:
            x, yb, yg = x.to(device, non_blocking=True), yb.to(device), yg.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                lb, lg = model(x)
                loss = bce(lb.float(), yb)
                if (yg != IGNORE).any():
                    loss = loss + tc["gen_loss_weight"] * ce(lg.float(), yg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            bar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{sched.get_last_lr()[0]:.2e}")

        m = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}: val {m}")
        score = val_score(m)
        if score > best:
            best = score
            save_atomic({"model": model.state_dict(), **meta, "val": m, "epoch": epoch + 1}, tc["checkpoint"])
            print(f"  saved best -> {tc['checkpoint']}")
        # full state every epoch, so an interrupted run loses at most one epoch
        save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), **meta, "val": m, "epoch": epoch + 1, "best": best}, last_path)
        print(f"  saved resume state -> {last_path}")
    print("training finished")


def val_score(m):
    """Model selection score: real/fake AUC plus half the generator accuracy."""
    return m["auc"] + 0.5 * (m["gen_acc"] if not math.isnan(m["gen_acc"]) else 0)


def save_atomic(obj, path):
    """Write to a temp file, then rename, so a crash mid-save never leaves a broken checkpoint."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(*args[:1], resume="--resume" in sys.argv)
