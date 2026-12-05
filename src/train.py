"""Train the detector.  python -m src.train"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import ManifestDataset, balanced_sampler, build_transforms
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


def main(cfg_path="configs/config.yaml"):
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

    n_samples = tc["steps_per_epoch"] * tc["batch_size"]
    train_loader = DataLoader(
        ManifestDataset(train_df, build_transforms(size, mean, std, True, tc["robust_aug_prob"])),
        batch_size=tc["batch_size"], sampler=balanced_sampler(train_df, dc["source_weights"], n_samples),
        num_workers=tc["num_workers"], pin_memory=True, drop_last=True, persistent_workers=tc["num_workers"] > 0)
    val_loader = DataLoader(ManifestDataset(val_df, build_transforms(size, mean, std, False)),
                            batch_size=tc["batch_size"] * 2, num_workers=tc["num_workers"], pin_memory=True)

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": tc["lr_backbone"]},
        {"params": list(model.binary_head.parameters()) + list(model.gen_head.parameters()), "lr": tc["lr_heads"]},
    ], weight_decay=tc["weight_decay"])
    total = tc["epochs"] * tc["steps_per_epoch"]
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(ignore_index=IGNORE, label_smoothing=0.05)

    best = -1.0
    Path(tc["checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(tc["epochs"]):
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
            bar.set_postfix(loss=f"{loss.item():.3f}")

        m = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}: val {m}")
        score = m["auc"] + 0.5 * (m["gen_acc"] if not math.isnan(m["gen_acc"]) else 0)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "backbone": mc["backbone"], "image_size": size,
                        "mean": mean, "std": std, "val": m, "epoch": epoch + 1}, tc["checkpoint"])
            print(f"  saved best -> {tc['checkpoint']}")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
