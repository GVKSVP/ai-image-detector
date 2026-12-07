"""Train the detector.

python -m src.train                              # fresh run (configs/config.yaml)
python -m src.train configs/config.yaml --resume # continue after an interruption
python -m src.train configs/config.yaml --init-from checkpoints/best.pt
    # new run that starts from a trained model's weights (fresh optimizer and LR schedule);
    # a checkpoint with fewer generator classes is fine: the generator head is grown

Recipe options (all optional, so older configs behave as before):
  model.drop_path           stochastic depth while training (randomly skips residual blocks); 0 = off
  train.ema_decay           keep an exponential moving average (EMA) of the weights; 0 = off. Every epoch the
                            raw and the EMA weights are validated in one pass and the better one can become best
  train.gen_class_balance   generator-loss class weights = (1 / class share in the sampled batches) ** this,
                            so rare generators count more; 0 = off. Model selection then uses the balanced
                            generator accuracy (mean recall over classes)
  train.no_decay_norm_bias  no weight decay on biases, norm layers, position embedding and class token
"""
import math
import os
import time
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
from src.labels import GENERATORS, IGNORE
from src.model import Detector, load_weights


def _metrics(p, y, g, t):
    known = t != IGNORE
    recalls = [float((g[known & (t == c)] == c).mean()) for c in np.unique(t[known])]
    return {
        "acc": float(((p > 0.5) == y).mean()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "gen_acc": float((g[known] == t[known]).mean()) if known.any() else float("nan"),
        # mean recall over the generator classes present: rare generators count as much as common ones
        "gen_bal_acc": float(np.mean(recalls)) if recalls else float("nan"),
    }


@torch.no_grad()
def evaluate_many(models, loader, device, sources=None):
    """Validate several models in one pass over the data (decoding images is the slow part).
    With `sources` (one per row, same order as the loader), adds acc/AUC per source."""
    for m in models:
        m.eval()
    probs, gens, ys, gy = [[] for _ in models], [[] for _ in models], [], []
    for x, yb, yg in loader:
        x = x.to(device, non_blocking=True)
        for k, m in enumerate(models):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                lb, lg = m(x)
            probs[k].append(torch.sigmoid(lb.float()).cpu())
            gens[k].append(lg.argmax(1).cpu())
        ys.append(yb)
        gy.append(yg)
    y, t = torch.cat(ys).numpy(), torch.cat(gy).numpy()
    out = []
    for k in range(len(models)):
        p, g = torch.cat(probs[k]).numpy(), torch.cat(gens[k]).numpy()
        res = _metrics(p, y, g, t)
        if sources is not None:
            s = np.asarray(sources)
            res["per_source"] = {
                src: {"acc": round(float(((p[s == src] > 0.5) == y[s == src]).mean()), 4),
                      "auc": round(float(roc_auc_score(y[s == src], p[s == src])), 4)
                      if len(np.unique(y[s == src])) > 1 else float("nan")}
                for src in sorted(set(s))}
        out.append(res)
    return out


def evaluate(model, loader, device):
    return evaluate_many([model], loader, device)[0]


def sampling_weights(df, source_weights):
    """Per-row sampling weight of balanced_sampler: each source its share, real/fake balanced inside it."""
    size = df.groupby(["source", "binary"])["path"].transform("size")
    return df.source.map(lambda s: source_weights.get(s, 1.0)).astype(float) / size


def generator_class_weights(df, source_weights, power):
    """(1 / share of each generator class in the sampled batches) ** power, mean 1 over the classes present."""
    w = sampling_weights(df, source_weights)
    known = df.generator != IGNORE
    share = w[known].groupby(df.generator[known]).sum()
    n = np.array([share.get(i, 0.0) for i in range(len(GENERATORS))])
    cw = np.where(n > 0, (n.sum() / np.maximum(n, 1e-12)) ** power, 0.0)
    cw = np.minimum(cw / cw[n > 0].mean(), 10.0)  # cap: a tiny class must not dominate the loss
    return cw


def param_groups(model, tc):
    """AdamW groups: backbone / heads, each with and (optionally) without weight decay.
    Without no_decay_norm_bias this is exactly the old 2-group layout, so old resume states still load."""
    no_decay_on = tc.get("no_decay_norm_bias", False)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "backbone" if name.startswith("backbone.") else "heads"
        nd = no_decay_on and (p.ndim <= 1 or "pos_embed" in name or "cls_token" in name or "reg_token" in name)
        groups.setdefault((part, nd), []).append(p)
    return [{"params": ps, "lr": tc["lr_backbone"] if part == "backbone" else tc["lr_heads"],
             "weight_decay": 0.0 if nd else tc["weight_decay"]}
            for (part, nd), ps in sorted(groups.items())]


def main(cfg_path="configs/config.yaml", resume=False, init_from=None):
    cfg = yaml.safe_load(open(cfg_path))
    tc, mc, dc = cfg["train"], cfg["model"], cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    df = pd.read_csv(dc["manifest"])
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    if len(val_df) > 20000:  # keep validation quick: at most 5000 per source
        val_df = pd.concat(g.sample(min(len(g), 5000), random_state=0) for _, g in val_df.groupby("source"))
    val_df = val_df.reset_index(drop=True)
    print(f"train {len(train_df):,} | val {len(val_df):,} | device {device} | {len(GENERATORS)} generator classes")
    recipe = {k: tc.get(k, 0) for k in ("ema_decay", "gen_class_balance", "no_decay_norm_bias")}
    recipe["drop_path"] = mc.get("drop_path", 0.0)
    print(f"recipe: {recipe} | epochs {tc['epochs']} x {tc['steps_per_epoch']} steps x batch {tc['batch_size']}")

    model = Detector(mc["backbone"], mc["pretrained"], mc["dropout"], num_generators=len(GENERATORS),
                     drop_path=recipe["drop_path"]).to(device)
    if init_from and not resume:
        print(f"init-from {init_from}: {load_weights(model, torch.load(init_from, map_location=device, weights_only=False))}")
    dcfg = model.data_config()
    mean, std, size = dcfg["mean"], dcfg["std"], tc["image_size"]

    # Remove the PNG/WebP-vs-JPEG shortcut (GenImage, OpenFake: reals JPEG, many fakes PNG). See augment.MatchJpeg.
    quals = real_jpeg_qualities(train_df) if tc.get("match_png_jpeg", True) else {}
    for source, qs in sorted(quals.items()):
        qs = sorted(qs)
        print(f"match_png_jpeg [{source}]: non-JPEG files get JPEG quality drawn from {len(qs)} real photos "
              f"(min {qs[0]}, median {qs[len(qs) // 2]}, max {qs[-1]})")
    train_match, val_match = (MatchJpeg(quals), MatchJpeg(quals, deterministic=True)) if quals else (None, None)

    n_samples = tc["steps_per_epoch"] * tc["batch_size"]
    train_loader = DataLoader(
        ManifestDataset(train_df, build_transforms(size, mean, std, True, tc["robust_aug_prob"]),
                        match_jpeg=train_match),
        batch_size=tc["batch_size"], sampler=balanced_sampler(train_df, dc["source_weights"], n_samples),
        num_workers=tc["num_workers"], pin_memory=True, drop_last=True, persistent_workers=tc["num_workers"] > 0)
    val_loader = DataLoader(ManifestDataset(val_df, build_transforms(size, mean, std, False), match_jpeg=val_match),
                            batch_size=tc["batch_size"] * 2, num_workers=tc.get("val_workers", tc["num_workers"]),
                            pin_memory=True)

    opt = torch.optim.AdamW(param_groups(model, tc), weight_decay=tc["weight_decay"],
                            fused=device == "cuda")  # fused: one CUDA kernel per step, faster
    total = tc["epochs"] * tc["steps_per_epoch"]
    warm = min(500, total // 10)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    gen_w = None
    if recipe["gen_class_balance"]:
        cw = generator_class_weights(train_df, dc["source_weights"], recipe["gen_class_balance"])
        print("generator loss class weights:", {g: round(float(v), 2) for g, v in zip(GENERATORS, cw)})
        gen_w = torch.tensor(cw, dtype=torch.float32, device=device)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(weight=gen_w, ignore_index=IGNORE, label_smoothing=0.05)

    # ---- Resume (python -m src.train <config> --resume) ----
    # Prefers the full-state checkpoint (last.pt: model + EMA + optimizer + scheduler + scaler).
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

    ema = None
    if recipe["ema_decay"]:
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=recipe["ema_decay"], use_warmup=True, warmup_power=0.75)
        if state is not None and state.get("ema") is not None:
            ema.module.load_state_dict(state["ema"])
            print("resume: EMA weights restored")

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

    meta = {"backbone": mc["backbone"], "image_size": size, "mean": mean, "std": std, "png_jpeg_qualities": quals,
            "generators": GENERATORS, "recipe": recipe}
    Path(tc["checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, tc["epochs"]):
        model.train()
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{tc['epochs']}")
        for i, (x, yb, yg) in enumerate(bar):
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
            if ema is not None:
                ema.update(model, step=epoch * tc["steps_per_epoch"] + i)
            bar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{sched.get_last_lr()[0]:.2e}")

        models = [model] + ([ema.module] if ema is not None else [])
        results = evaluate_many(models, val_loader, device, val_df.source.values)
        scores = [val_score(r) for r in results]
        k = int(np.argmax(scores))
        chosen, which = results[k], ("raw", "ema")[k]
        per_source = chosen.pop("per_source")
        print(f"epoch {epoch + 1}: val {chosen} [{which} weights]")
        if ema is not None:
            print(f"  raw score {scores[0]:.4f} | ema score {scores[1]:.4f}")
        print(f"  per source: {per_source}")
        if scores[k] > best:
            best = scores[k]
            save_atomic({"model": models[k].state_dict(), **meta, "val": chosen, "epoch": epoch + 1,
                         "weights": which}, tc["checkpoint"])
            print(f"  saved best -> {tc['checkpoint']} ({which} weights)")
        # full state every epoch, so an interrupted run loses at most one epoch
        save_atomic({"model": model.state_dict(), "ema": ema.module.state_dict() if ema is not None else None,
                     "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                     **meta, "val": chosen, "epoch": epoch + 1, "best": best}, last_path)
        print(f"  saved resume state -> {last_path}", flush=True)
    print("training finished")


def val_score(m):
    """Model selection score: real/fake AUC plus half the (balanced, if available) generator accuracy."""
    g = m.get("gen_bal_acc", m["gen_acc"])
    if g is None or math.isnan(g):
        g = m["gen_acc"]
    return m["auc"] + 0.5 * (g if not math.isnan(g) else 0)


def save_atomic(obj, path):
    """Write to a temp file, then rename, so a crash mid-save never leaves a broken checkpoint.
    On Windows the rename can fail for a moment ("Access is denied") while antivirus scans the
    freshly written file, so retry for up to a minute; if it still fails, keep the .tmp and go on
    training instead of crashing (this crash ended stage 1 at epoch 5 on 2026-12-05)."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(3)
    print(f"  WARNING: could not replace {path} (file locked); the new checkpoint is in {tmp}", flush=True)


if __name__ == "__main__":
    import sys
    argv = sys.argv[1:]
    init = argv[argv.index("--init-from") + 1] if "--init-from" in argv else None
    args = [a for a in argv if not a.startswith("--") and a != init]
    main(*args[:1], resume="--resume" in argv, init_from=init)
