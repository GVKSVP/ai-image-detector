"""Confidence calibration: make "93% AI" mean 93%, and learn when to say "Uncertain" / "unknown generator".

python -m src.calibrate [cfg] [ckpt] [--per-source 2000] [--device cuda|cpu] [--workers 4]
                        [--out PATH] [--cache PATH] [--refit] [--split val|test] [--sources a,b] [--scan]

Fit mode (--split val, default): runs the model on up to N val images per source, fits
  * Tb  binary temperature   p_ai = sigmoid(logit / Tb)
  * Tg  generator temperature probs = softmax(logits / Tg)
  * uncertain_band [lo, hi]  calibrated p_ai inside it -> "Uncertain"
  * unknown_generator_below u  top AI-class probability (renormalized over the 7 AI classes) below it
                               -> "unknown generator"
and writes <ckpt>.calib.json (or --out).
Eval mode (--split test --sources openfake_test,openfake_reddit): reads that JSON, never changes it, and
reports calibrated metrics + how often attributions of unseen generators fall below u.

--scan: the same for the whole-image scan (src.data.scan_views: center crop, mirror, 3x3 grid of tiles;
  the logits are averaged over the 11 views). Averaging makes logits less extreme, so the scan needs its
  own temperatures and band: fit mode adds them to the JSON under "scan" (the rest stays as it was);
  eval mode reports with them.

ckpt may be an ensemble spec (<name>.ens.json, see src.model): its members' logits are averaged.

Logits are cached in an .npz, so --refit (no model, no images) re-fits instantly.

Images go through exactly what the app does (open_rgb + eval transforms, no MatchJpeg). About half get
one fixed corruption from TEST_CONDITIONS (picked by a hash of the path), because people upload
recompressed / resized images and the confidence must hold for those too.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.augment import TEST_CONDITIONS, apply_condition
from src.data import build_transforms, open_rgb, scan_views
from src.labels import IGNORE
from src.model import checkpoint_identity, load_detector

CORRUPTED_SHARE = 0.5      # share of images that get a corruption
MAX_BAND_COVERAGE = 0.06   # the "Uncertain" band may cover at most this share of images
BAND_ACC_BELOW = 0.80      # ...and only counts while accuracy inside the band stays below this
KEEP_CORRECT = 0.95        # u keeps this share of correctly attributed images above it
THRESHOLD = 0.5


def _hash01(path: str, salt: str) -> float:
    return int(hashlib.md5((salt + path).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def condition_for(path: str) -> str:
    """Deterministic: 'clean' for half the files, else one of the other fixed conditions."""
    if _hash01(path, "c") >= CORRUPTED_SHARE:
        return "clean"
    others = [c for c in TEST_CONDITIONS if c != "clean"]
    return others[int(_hash01(path, "k") * len(others)) % len(others)]


class CondDataset(Dataset):
    def __init__(self, df, tf, scan_size=None):
        self.paths, self.conds, self.tf, self.scan = list(df.path), list(df.condition), tf, scan_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = apply_condition(open_rgb(self.paths[i]), self.conds[i], self.paths[i])
            if self.scan:
                return torch.stack([self.tf(v) for v in scan_views(img, self.scan)]), True
            return self.tf(img), True
        except Exception as e:  # unreadable file: flagged and dropped later
            print(f"WARNING: unreadable image skipped: {self.paths[i]} ({type(e).__name__})", flush=True)
            return torch.zeros(*((11,) if self.scan else ()), 3, 224, 224), False


@torch.no_grad()
def collect(model, df, tf, device, workers, scan_size=None):
    bs = 8 if scan_size else 32  # a scan batch holds 11 views per image
    dl = DataLoader(CondDataset(df, tf, scan_size), batch_size=bs, num_workers=workers)
    lb, lg, ok = [], [], []
    for n, (x, good) in enumerate(dl):
        views = x.shape[1] if x.dim() == 5 else 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            b, g = model(x.view(-1, *x.shape[-3:]).to(device))
        b, g = b.float().view(len(good), views).mean(1), g.float().view(len(good), views, -1).mean(1)
        lb.append(b.cpu()); lg.append(g.cpu()); ok.append(good)
        if n % (80 if scan_size else 20) == 0:
            print(f"  {min((n + 1) * bs, len(df))}/{len(df)}", flush=True)
    return torch.cat(lb).numpy(), torch.cat(lg).numpy(), torch.cat(ok).numpy()


# ---------- metrics ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll_binary(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def ece(conf, correct, bins=15):
    """Expected calibration error on the confidence of the predicted class."""
    edges = np.linspace(0.5, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - correct[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def binary_metrics(p, y):
    if len(y) == 0:
        return {}
    pred = p >= THRESHOLD
    conf = np.where(pred, p, 1 - p)
    return {"n": int(len(y)), "nll": nll_binary(p, y), "brier": float(((p - y) ** 2).mean()),
            "ece": ece(conf, pred == y), "acc": float((pred == y).mean()),
            "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None}


def fit_temperature(nll_of_t):
    r = minimize_scalar(lambda lt: nll_of_t(np.exp(lt)), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def ai_attribution(logits, tg):
    """Probabilities over the 7 AI classes (class 0 = real removed), renormalized."""
    p = softmax(logits / tg)[:, 1:]
    p = p / p.sum(1, keepdims=True)
    return p.argmax(1) + 1, p.max(1)


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [{"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int((idx == b).sum()),
             "mean_p": float(p[idx == b].mean()), "frac_ai": float(y[idx == b].mean())}
            for b in range(bins) if (idx == b).any()]


def youden_threshold(p, y):
    if len(set(y)) < 2:
        return None
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def choose_band(p, y):
    """Widest symmetric band around THRESHOLD that covers <= MAX_BAND_COVERAGE of images while the
    accuracy inside it is < BAND_ACC_BELOW (it is the zone where the model is close to a coin flip)."""
    best = (0.0, 0.0, None)
    for w in np.arange(0.01, 0.5, 0.01):
        inside = (p >= THRESHOLD - w) & (p <= THRESHOLD + w)
        cov = inside.mean()
        if cov > MAX_BAND_COVERAGE:
            break
        acc = float(((p[inside] >= THRESHOLD) == y[inside]).mean()) if inside.any() else None
        if acc is not None and acc < BAND_ACC_BELOW:
            best = (float(w), float(cov), acc)
    w, cov, acc = best
    return [round(THRESHOLD - w, 4), round(THRESHOLD + w, 4)], {"coverage": cov, "accuracy_inside": acc}


# Alert levels: the same calibrated score, other cut-offs, each set by the share of val's real photos it
# may flag. balanced = the threshold and band above. cautious says "AI-generated" only where at most
# 0.25% of real photos score (between the band's low end and that: Uncertain). sensitive says it where
# 5% of real photos score, and "Uncertain" down to where 10% do. Neither is ever less cautious, or less
# sensitive, than balanced.
MODES = ("cautious", "balanced", "sensitive")
CAUTIOUS_REALS_FLAGGED = 0.0025
SENSITIVE_REALS_FLAGGED, SENSITIVE_REALS_UNCERTAIN = 0.05, 0.10


def _mode_stats(p, y, lo, hi, thr):
    unc = (p >= lo) & (p <= hi)
    ai = ~unc & (p >= thr)
    share = lambda m: round(float(m.mean()), 4) if m.size else float("nan")
    return {"real_flagged_ai": share(ai[y == 0]), "ai_caught": share(ai[y == 1]),
            "uncertain": share(unc), "ai_called_real": share((~unc & ~ai)[y == 1])}


def fit_modes(p, y, band, threshold=THRESHOLD) -> dict:
    """{mode: {"threshold", "uncertain_band", "val": stats}} from calibrated val scores p and labels y."""
    real = p[y == 0]
    cut = lambda rate: float(np.quantile(real, 1 - rate))  # the score that `rate` of real photos reach
    lo, hi = band
    t_c = round(max(cut(CAUTIOUS_REALS_FLAGGED), hi, threshold), 4)
    t_s = round(min(cut(SENSITIVE_REALS_FLAGGED), hi if hi > lo else threshold), 4)
    lo_s = round(min(cut(SENSITIVE_REALS_UNCERTAIN), lo, t_s), 4)
    modes = {"cautious": (lo, t_c, t_c), "balanced": (lo, hi, threshold), "sensitive": (lo_s, t_s, t_s)}
    return {m: {"threshold": t, "uncertain_band": [a, b], "val": _mode_stats(p, y, a, b, t)}
            for m, (a, b, t) in modes.items()}


def print_modes(modes, p=None, y=None, label=""):
    for m, v in modes.items():
        s = v["val"] if p is None else _mode_stats(p, y, *v["uncertain_band"], v["threshold"])
        print(f"{label}{m:10s} AI from {v['threshold']:.3f}, Uncertain {v['uncertain_band']} | real photos flagged AI "
              f"{s['real_flagged_ai']:.2%} | AI caught {s['ai_caught']:.1%} | AI called real {s['ai_called_real']:.1%}"
              f" | uncertain {s['uncertain']:.1%}")


def choose_unknown(logits, y_bin, gen, tg):
    m = (y_bin == 1) & (gen != IGNORE) & (gen > 0)
    pred, top = ai_attribution(logits[m], tg)
    right = pred == gen[m]
    if right.sum() == 0:
        return 0.0, {}
    u = float(np.quantile(top[right], 1 - KEEP_CORRECT))
    wrong = ~right
    return u, {"n_attributed": int(m.sum()), "attribution_acc": float(right.mean()),
               "correct_kept": float((top[right] >= u).mean()),
               "wrong_caught": float((top[wrong] < u).mean()) if wrong.any() else None,
               "n_wrong": int(wrong.sum())}


# ---------- main ----------
def load_or_collect(args, cfg, ckpt, split, sources, cache):
    if args.refit:
        if not cache.exists():
            raise SystemExit(f"--refit needs the cache {cache}")
        print("loading cached logits", cache)
        return dict(np.load(cache, allow_pickle=False))
    df = pd.read_csv(cfg["data"]["manifest"])
    df = df[df.split == split]
    if sources:
        df = df[df.source.isin(sources)]
    df = pd.concat(g.sample(min(len(g), args.per_source), random_state=0) for _, g in df.groupby("source"))
    df = df.assign(condition="wild" if getattr(args, "wild", False) else df.path.map(condition_for)).reset_index(drop=True)
    print("images per source:", df.source.value_counts().to_dict(), "| conditions:",
          df.condition.value_counts().to_dict(), flush=True)
    model, ck = load_detector(ckpt, args.device)
    tf = build_transforms(ck["image_size"], ck["mean"], ck["std"], train=False)
    torch.set_num_threads(4 if args.device == "cpu" else 1)
    lb, lg, ok = collect(model.eval(), df, tf, args.device, args.workers, ck["image_size"] if args.scan else None)
    df, lb, lg = df[ok].reset_index(drop=True), lb[ok], lg[ok]
    data = {"logit": lb, "gen_logits": lg, "binary": df.binary.values, "generator": df.generator.values,
            "source": df.source.values.astype(str), "condition": df.condition.values.astype(str),
            "path": df.path.values.astype(str)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    return data


def summarize(d, tb, tg, band=None, u=None, label=""):
    """Print + return before/after metrics overall and per source."""
    out = {}
    for name, mask in [("overall", np.ones(len(d["binary"]), bool))] + \
            [(s, d["source"] == s) for s in sorted(set(d["source"]))]:
        y, z = d["binary"][mask].astype(float), d["logit"][mask]
        out[name] = {"before": binary_metrics(sigmoid(z), y), "after": binary_metrics(sigmoid(z / tb), y)}
        b, a = out[name]["before"], out[name]["after"]
        print(f"{label}{name:16s} n={b['n']:5d} acc {a['acc']:.3f} auc {a['auc'] if a['auc'] is None else round(a['auc'], 3)} | "
              f"NLL {b['nll']:.3f}->{a['nll']:.3f}  Brier {b['brier']:.3f}->{a['brier']:.3f}  ECE {b['ece']:.3f}->{a['ece']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", nargs="?", default="configs/config.yaml")
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--per-source", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--cache")
    ap.add_argument("--refit", action="store_true", help="use cached logits, skip the model")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--sources")
    ap.add_argument("--scan", action="store_true", help="whole-image scan (11 views, mean logit)")
    ap.add_argument("--wild", action="store_true",
                    help="report only: every image gets a repeatable re-sharing history (augment.wild_share); "
                         "cache <ckpt>.<split>_wild[_scan]_logits.npz; the calibration file is never changed")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.cfg))
    ckpt = args.ckpt or cfg["train"]["checkpoint"]
    out_path = Path(args.out) if args.out else Path(ckpt).with_suffix(".calib.json")
    cache = Path(args.cache) if args.cache else         Path(ckpt).with_suffix(f".{args.split}{'_wild' if args.wild else ''}{'_scan' if args.scan else ''}_logits.npz")
    sources = args.sources.split(",") if args.sources else None
    d = load_or_collect(args, cfg, ckpt, args.split, sources, cache)
    y, z, gl, gen = d["binary"].astype(float), d["logit"], d["gen_logits"], d["generator"]

    if args.split == "test" or args.wild:
        evaluate_only(d, out_path, args.scan)
        return

    # ----- fit -----
    tb = fit_temperature(lambda t: nll_binary(sigmoid(z / t), y))
    gm = (y == 1) & (gen != IGNORE)  # AI images with a known generator (8-way softmax)
    gt = gen[gm]
    tg = fit_temperature(lambda t: float(-np.log(np.clip(softmax(gl[gm] / t)[np.arange(gm.sum()), gt], 1e-7, 1)).mean()))
    print(f"Tb = {tb:.3f}   Tg = {tg:.3f}   (1.0 = already calibrated; >1 = model was overconfident)")

    p = sigmoid(z / tb)
    band, band_stats = choose_band(p, y)
    u, u_stats = choose_unknown(gl, y, gen, tg)
    print(f"uncertain_band {band}: covers {band_stats['coverage']:.1%} of val, accuracy inside "
          f"{band_stats['accuracy_inside']}")
    print(f"unknown_generator_below u = {u:.3f}: {u_stats}")
    modes = fit_modes(p, y, band)
    print("alert levels (val):")
    print_modes(modes, label="  ")
    gen_before = _gen_nll(gl, gt, gm, 1.0), _gen_nll(gl, gt, gm, tg)
    print(f"generator NLL (known-gen AI images): {gen_before[0]:.3f} -> {gen_before[1]:.3f}")
    print("\nPer-source results (before -> after):")
    metrics = summarize(d, tb, tg)
    print("\nReliability (calibrated p_ai):")
    rel = reliability(p, y)
    for r in rel:
        print(f"  p {r['bin']}  n={r['n']:5d}  mean_p={r['mean_p']:.3f}  actual_ai={r['frac_ai']:.3f}")
    print("\nBest threshold per source (Youden J), information only:")
    thr = {s: youden_threshold(p[d['source'] == s], y[d['source'] == s]) for s in sorted(set(d["source"]))}
    for s, t in thr.items():
        print(f"  {s:16s} {t if t is None else round(t, 3)}")
    off = {s: t for s, t in thr.items() if t is not None and abs(t - THRESHOLD) > 0.15}
    print("threshold kept at 0.5" + (f"; sources far from it: {off} (dataset format/size bias, not the model's fault)" if off else ""))

    ident = checkpoint_identity(ckpt)
    cond_auc = {c: binary_metrics(p[d["condition"] == c], y[d["condition"] == c]) for c in sorted(set(d["condition"]))}
    result = {"version": 1, "checkpoint_epoch": ident["epoch"], "checkpoint_val_auc": ident["val_auc"],
              "binary_temperature": tb, "generator_temperature": tg, "threshold": THRESHOLD,
              "uncertain_band": band, "unknown_generator_below": u, "modes": modes,
              "fitted_on": {"n": int(len(y)), "per_source": {s: int((d["source"] == s).sum()) for s in sorted(set(d["source"]))},
                            "n_generator_known": int(gm.sum()), "corrupted_share": float((d["condition"] != "clean").mean())},
              "metrics": {"binary": metrics, "band": band_stats, "unknown": u_stats,
                          "generator_nll_before_after": list(gen_before), "reliability": rel,
                          "youden_threshold_per_source": thr, "per_condition_after": cond_auc},
              "created": datetime.now().isoformat(timespec="seconds")}
    if args.scan:  # stored beside the center-crop calibration, which stays as it was
        base = json.loads(out_path.read_text())
        if base["checkpoint_epoch"] != result["checkpoint_epoch"]:
            raise SystemExit(f"{out_path} is for another checkpoint: run the calibration without --scan first")
        keep = ("binary_temperature", "generator_temperature", "threshold", "uncertain_band",
                "unknown_generator_below", "modes", "fitted_on", "metrics", "created")
        base["scan"] = {"views": 11, **{k: result[k] for k in keep}}
        result = base
    elif out_path.exists():  # a refit of the same checkpoint keeps the sections fitted on top of it
        try:
            old = json.loads(out_path.read_text())
            if (old.get("checkpoint_epoch"), old.get("checkpoint_val_auc")) == (result["checkpoint_epoch"], result["checkpoint_val_auc"]):
                result.update({k: old[k] for k in ("scan", "expert") if k in old})
        except (ValueError, OSError):
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print("wrote", out_path, "(scan section)" if args.scan else "")


def _gen_nll(gl, gt, gm, t):
    return float(-np.log(np.clip(softmax(gl[gm] / t)[np.arange(gm.sum()), gt], 1e-7, 1)).mean())


def evaluate_only(d, json_path, scan=False):
    """Test sources: apply the saved calibration without changing it."""
    c = json.loads(Path(json_path).read_text())
    if scan:
        if "scan" not in c:
            raise SystemExit(f"{json_path} has no scan calibration: run the fit with --scan first")
        c = c["scan"]
    tb, tg, (lo, hi), u = c["binary_temperature"], c["generator_temperature"], c["uncertain_band"], c["unknown_generator_below"]
    print(f"using {json_path}: Tb={tb:.3f} Tg={tg:.3f} band=[{lo},{hi}] u={u:.3f} (file not modified)\n")
    summarize(d, tb, tg)
    y, p = d["binary"].astype(float), sigmoid(d["logit"] / tb)
    pred, top = ai_attribution(d["gen_logits"], tg)
    print("\nPer source: uncertain share | AI images: share with attribution < u ('unknown'), "
          "known-label attribution accuracy | real images flagged AI")
    for s in sorted(set(d["source"])):
        ms = d["source"] == s
        ai, real = ms & (y == 1), ms & (y == 0)
        unc = ((p[ms] >= lo) & (p[ms] <= hi)).mean()
        line = f"  {s:16s} uncertain {unc:.1%}"
        if ai.any():
            line += f" | unknown {np.mean(top[ai] < u):.1%}"
            k = ai & (d["generator"] != IGNORE) & (d["generator"] > 0)
            if k.any():
                r = pred[k] == d["generator"][k]
                line += f" | attribution acc {r.mean():.1%} (wrong ones caught as unknown: " \
                        f"{np.mean(top[k][~r] < u) if (~r).any() else float('nan'):.1%}, right ones lost: {np.mean(top[k][r] < u) if r.any() else float('nan'):.1%})"
        if real.any():
            line += f" | real flagged AI {np.mean(p[real] >= THRESHOLD):.1%}"
        print(line)
    folders = pd.Series([Path(x).parent.name for x in d["path"]])
    t = pd.DataFrame({"folder": folders, "ai": y == 1, "unknown": top < u, "top": top, "p": p})
    t = t[t.ai]
    if len(t):
        print("\nAI folders (generators): n, share flagged AI, share 'unknown generator', mean top prob")
        g = t.groupby("folder").agg(n=("ai", "size"), flagged=("p", lambda v: (v >= THRESHOLD).mean()),
                                    unknown=("unknown", "mean"), top=("top", "mean"))
        print(g.to_string(float_format=lambda v: f"{v:.2f}"))
    if c.get("modes"):
        print("\nAlert levels (cut-offs fitted on val):")
        for s in ["overall"] + sorted(set(d["source"])):
            ms = np.ones(len(y), bool) if s == "overall" else d["source"] == s
            print(f"  {s}")
            print_modes(c["modes"], p[ms], y[ms], label="    ")


if __name__ == "__main__":
    main()
