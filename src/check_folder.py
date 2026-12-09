"""Check every image in a folder with the app's model and print the results.

    python -m src.check_folder <folder> [checkpoint] [--scan true|false] [--out results.csv]

Images: JPEG, PNG, WebP, in the folder and all its subfolders. The model is the app's (src.model.
default_checkpoint) unless a checkpoint is given. Each image is judged at the 3 alert levels.

If the subfolder names say what the images are, it also measures the model: a folder named `real` (or
`real_*`) holds real photos; `ai`, `fake`, `generated` or a generator class (`midjourney`, `openai`, `flux`,
...) holds AI images. E.g. data/raw/own_test/real/phone/, data/raw/own_test/ai/chatgpt/. Unlabeled images
are just listed.

Output: one line per image (up to 200), a summary per subfolder, the mistakes at the balanced level, and a
CSV with one row per image (default: <folder>/check_results.csv)."""
import csv
import sys
import time
from pathlib import Path

import pandas  # noqa: F401  (before torch: much faster start on Windows)

from src.labels import GENERATORS

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
AI_NAMES = {"ai", "fake", "fakes", "generated", "synthetic"} | {g for g in GENERATORS if g != "real"}
BATCH = 16


def label_of(rel: Path):
    """'real', 'ai' or None, from the folder names between the checked folder and the file."""
    for part in (p.lower() for p in rel.parts[:-1]):
        if part == "real" or part.startswith("real_"):
            return "real"
        if part in AI_NAMES:
            return "ai"
    return None


def check(folder, ckpt=None, scan=None, out=None):
    from src.model import default_checkpoint
    from src.predictor import MODES, Predictor

    folder = Path(folder)
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        sys.exit(f"No JPEG / PNG / WebP images found in {folder}")
    ckpt = ckpt or default_checkpoint()
    pred = Predictor(ckpt, scan_default=scan)
    scan = pred.use_scan(scan)
    print(f"{len(paths)} images in {folder} | model {ckpt} | scan {scan}", flush=True)

    rows, t0 = [], time.perf_counter()
    for i in range(0, len(paths), BATCH):
        chunk = paths[i:i + BATCH]
        raws = [p.read_bytes() for p in chunk]
        res = pred.predict_batch(raws, scan=scan, mode="balanced", all_modes=True)  # one model pass
        for j, p in enumerate(chunk):
            rel = p.relative_to(folder)
            row = {"file": rel.as_posix(), "group": rel.parent.as_posix() if rel.parent.parts else ".", "label": label_of(rel)}
            r = res[j]
            if "error" in r:
                row["error"] = r["error"]
            else:
                row.update(prob_ai=round(r["prob_ai_final"], 4), prob_ai_pixels=round(r["prob_ai"], 4),
                           generator=r["likely_generator"], basis=r["basis"],
                           size=f"{r['image']['width']}x{r['image']['height']}", format=r["image"].get("format"),
                           **{f"verdict_{m}": r["verdict_by_mode"][m] for m in MODES})
            rows.append(row)
        print(f"  {min(i + BATCH, len(paths))}/{len(paths)} ({time.perf_counter() - t0:.0f} s)", flush=True)

    out = Path(out) if out else folder / "check_results.csv"
    keys = ["file", "group", "label", "verdict_balanced", "prob_ai", "generator", "verdict_cautious",
            "verdict_sensitive", "prob_ai_pixels", "basis", "size", "format", "error"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    report(rows, MODES)
    print(f"\nOne row per image: {out}")
    return rows


def report(rows, modes):
    ok = [r for r in rows if "error" not in r]
    if len(rows) <= 200:
        print(f"\n{'file':48s} {'label':5s} {'verdict (balanced)':18s} {'P(AI)':>6s}  generator")
        for r in rows:
            if "error" in r:
                print(f"{r['file'][-48:]:48s} {r['label'] or '-':5s} ERROR: {r['error']}")
                continue
            mark = "" if not r["label"] or r["verdict_balanced"] == "Uncertain" else \
                ("  <- wrong" if (r["verdict_balanced"] == "AI-generated") != (r["label"] == "ai") else "")
            gen = r["generator"] or ""
            print(f"{r['file'][-48:]:48s} {r['label'] or '-':5s} {r['verdict_balanced']:18s} {r['prob_ai']:6.1%}  {gen}{mark}")

    print(f"\nPer folder: share called AI / Uncertain at each alert level")
    print(f"{'folder':34s} {'label':5s} {'n':>4s}  " + "  ".join(f"{m[:4]:>4s} AI / Unc" for m in modes))
    for g in sorted({r["group"] for r in ok}):
        sub = [r for r in ok if r["group"] == g]
        cells = "  ".join(f"{share(sub, m, 'AI-generated'):7.0%} / {share(sub, m, 'Uncertain'):3.0%}" for m in modes)
        print(f"{g[-34:]:34s} {sub[0]['label'] or '-':5s} {len(sub):4d}  {cells}")

    labeled = [r for r in ok if r["label"]]
    if labeled:
        print("\nAccuracy on the labeled images (Uncertain counts as neither right nor wrong):")
        for m in modes:
            real = [r for r in labeled if r["label"] == "real"]
            ai = [r for r in labeled if r["label"] == "ai"]
            parts = []
            if real:
                parts.append(f"real photos called AI {share(real, m, 'AI-generated'):.0%} (of {len(real)})")
            if ai:
                parts.append(f"AI images caught {share(ai, m, 'AI-generated'):.0%}, called real {share(ai, m, 'Real'):.0%} (of {len(ai)})")
            print(f"  {m:9s} " + " · ".join(parts))
        y = [r["label"] == "ai" for r in labeled]
        if 0 < sum(y) < len(y):
            from sklearn.metrics import roc_auc_score
            print(f"  AUC real vs AI: {roc_auc_score(y, [r['prob_ai'] for r in labeled]):.3f}")
        wrong = [r for r in labeled if r["verdict_balanced"] != "Uncertain"
                 and (r["verdict_balanced"] == "AI-generated") != (r["label"] == "ai")]
        if wrong:
            print(f"\nMistakes at the balanced level ({len(wrong)}): open them in the website to see why")
            for r in wrong[:50]:
                print(f"  {r['file']}: {r['label']} -> {r['verdict_balanced']} ({r['prob_ai']:.0%})")
    errors = [r for r in rows if "error" in r]
    if errors:
        print(f"\n{len(errors)} file(s) could not be read")


def share(rows, mode, verdict):
    return sum(r[f"verdict_{mode}"] == verdict for r in rows) / len(rows) if rows else 0.0


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    opts = {k: a[a.index(k) + 1] for k in ("--scan", "--out") if k in a}
    pos = [x for x in a if not x.startswith("--") and x not in opts.values()]
    check(pos[0], pos[1] if len(pos) > 1 else None,
          scan=None if "--scan" not in opts else opts["--scan"] == "true", out=opts.get("--out"))
