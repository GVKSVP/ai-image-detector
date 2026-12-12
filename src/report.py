"""Generate an honest benchmark card (markdown) from the evaluation outputs.

python -m src.report [reports_dir=reports] [--out PATH] [--calib PATH] [--baseline DIR]
                     [--manifest data/manifest.csv] [--title TEXT] [--readme-snippet]

reports_dir and --baseline may be comma-separated lists of folders; their rows are concatenated
(e.g. reports/stage1,reports/stage1/openfake). Each folder holds the CSVs written by src.evaluate:
robustness.csv, per_generator.csv, generator_confusion.csv. Anything missing is marked "not available".
Only pandas, numpy and the standard library are used (no torch).
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.labels import GENERATORS, IGNORE

COND_ORDER = ["clean", "jpeg_90", "jpeg_70", "jpeg_50", "webp_75", "resize_0.5", "resize_0.25",
              "blur_1.0", "jpeg_70+resize_0.5", "screenshot", "screenshot_600+jpeg_80", "rephoto"]
SOURCE_NOTES = {
    "cifake": "32x32 images, SD 1.4 vs real",
    "artifact": "many older generators, 200x200",
    "genimage": "GenImage",
    "kaggle": "Kaggle AI vs Human",
    "openfake_test": "OpenFake test: generators NOT seen in training",
    "openfake_reddit": "OpenFake Reddit: in the wild",
    "weak_test": "held-out part of the stage-4 sets (Midjourney 7, FLUX.2): AI only, same sources as training",
    "real_test": "held-out part of the stage-5 real photos (pets, phone photos of objects, signs): real only",
    "own_test": "own images",
}
FEW = 30          # folders with fewer images are flagged
BAD_FP = 0.10     # real folder flagged above this -> mentioned as a limit
NA = "not available"


# ---------- helpers ----------
def pct(x, d=1):
    return "n/a" if x is None or pd.isna(x) else f"{100 * float(x):.{d}f}%"


def num(x, d=3):
    return "n/a" if x is None or pd.isna(x) else f"{float(x):.{d}f}"


def pp(x):
    return "n/a" if pd.isna(x) else f"{round(100 * x, 1) + 0.0:+.1f} pp"


def md_table(header, rows, align=None):
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load_dirs(spec, name):
    """Concatenate <dir>/<name> over a comma-separated list of folders. Returns (df or None, [folders used])."""
    frames, used = [], []
    for d in [s.strip() for s in str(spec).split(",") if s.strip()]:
        f = Path(d) / name
        if f.exists():
            frames.append(pd.read_csv(f, index_col=0 if name == "generator_confusion.csv" else None))
            used.append(d)
    return (frames if name == "generator_confusion.csv" else (pd.concat(frames, ignore_index=True) if frames else None)), used


def load_all(spec):
    rob, _ = load_dirs(spec, "robustness.csv")
    per, _ = load_dirs(spec, "per_generator.csv")
    cms, _ = load_dirs(spec, "generator_confusion.csv")
    if rob is not None:  # same source+condition in two folders: keep the last
        rob = rob.drop_duplicates(["source", "condition"], keep="last")
    if per is not None:
        per = per.drop_duplicates(["source", "folder"], keep="last")
    cm = None
    if cms:  # add counts of all folders (they cover different sources)
        names = list(dict.fromkeys(n for c in cms for n in list(c.index) + list(c.columns)))
        cm = sum((c.reindex(index=names, columns=names).fillna(0) for c in cms))
    return rob, per, cm


def cond_sorted(conds):
    return sorted(set(conds), key=lambda c: (COND_ORDER.index(c) if c in COND_ORDER else 99, c))


def source_order(srcs):
    pref = ["cifake", "artifact", "genimage", "kaggle", "openfake_test", "openfake_reddit", "weak_test", "real_test", "own_test"]
    return sorted(set(srcs), key=lambda s: (pref.index(s) if s in pref else 99, s))


def verdict(acc, auc):
    if auc is None or pd.isna(auc):
        return "no AUC"
    if acc >= 0.90 and auc >= 0.95:
        return "strong"
    if acc >= 0.80 and auc >= 0.90:
        return "good, with clear errors"
    if acc >= 0.65:
        return "weak: many mistakes"
    return "poor: close to guessing"


def desc(s):
    return f" ({SOURCE_NOTES[s]})" if s in SOURCE_NOTES else ""


# ---------- sections ----------
def sec_summary(rob):
    if rob is None:
        return f"Robustness results: {NA}.\n"
    rows = []
    for s in source_order(rob.source):
        r = rob[rob.source == s]
        c = r[r.condition == "clean"]
        if c.empty:
            continue
        c = c.iloc[0]
        w = r.loc[r.acc.idxmin()]
        rows.append([f"`{s}`{desc(s)}", int(c.n), pct(c.acc), num(c.auc),
                     f"{pct(w.acc)} (`{w.condition}`)", verdict(c.acc, c.auc)])
    return md_table(["Test source", "n", "Clean acc", "Clean AUC", "Worst condition (acc)", "Verdict"], rows,
                    ["---", "--:", "--:", "--:", "---", "---"]) + (
        "\n\nAccuracy uses a 0.5 threshold on the real/AI score. AUC does not depend on the threshold, "
        "so a big gap between AUC and accuracy means the scores rank images well but the threshold sits "
        "in the wrong place for that source.\n")


def matrix(rob, col, fmt):
    srcs, conds = source_order(rob.source), cond_sorted(rob.condition)
    idx = rob.set_index(["source", "condition"])
    rows = []
    for c in conds:
        row = [f"`{c}`"]
        for s in srcs:
            row.append(fmt(idx.loc[(s, c)]) if (s, c) in idx.index else "-")
        rows.append(row)
    return md_table(["Condition"] + [f"`{s}`" for s in srcs], rows, ["---"] + ["--:"] * len(srcs))


def sec_robust(rob):
    if rob is None:
        return f"{NA}.\n"
    t = "Accuracy, with AUC in parentheses. Every condition is applied to the same test images.\n\n"
    t += matrix(rob, "acc", lambda r: f"{pct(r.acc)} ({num(r.auc)})")
    if "gen_acc" in rob.columns:
        t += ("\n\nGenerator-attribution accuracy (argmax of the 8-class head, on images whose generator is known"
              + (", plain accuracy; `gen_bal_acc` = balanced accuracy over classes" if "gen_bal_acc" in rob.columns else "")
              + ").\n\n")
        has_bal = "gen_bal_acc" in rob.columns
        t += matrix(rob, "gen_acc", lambda r: pct(r.gen_acc) + (f" / bal {pct(r.gen_bal_acc)}" if has_bal and pd.notna(r.get("gen_bal_acc")) else ""))
    return t + "\n"


def sec_pergen(per):
    if per is None:
        return f"{NA}.\n"
    t = ("Share of clean test images the model flags as AI, per folder (a folder is one generator, or one source of "
         "real photos). For AI folders higher is better. Worst first. Folders with fewer than "
         f"{FEW} images are marked \"few images\": treat those percentages as anecdotes.\n\n")
    ai, re_ = per[per.binary == 1].sort_values(["flagged_ai", "n"]), per[per.binary == 0].sort_values("flagged_ai", ascending=False)

    def row(r):
        return [f"`{r.source}`", f"`{r.folder}`", int(r.n), pct(r.flagged_ai), num(r.mean_prob_ai),
                "few images" if r.n < FEW else ""]
    t += "### AI images (detection rate)\n\n"
    t += md_table(["Source", "Folder", "n", "Detected as AI", "Mean AI score", "Note"], [row(r) for r in ai.itertuples()],
                  ["---", "---", "--:", "--:", "--:", "---"]) if len(ai) else f"{NA}."
    t += "\n\n### Real photos (false-positive rate: lower is better)\n\n"
    t += md_table(["Source", "Folder", "n", "Wrongly flagged as AI", "Mean AI score", "Note"], [row(r) for r in re_.itertuples()],
                  ["---", "---", "--:", "--:", "--:", "---"]) if len(re_) else f"{NA}."
    return t + "\n"


def cm_findings(cm, k=6):
    out = []
    names = list(cm.index)
    for i in names:
        tot = cm.loc[i].sum()
        if tot == 0:
            continue
        for j in cm.columns:
            if j != i and cm.loc[i, j] >= 10 and cm.loc[i, j] / tot >= 0.05:
                out.append((cm.loc[i, j], i, j, tot))
    out.sort(reverse=True)
    return [f"{pct(c / tot, 0)} of true `{i}` images ({int(tot)}) were attributed to `{j}`" for c, i, j, tot in out[:k]]


def sec_conf(cm):
    if cm is None:
        return f"{NA}.\n"
    cm = cm.copy()
    cols = list(cm.columns)
    tot = cm.sum(axis=1)
    rows = []
    for i in cm.index:
        if tot[i] == 0:
            rows.append([f"`{i}`", 0] + ["-"] * len(cols))
        else:
            rows.append([f"`{i}`", int(tot[i])] + [pct(cm.loc[i, j] / tot[i], 1) if cm.loc[i, j] else "0" for j in cols])
    t = ("Rows = true class, columns = predicted class (argmax of the generator head), each row sums to 100%. Only "
         "images with a known generator are counted, from all test sources above together; `real` is a class here, so "
         "`real` in a fake row means the generator head took the image for a real photo. Rows with n = 0 were not seen "
         "in these test sets.\n\n")
    t += md_table(["True \\ predicted", "n"] + [f"`{c}`" for c in cols], rows, ["---", "--:"] + ["--:"] * len(cols))
    f = cm_findings(cm)
    t += "\n\n**Largest confusions:**\n\n" + ("\n".join(f"- {x}" for x in f) if f else "- none above 5% of a class") + "\n"
    return t


def sec_calib(calib_path):
    if not calib_path or not Path(calib_path).exists():
        return f"{NA} (no calibration file given or found).\n", None
    c = json.loads(Path(calib_path).read_text())
    band = c.get("uncertain_band")
    m = c.get("metrics", {}) or {}
    rows = [["Binary temperature", num(c.get("binary_temperature")), "p(AI) = sigmoid(logit / T); T > 1 means the raw model was overconfident"],
            ["Generator temperature", num(c.get("generator_temperature")), "softmax(logits / T) for attribution"],
            ["Decision threshold", num(c.get("threshold"), 2), "calibrated p(AI) at or above this = AI"]]
    if band:
        b = m.get("band", {}) or {}
        extra = ""
        if b.get("coverage") is not None:
            extra = f"covers {pct(b['coverage'])} of validation images; accuracy inside the band {pct(b.get('accuracy_inside'))}"
        rows.append(["\"Uncertain\" band", f"[{band[0]}, {band[1]}]" if len(band) == 2 else str(band), extra or "answers inside it are shown as Uncertain"])
    if c.get("unknown_generator_below") is not None:
        u = m.get("unknown", {}) or {}
        extra = "top AI-class probability below this = \"unknown generator\""
        if u.get("attribution_acc") is not None:
            extra += (f"; attribution accuracy on validation {pct(u['attribution_acc'])}, keeps {pct(u.get('correct_kept'))} of "
                      f"correct attributions and catches {pct(u.get('wrong_caught'))} of the {u.get('n_wrong', '?')} wrong ones")
        rows.append(["Unknown-generator cutoff", num(c["unknown_generator_below"]), extra])
    t = md_table(["Setting", "Value", "Meaning"], rows) + "\n"
    f = c.get("fitted_on", {}) or {}
    ck = []
    if c.get("checkpoint_epoch") is not None:
        ck.append(f"checkpoint epoch {c['checkpoint_epoch']}")
    if c.get("checkpoint_val_auc") is not None:
        ck.append(f"val AUC {num(c['checkpoint_val_auc'], 4)}")
    t += (f"\nFitted on {f.get('n', '?')} validation images"
          + (f" ({', '.join(f'{k}: {v}' for k, v in f.get('per_source', {}).items())})" if f.get("per_source") else "")
          + (f", {pct(f['corrupted_share'], 0)} of them corrupted (JPEG / resize / blur)" if f.get("corrupted_share") is not None else "")
          + (f"; {', '.join(ck)}" if ck else "") + (f"; created {c['created']}" if c.get("created") else "") + ".\n")
    bm = m.get("binary", {}) or {}
    if bm:
        rows = []
        for name, v in bm.items():
            b, a = v.get("before", {}), v.get("after", {})
            rows.append([f"`{name}`", b.get("n", ""), f"{num(b.get('ece'))} -> {num(a.get('ece'))}",
                         f"{num(b.get('nll'))} -> {num(a.get('nll'))}", f"{num(b.get('brier'))} -> {num(a.get('brier'))}"])
        t += ("\nBefore -> after calibration on the validation images (ECE = expected calibration error: gap between "
              "stated confidence and actual accuracy, lower is better; NLL = log loss; Brier = squared error).\n\n")
        t += md_table(["Group", "n", "ECE", "NLL", "Brier"], rows, ["---", "--:", "--:", "--:", "--:"]) + "\n"
    g = m.get("generator_nll_before_after")
    if g and len(g) == 2:
        t += f"\nGenerator-head NLL on AI images with a known generator: {num(g[0])} -> {num(g[1])}.\n"
    return t, c


def sec_baseline(rob, per, brob, bper, bname):
    if brob is None and bper is None:
        return f"{NA} (baseline folder not given or has no CSVs).\n"
    t = f"Baseline = `{bname}`. Rows are matched on source + condition (or source + folder); anything the baseline " \
        "did not evaluate is left out, so a source the baseline never saw has no delta. Positive = better than the baseline.\n\n"
    if rob is not None and brob is not None:
        m = rob.merge(brob, on=["source", "condition"], suffixes=("", "_b"))
        if m.empty:
            t += "No source + condition pair is shared with the baseline.\n\n"
        else:
            srcs, conds = source_order(m.source), cond_sorted(m.condition)
            idx = m.set_index(["source", "condition"])
            rows = []
            for c in conds:
                row = [f"`{c}`"]
                for s in srcs:
                    if (s, c) in idx.index:
                        r = idx.loc[(s, c)]
                        row.append(f"{pct(r.acc_b)} -> {pct(r.acc)} ({pp(r.acc - r.acc_b)}); AUC {num(r.auc_b)} -> {num(r.auc)} ({r.auc - r.auc_b:+.3f})")
                    else:
                        row.append("-")
                rows.append(row)
            t += "### Robustness (accuracy and AUC, baseline -> now)\n\n" + md_table(
                ["Condition"] + [f"`{s}`" for s in srcs], rows, ["---"] + ["--:"] * len(srcs)) + "\n\n"
        only_new = sorted(set(rob.source) - set(brob.source))
        if only_new:
            t += "Sources not in the baseline (no comparison): " + ", ".join(f"`{s}`" for s in only_new) + ".\n\n"
    if per is not None and bper is not None:
        m = per.merge(bper, on=["source", "folder", "binary"], suffixes=("", "_b"))
        if m.empty:
            t += "No folder is shared with the baseline.\n"
        else:
            m["d"] = m.flagged_ai - m.flagged_ai_b
            m.loc[m.binary == 0, "d"] = -m.loc[m.binary == 0, "d"]  # for real folders lower is better
            rows = []
            for r in m.sort_values(["binary", "d"], ascending=[False, True]).itertuples():
                what = "AI" if r.binary == 1 else "real (FP rate)"
                rows.append([f"`{r.source}`", f"`{r.folder}`", what, f"{int(r.n_b)} / {int(r.n)}", pct(r.flagged_ai_b),
                             pct(r.flagged_ai), pp(r.d)])
            t += ("### Per folder (share flagged as AI, baseline -> now)\n\nFor real folders the delta sign is flipped so "
                  "positive is always an improvement. n is shown as baseline / now; if they differ, the samples differ.\n\n")
            t += md_table(["Source", "Folder", "Kind", "n", "Baseline", "Now", "Change"], rows,
                          ["---", "---", "---", "--:", "--:", "--:", "--:"]) + "\n"
    return t


def sec_data(manifest):
    if not manifest or not Path(manifest).exists():
        return f"{NA} (manifest not found).\n"
    df = pd.read_csv(manifest, usecols=["binary", "generator", "source", "split"])
    g = df.groupby(["source", "split"]).agg(n=("binary", "size"), real=("binary", lambda v: int((v == 0).sum())),
                                           ai=("binary", lambda v: int((v == 1).sum()))).reset_index()
    rows = [[f"`{r.source}`", r.split, f"{r.n:,}", f"{r.real:,}", f"{r.ai:,}"] for r in g.itertuples()]
    t = f"{len(df):,} images in the manifest.\n\n" + md_table(["Source", "Split", "Images", "Real", "AI"], rows,
                                                            ["---", "---", "--:", "--:", "--:"])
    tr = df[(df.split == "train")]
    if len(tr):
        names = {i: n for i, n in enumerate(GENERATORS)}
        vc = tr.generator.map(lambda i: "unknown generator" if i == IGNORE else names.get(i, f"class {i}")).value_counts()
        t += "\n\nTraining images by generator class (AI classes only have a name where the dataset names the generator):\n\n"
        t += md_table(["Class", "Train images"], [[f"`{k}`", f"{v:,}"] for k, v in vc.items()], ["---", "--:"])
    return t + "\n"


# Test folders whose generator appears in training under another name (Rapidata files Ideogram V2 as "ideogram").
SEEN_ALIASES = {"ideogram-2.0": ("ideogram",)}


def seen_in_training(folder: str, train_folders: set) -> bool:
    """True if a test generator folder is in the training data: same name, or the same name plus a suffix
    (a date: recraft-v3 -> recraft-v3-24-7-25). Another version or a sibling (flux.2-klein-9b vs -4b) does not count."""
    f = folder.lower()
    return any(t == f or (t.startswith(f + "-") and re.fullmatch(r"[\d-]+", t[len(f) + 1:])) for t in train_folders) or \
        any(a in train_folders for a in SEEN_ALIASES.get(f, ()))


def sec_seen(per, bper, manifest, source="openfake_test"):
    """The held-out test set stays honest: generators that later training data contains are reported apart."""
    if per is None or not manifest or not Path(manifest).exists():
        return f"{NA}.\n"
    df = pd.read_csv(manifest, usecols=["path", "split"])
    train = {Path(x).parent.name.lower() for x in df.path[df.split == "train"]}
    ai = per[(per.source == source) & (per.binary == 1)].copy()
    if ai.empty:
        return f"{NA} (no `{source}` rows).\n"
    ai["seen"] = ai.folder.map(lambda f: seen_in_training(f, train))
    base = None
    if bper is not None:
        base = bper[(bper.source == source) & (bper.binary == 1)].set_index("folder").flagged_ai
    t = (f"`{source}` was built from generators held out of OpenFake's training split. Later training data can contain "
         "some of them, so they are split here: only **still unseen** measures generalization to new generators.\n\n")
    rows = []
    for seen, g in ai.groupby("seen"):
        w = (g.flagged_ai * g.n).sum() / g.n.sum()
        b = ""
        if base is not None and g.folder.isin(base.index).all():
            b = pct((g.folder.map(base) * g.n).sum() / g.n.sum())
        rows.append(["now seen in training" if seen else "**still unseen**", len(g), int(g.n.sum()), pct(w), b])
    t += md_table(["Group", "Generators", "Images", "Detected as AI", "Baseline"], rows, ["---", "--:", "--:", "--:", "--:"])
    det = [[f"`{r.folder}`", "seen" if r.seen else "unseen", int(r.n), pct(r.flagged_ai),
            pct(base[r.folder]) if base is not None and r.folder in base.index else ""]
           for r in ai.sort_values(["seen", "flagged_ai"]).itertuples()]
    t += "\n\n" + md_table(["Generator", "In training?", "n", "Detected as AI", "Baseline"], det,
                           ["---", "---", "--:", "--:", "--:"])
    return t + "\n"


def limits(rob, per, cm):
    out = []
    if per is not None:
        ai = per[(per.binary == 1) & (per.n >= FEW)].sort_values("flagged_ai")
        for r in ai[ai.flagged_ai < 0.5].head(6).itertuples():
            out.append(f"Detects only {pct(r.flagged_ai)} of `{r.folder}` ({int(r.n)} images, `{r.source}`).")
        nlow = int(((per.binary == 1) & (per.n >= FEW) & (per.flagged_ai < 0.5)).sum())
        if nlow > 6:
            out.append(f"{nlow} AI folders in total (with at least {FEW} images) are detected less than half of the time; see the per-generator table.")
        for r in per[(per.binary == 0) & (per.flagged_ai >= BAD_FP)].sort_values("flagged_ai", ascending=False).itertuples():
            out.append(f"Flags {pct(r.flagged_ai)} of real `{r.folder}` photos as AI ({int(r.n)} images, `{r.source}`).")
        few = int(((per.binary == 1) & (per.n < FEW)).sum())
        if few:
            out.append(f"{few} AI folders have fewer than {FEW} test images; their numbers are not reliable.")
    if rob is not None:
        for s in source_order(rob.source):
            r = rob[rob.source == s]
            c = r[r.condition == "clean"]
            if c.empty:
                continue
            w = r.loc[r.acc.idxmin()]
            if c.iloc[0].acc - w.acc >= 0.02:
                out.append(f"On `{s}`, accuracy drops from {pct(c.iloc[0].acc)} to {pct(w.acc)} under `{w.condition}`.")
    if cm is not None:
        for i in cm.index:
            tot = cm.loc[i].sum()
            if i != "real" and tot >= FEW and cm.loc[i, i] / tot < 0.5:
                out.append(f"The generator head names `{i}` correctly only {pct(cm.loc[i, i] / tot)} of the time ({int(tot)} images).")
    out += [
        "Metadata (EXIF / C2PA) checks in the app are a hint only: metadata is easily stripped, and its absence proves nothing.",
        "Held-out generators are the real test. Numbers on sources that share generators or image style with the training data are optimistic; read `openfake_test` and any in-the-wild source first.",
        "Test sets are mostly benchmark images. Results on your own photos, other compression pipelines or newer generators can differ.",
        "Accuracy at a fixed 0.5 threshold depends on each source's real/fake mix and format; AUC is the fairer cross-source number.",
        "Training data includes non-commercial datasets (OpenFake: CC-BY-NC-4.0, Tiny-GenImage: CC-BY-NC-SA-4.0). The trained model should not be used commercially without checking those licenses.",
        "A detector gives evidence, not proof. Do not use a single score to accuse anyone.",
    ]
    return "\n".join(f"- {x}" for x in out) + "\n"


def snippet(rob, per, cm, calib, card_link, title):
    L = [f"## Results", ""]
    if rob is not None:
        L.append("Per test source (clean images; worst corruption in brackets):")
        L.append("")
        L.append("| Source | Acc | AUC | Worst |")
        L.append("|---|--:|--:|---|")
        for s in source_order(rob.source):
            r = rob[rob.source == s]
            c = r[r.condition == "clean"]
            if c.empty:
                continue
            w = r.loc[r.acc.idxmin()]
            L.append(f"| `{s}` | {pct(c.iloc[0].acc)} | {num(c.iloc[0].auc)} | {pct(w.acc)} (`{w.condition}`) |")
        L.append("")
    else:
        L += ["Robustness results: not available.", ""]
    if per is not None:
        ai = per[(per.binary == 1) & (per.n >= FEW)].sort_values("flagged_ai")
        if len(ai):
            lo, hi = ai.iloc[0], ai.iloc[-1]
            L.append(f"Per generator ({len(ai)} AI folders with n >= {FEW}): best `{hi.folder}` {pct(hi.flagged_ai)}, "
                     f"worst `{lo.folder}` {pct(lo.flagged_ai)}.")
        re_ = per[per.binary == 0]
        if len(re_):
            w = re_.sort_values("flagged_ai").iloc[-1]
            L.append(f"Highest false-positive rate on real photos: `{w.folder}` {pct(w.flagged_ai)}.")
    if calib:
        b = calib.get("uncertain_band")
        L.append(f"Calibrated confidence with an Uncertain band {b} and an unknown-generator cutoff.")
    L += ["", f"Full per-generator, robustness and calibration tables, with known limits: [{title}]({card_link})."]
    return "\n".join(L[:25]) + "\n"


# ---------- main ----------
def build(args):
    rob, per, cm = load_all(args.reports_dir)
    brob = bper = None
    if args.baseline:
        brob, bper, _ = load_all(args.baseline)
    cal_text, calib = sec_calib(args.calib)
    parts = [f"# {args.title}", "",
             f"Generated by `python -m src.report` from: `{args.reports_dir}`"
             + (f"; baseline `{args.baseline}`" if args.baseline else "") + ". "
             "Numbers come straight from the evaluation CSVs; nothing is edited by hand.", "",
             "## Summary", "", sec_summary(rob),
             "## Robustness to corruptions", "", sec_robust(rob),
             "## Per-generator detection", "", sec_pergen(per),
             "## Seen vs still-unseen test generators", "", sec_seen(per, bper, args.manifest),
             "## Generator confusion", "", sec_conf(cm),
             "## Calibration", "", cal_text,
             "## Comparison with a baseline", "",
             sec_baseline(rob, per, brob, bper, args.baseline) if args.baseline else f"{NA} (no `--baseline` given).\n",
             "## Training data", "", sec_data(args.manifest),
             "## Known limits", "", limits(rob, per, cm)]
    return "\n".join(parts), (rob, per, cm, calib)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports_dir", nargs="?", default="reports")
    ap.add_argument("--out")
    ap.add_argument("--calib")
    ap.add_argument("--baseline")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--title", default="Benchmark card")
    ap.add_argument("--readme-snippet", action="store_true")
    args = ap.parse_args()
    text, (rob, per, cm, calib) = build(args)
    first = args.reports_dir.split(",")[0].strip()
    out = Path(args.out) if args.out else Path(first) / "model_card.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    if args.readme_snippet:
        print()
        print(snippet(rob, per, cm, calib, out.name if args.out is None else Path(args.out).name, args.title))


if __name__ == "__main__":
    main()
