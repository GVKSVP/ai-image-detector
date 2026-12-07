"""Video: sample frames, score each with the image model, combine them, and check the file's own
C2PA Content Credentials (Sora, Veo and others sign their videos).

`read_frames(raw, n)` decodes n frames spread evenly over the video with OpenCV's bundled FFmpeg
(MP4 / MOV / WebM / AVI / MKV). Frames larger than MAX_SIDE are downscaled (the image model was
trained on images of about that size). `combine(...)` turns per-frame scores into one answer.
`python -m src.video eval [folder] [checkpoint]` measures a folder of videos (folder/{ai,real}/<group>/).
"""
import math
import os
import tempfile

import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 1280
EXTENSIONS = {".mp4", ".m4v", ".mov", ".webm", ".avi", ".mkv"}
_SNIFF = ((b"ftyp", 4), (b"\x1a\x45\xdf\xa3", 0), (b"RIFF", 0))  # MP4/MOV, Matroska/WebM, AVI


def looks_like_video(raw: bytes) -> bool:
    return any(raw[o:o + len(sig)] == sig for sig, o in _SNIFF) and not (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")


def _to_pil(bgr) -> Image.Image:
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if max(img.size) > MAX_SIDE:
        s = MAX_SIDE / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
    return img


def read_frames(raw: bytes, n: int = 16):
    """([(time_seconds, PIL image), ...], info). Raises ValueError if the file can't be decoded."""
    fd, path = tempfile.mkstemp(suffix=".video")  # OpenCV reads from a path, not from memory
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("Not a video file this tool can read (use MP4, MOV, WebM, AVI or MKV)")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0:  # some containers don't store it: count by grabbing (no decoding)
            while cap.grab():
                count += 1
            cap.release()
            cap = cv2.VideoCapture(path)
        if count <= 0:
            raise ValueError("The video has no readable frames")
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # evenly spread, skipping the very first and last frames (fades, black frames, title cards)
        lo, hi = (round(count * 0.02), max(round(count * 0.98) - 1, 0)) if count > 50 else (0, count - 1)
        idx = sorted(set(np.linspace(lo, hi, min(n, count)).round().astype(int).tolist()))
        frames = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = cap.read()
            if ok:
                frames.append((i / fps if fps > 0 else None, _to_pil(bgr)))
        if len(frames) < len(idx) // 2:  # seeking unsupported: read sequentially instead
            cap.release()
            cap, frames, want, i = cv2.VideoCapture(path), [], set(idx), 0
            while want and cap.grab():
                if i in want:
                    ok, bgr = cap.retrieve()
                    if ok:
                        frames.append((i / fps if fps > 0 else None, _to_pil(bgr)))
                    want.discard(i)
                i += 1
        cap.release()
        if not frames:
            raise ValueError("No frame of the video could be decoded")
        codec = "".join(chr((fourcc >> 8 * k) & 0xFF) for k in range(4)).strip("\x00 ") if fourcc else None
        info = {"frames_total": count, "fps": round(fps, 3) if fps else None,
                "duration_s": round(count / fps, 2) if fps else None, "width": width, "height": height,
                "codec": codec or None, "frames_sampled": len(frames)}
        return frames, info
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def combine(frame_results: list) -> tuple:
    """(P(AI) of the video, mean generator probabilities) from per-frame results: the mean of the
    frames' calibrated logits, so it is on the same scale as one image's score."""
    ok = [r for r in frame_results if "error" not in r]
    z = float(np.mean([_logit(r["prob_ai"]) for r in ok]))
    gens = {k: float(np.mean([r["generator_probs"][k] for r in ok])) for k in ok[0]["generator_probs"]}
    return 1 / (1 + math.exp(-z)), gens


def frame_reason(times, probs, verdicts) -> str:
    n, k = len(probs), sum(v == "AI-generated" for v in verdicts)
    line = f"Frames: {k} of {n} sampled frames look AI-generated on their own"
    if n >= 3:
        if max(probs) - min(probs) > 0.5:
            i = int(np.argmax(probs))
            at = f" at {times[i]:.1f} s" if times[i] is not None else ""
            line += (f"; the score changes a lot across the video (highest {probs[i]:.0%}{at}), "
                     "so parts may be generated, edited or inserted.")
        else:
            line += "; the score is consistent across the video."
    return line


def partly_ai(times, verdicts):
    """Times of frames that look AI-generated on their own, if there are enough of them to matter: at
    least 2 and at least 10% of the sampled frames (one frame alone is within the false-alarm rate)."""
    hits = [t for t, v in zip(times, verdicts) if v == "AI-generated"]
    return hits if len(hits) >= max(2, math.ceil(0.1 * len(verdicts))) else []


def evaluate(folder="data/raw/video_test", ckpt="checkpoints/v2/best.pt", n_frames=16, out=None, scan=None):
    """Score every video under folder/{ai,real}/<group>/ and print, per group, the share called AI and
    Uncertain, plus AUC (real vs AI) and the rates at each alert level. Writes one CSV row per video."""
    import csv
    import time
    from pathlib import Path

    import pandas  # noqa: F401  (before torch: much faster start on Windows)
    from sklearn.metrics import roc_auc_score

    from src.predictor import MODES, Predictor
    pred = Predictor(ckpt, scan_default=scan)
    rows = []
    paths = sorted(p for p in Path(folder).glob("*/*/*") if p.suffix.lower() in EXTENSIONS)
    t0 = time.perf_counter()
    for i, p in enumerate(paths):
        raw = p.read_bytes()
        row = {"path": p.as_posix(), "label": p.parts[-3], "group": p.parts[-2]}
        try:
            for m in MODES:  # the frames are scored once; the other levels only change the cut-offs
                r = pred.predict_video(raw, n_frames=n_frames, mode=m)
                row[f"verdict_{m}"] = r["verdict"]
            row.update(prob_ai=r["prob_ai"], frames_ai=sum(f["verdict"] == "AI-generated" for f in r["frames"]),
                       frames=len(r["frames"]), basis=r["basis"], codec=r["video"]["codec"],
                       size=f"{r['video']['width']}x{r['video']['height']}", duration_s=r["video"]["duration_s"])
        except ValueError as e:
            row["error"] = str(e)
        rows.append(row)
        if i % 25 == 0:
            print(f"{i}/{len(paths)} {time.perf_counter() - t0:.0f} s", flush=True)
    from src.model import ENSEMBLE_SUFFIX, is_ensemble  # name: the checkpoint's folder, or the ensemble spec's name
    tag = Path(ckpt).name[:-len(ENSEMBLE_SUFFIX)] if is_ensemble(ckpt) else Path(ckpt).parent.name
    out = out or str(Path(folder) / f"results_{tag}.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("path", "label", "group"), k))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if "prob_ai" in r]
    print(f"\n{len(ok)} of {len(rows)} videos scored ({ckpt}, {n_frames} frames, scan {pred.use_scan(scan)}); rows -> {out}")
    print(f"{'group':28s} {'n':>4s}  " + "  ".join(f"{m[:4]} AI / Unc" for m in MODES) + "  mean P(AI)")
    for label, group in sorted({(r["label"], r["group"]) for r in ok}):
        g = [r for r in ok if (r["label"], r["group"]) == (label, group)]
        rates = "  ".join(f"{np.mean([r[f'verdict_{m}'] == 'AI-generated' for r in g]):6.0%} / "
                          f"{np.mean([r[f'verdict_{m}'] == 'Uncertain' for r in g]):3.0%}" for m in MODES)
        print(f"{label + '/' + group:28s} {len(g):4d}  {rates}  {np.mean([r['prob_ai'] for r in g]):.2f}")
    y = [r["label"] == "ai" for r in ok]
    if 0 < sum(y) < len(y):
        print(f"AUC real vs AI: {roc_auc_score(y, [r['prob_ai'] for r in ok]):.3f}")
    return rows


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    if not a or a[0] != "eval":
        sys.exit("python -m src.video eval [folder] [checkpoint] [--n-frames 16] [--scan true|false]")
    opts = {k: a[a.index(k) + 1] for k in ("--n-frames", "--scan") if k in a}
    pos = [x for x in a[1:] if not x.startswith("--") and x not in opts.values()]
    evaluate(*pos[:2], n_frames=int(opts.get("--n-frames", 16)),
             scan=None if "--scan" not in opts else opts["--scan"] == "true")
