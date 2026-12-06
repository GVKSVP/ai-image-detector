"""Video: sample frames, score each with the image model, combine them, and check the file's own
C2PA Content Credentials (Sora, Veo and others sign their videos).

`read_frames(raw, n)` decodes n frames spread evenly over the video with OpenCV's bundled FFmpeg
(MP4 / MOV / WebM / AVI / MKV). Frames larger than MAX_SIDE are downscaled (the image model was
trained on images of about that size). `summarize(...)` turns per-frame scores into one answer.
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
