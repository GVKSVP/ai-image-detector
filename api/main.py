"""FastAPI backend.  uvicorn api.main:app

Env: CHECKPOINT (model file), DEVICE (cpu / cuda, default: cuda if available), CACHE_SIZE (results kept, 64),
SCAN (whole-image scan by default: auto = on with a GPU, off on a CPU where it is ~8x slower; on / off),
FEEDBACK_DIR (where corrections are saved, default data/raw/feedback/train).
"""
import os

# numpy's OpenBLAS reserves a buffer per thread: ~750 MB of committed memory on a 24-thread CPU. The API
# never uses numpy for big matrix math (torch has its own BLAS), so 4 threads are plenty. Must be set
# before numpy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import hashlib
import io
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from src.labels import GENERATORS
from src.model import ensemble_members
from src.predictor import Predictor, describe_error

log = logging.getLogger(__name__)
MAX_BYTES = 25 * 1024 * 1024
MAX_BATCH = 16
MAX_VIDEO_BYTES = 200 * 1024 * 1024
FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", "data/raw/feedback/train"))  # a training source (configs/stage3.yaml)


# best first (README: "Which model"): v2 + v3 + DINOv3, then stage 2 + stage 3, all averaged
ENSEMBLES = [Path("checkpoints/ensemble/v2v3dino.ens.json"), Path("checkpoints/ensemble/v2v3.ens.json")]


def default_checkpoint() -> str:
    """CHECKPOINT env var, else the first ensemble in ENSEMBLES whose spec and members are all here, else
    the config's train.checkpoint if trained, else the first model."""
    if os.getenv("CHECKPOINT"):
        return os.environ["CHECKPOINT"]
    for ens in ENSEMBLES:
        try:
            if ens.exists() and all(Path(m).exists() for m in ensemble_members(ens)):
                return ens.as_posix()
        except (ValueError, KeyError) as e:  # unreadable spec: try the next one
            log.warning("ignoring %s: %r", ens, e)
    path = yaml.safe_load(open("configs/config.yaml"))["train"]["checkpoint"]
    return path if Path(path).exists() else "checkpoints/best.pt"


class ResultCache:
    """Small LRU of finished results, keyed by the SHA-256 of the uploaded bytes and the options.
    The same upload again (a re-upload, or Streamlit re-running its script) is answered at once."""

    def __init__(self, size: int):
        self.size, self.items, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        return None

    def put(self, key, value):
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)

    def clear(self):
        with self.lock:
            self.items.clear()


app = FastAPI(title="AI Image Detector")
predictor = Predictor(default_checkpoint(), device=os.getenv("DEVICE") or None,
                      scan_default={"on": True, "off": False}.get(os.getenv("SCAN", "auto").lower()))
predictor.warmup()  # so the first request is as fast as the rest
cache = ResultCache(int(os.getenv("CACHE_SIZE", "64")))


def _read(file: UploadFile) -> bytes:
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 25 MB")
    return raw


Mode = Literal["cautious", "balanced", "sensitive"]


def _key(raw: bytes, explain: bool, image_format: str, scan: bool, mode: str):
    return hashlib.sha256(raw).hexdigest(), explain, image_format if explain else None, scan, mode


WEBSITE = Path(__file__).resolve().parent.parent / "web" / "index.html"  # the browser front end (one self-contained file)


@app.get("/", include_in_schema=False)
def website():
    """The website: open http://127.0.0.1:8000/ in a browser. It calls the endpoints below from the same server."""
    if not WEBSITE.exists():
        raise HTTPException(404, "web/index.html is missing; the API endpoints still work (see /docs)")
    return FileResponse(WEBSITE, headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    return {"ok": True, "device": predictor.device, "model": predictor.info}


# Plain `def` endpoints run in FastAPI's thread pool, so a long request doesn't block the server.
# The predictor runs the work on its own long-lived inference thread, one request at a time.
@app.post("/analyze")
def analyze(file: UploadFile = File(...), explain: bool = True, image_format: Literal["png", "jpeg"] = "png",
            scan: bool | None = None, mode: Mode = "balanced"):
    """explain=false: verdict, probabilities, generator, reasons and metadata only (the fast path).
    explain=true adds the Grad-CAM and spectrum images (base64, keys gradcam_<image_format> and
    spectrum_<image_format>) and the survival test. png is the default so existing clients keep working;
    jpeg is much faster to encode and 4-5x smaller.
    scan=true: whole-image scan (11 views, more accurate; needs the model's scan calibration); adds "scan"
    (3x3 tile scores) and, with explain, the AI map (ai_map_<image_format>). scan=false: the center crop
    only. Not given: the server's default (env SCAN; auto = on with a GPU, off on a CPU).
    mode: alert level. cautious = few false alarms (AI-generated only when very sure), balanced, sensitive =
    catches more AI images at the cost of more false alarms. The cut-offs are fitted on validation data;
    "mode" in the result is the level used (balanced if the calibration has no alert levels)."""
    t0 = time.perf_counter()
    raw = _read(file)
    scan = predictor.use_scan(scan)
    key = _key(raw, explain, image_format, scan, mode)
    hit = cache.get(key)
    if hit is not None:
        return {**hit, "cached": True, "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
    try:
        result = predictor.predict(raw, explain=explain, image_format=image_format, scan=scan, mode=mode)
    except Exception as e:
        raise HTTPException(400, describe_error(e))
    result["cached"] = False
    cache.put(key, result)
    return result


@app.get("/generators")
def generators():
    """Custom generators learned from examples in data/custom_generators/<name>/ (see src/fingerprints.py)."""
    return predictor.bank.summary()


@app.post("/generators/reload")
def reload_generators():
    """Re-read data/custom_generators/ after adding or removing example images."""
    summary = predictor.bank.reload()
    cache.clear()  # cached results were made with the old set
    return summary


@app.post("/feedback")
def feedback(file: UploadFile = File(...), label: Literal["real", "ai"] = Form(...), generator: str = Form("")):
    """Save a corrected image for the next training run: data/raw/feedback/train/<real | generator | fake>/.
    generator: one of the model's classes (e.g. midjourney, openai, flux) if known, else left empty."""
    raw = _read(file)
    try:
        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[Image.open(io.BytesIO(raw)).format]
    except Exception:
        raise HTTPException(400, "Not an image file this tool can read (use JPEG, PNG or WebP)")
    if label == "real":
        folder = "real"
    elif generator in GENERATORS and generator != "real":
        folder = generator
    else:
        folder = "fake"  # AI, generator unknown: only the real/AI head learns from it
    d = FEEDBACK_DIR / folder
    digest = hashlib.sha256(raw).hexdigest()[:16]
    try:
        d.mkdir(parents=True, exist_ok=True)
        for old in FEEDBACK_DIR.glob(f"*/{digest}.*"):  # the same image corrected again: keep only the newest label
            old.unlink()
        (d / f"{digest}{ext}").write_bytes(raw)
    except OSError as e:  # e.g. a read-only folder in a container
        log.warning("feedback not saved: %s is not writable (%r)", FEEDBACK_DIR, e)
        raise HTTPException(503, "Corrections can't be saved on this server (its feedback folder is not writable)")
    return {"saved": f"{folder}/{digest}{ext}", "total": sum(1 for _ in FEEDBACK_DIR.glob("*/*.*"))}


@app.post("/analyze/video")
def analyze_video(file: UploadFile = File(...), n_frames: int = Query(16, ge=2, le=64), scan: bool | None = None,
                  mode: Mode = "balanced"):
    """A video (MP4 / MOV / WebM / AVI / MKV, max 200 MB): n_frames frames spread over it are scored like
    images and combined, and the video's own C2PA Content Credentials are verified. Returns the /analyze
    keys (verdict, prob_ai, likely_generator, reasons, metadata, mode, ...) plus "video" (duration, fps,
    size, codec, frames sampled) and "frames" (time_s, prob_ai, verdict per sampled frame)."""
    t0 = time.perf_counter()
    raw = file.file.read(MAX_VIDEO_BYTES + 1)
    if len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Video larger than 200 MB")
    scan = predictor.use_scan(scan)
    key = ("video",) + _key(raw, False, None, scan, mode) + (n_frames,)
    hit = cache.get(key)
    if hit is not None:
        return {**hit, "cached": True, "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
    try:
        result = predictor.predict_video(raw, n_frames=n_frames, scan=scan, mode=mode)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.warning("video failed: %r", e)
        raise HTTPException(400, "Could not process the video")
    result["cached"] = False
    cache.put(key, result)
    return result


@app.post("/analyze/batch")
def analyze_batch(files: list[UploadFile] = File(...), scan: bool | None = None, mode: Mode = "balanced"):
    """Verdicts for up to 16 images with one batched model pass (no explanation images). Each result
    has the keys of /analyze?explain=false plus "filename"; an unreadable file gets {"filename", "error"}."""
    t0 = time.perf_counter()
    if len(files) > MAX_BATCH:
        raise HTTPException(413, f"At most {MAX_BATCH} files per batch")
    scan = predictor.use_scan(scan)
    results, todo = [None] * len(files), []
    for i, f in enumerate(files):
        raw = f.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            results[i] = {"error": "Image larger than 25 MB"}
            continue
        key = _key(raw, False, None, scan, mode)
        hit = cache.get(key)
        if hit is not None:
            results[i] = {**hit, "cached": True}
        else:
            todo.append((i, raw, key))
    if todo:
        for (i, _, key), res in zip(todo, predictor.predict_batch([raw for _, raw, _ in todo], scan=scan, mode=mode)):
            if "error" not in res:
                res["cached"] = False
                cache.put(key, res)
            results[i] = res
    results = [{"filename": f.filename, **r} for f, r in zip(files, results)]
    return {"results": results, "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
