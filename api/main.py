"""FastAPI backend.  uvicorn api.main:app

Env: CHECKPOINT (model file), DEVICE (cpu / cuda, default: cuda if available), CACHE_SIZE (results kept, 64).
"""
import os

# numpy's OpenBLAS reserves a buffer per thread: ~750 MB of committed memory on a 24-thread CPU. The API
# never uses numpy for big matrix math (torch has its own BLAS), so 4 threads are plenty. Must be set
# before numpy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.predictor import Predictor, describe_error

MAX_BYTES = 25 * 1024 * 1024
MAX_BATCH = 16


def default_checkpoint() -> str:
    """CHECKPOINT env var, else the config's train.checkpoint if trained, else the first model."""
    if os.getenv("CHECKPOINT"):
        return os.environ["CHECKPOINT"]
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
predictor = Predictor(default_checkpoint(), device=os.getenv("DEVICE") or None)
predictor.warmup()  # so the first request is as fast as the rest
cache = ResultCache(int(os.getenv("CACHE_SIZE", "64")))


def _read(file: UploadFile) -> bytes:
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 25 MB")
    return raw


def _key(raw: bytes, explain: bool, image_format: str):
    return hashlib.sha256(raw).hexdigest(), explain, image_format if explain else None


@app.get("/health")
def health():
    return {"ok": True, "device": predictor.device, "model": predictor.info}


# Plain `def` endpoints run in FastAPI's thread pool, so a long request doesn't block the server.
# The predictor runs the work on its own long-lived inference thread, one request at a time.
@app.post("/analyze")
def analyze(file: UploadFile = File(...), explain: bool = True, image_format: Literal["png", "jpeg"] = "png"):
    """explain=false: verdict, probabilities, generator, reasons and metadata only (the fast path).
    explain=true adds the Grad-CAM and spectrum images (base64, keys gradcam_<image_format> and
    spectrum_<image_format>) and the survival test. png is the default so existing clients keep working;
    jpeg is much faster to encode and 4-5x smaller."""
    t0 = time.perf_counter()
    raw = _read(file)
    key = _key(raw, explain, image_format)
    hit = cache.get(key)
    if hit is not None:
        return {**hit, "cached": True, "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
    try:
        result = predictor.predict(raw, explain=explain, image_format=image_format)
    except Exception as e:
        raise HTTPException(400, describe_error(e))
    result["cached"] = False
    cache.put(key, result)
    return result


@app.post("/analyze/batch")
def analyze_batch(files: list[UploadFile] = File(...)):
    """Verdicts for up to 16 images with one batched model pass (no explanation images). Each result
    has the keys of /analyze?explain=false plus "filename"; an unreadable file gets {"filename", "error"}."""
    t0 = time.perf_counter()
    if len(files) > MAX_BATCH:
        raise HTTPException(413, f"At most {MAX_BATCH} files per batch")
    results, todo = [None] * len(files), []
    for i, f in enumerate(files):
        raw = f.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            results[i] = {"error": "Image larger than 25 MB"}
            continue
        key = _key(raw, False, None)
        hit = cache.get(key)
        if hit is not None:
            results[i] = {**hit, "cached": True}
        else:
            todo.append((i, raw, key))
    if todo:
        for (i, _, key), res in zip(todo, predictor.predict_batch([raw for _, raw, _ in todo])):
            if "error" not in res:
                res["cached"] = False
                cache.put(key, res)
            results[i] = res
    results = [{"filename": f.filename, **r} for f, r in zip(files, results)]
    return {"results": results, "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
