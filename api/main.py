"""FastAPI backend.  uvicorn api.main:app --reload"""
import base64
import io
import os

from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from src.data import open_rgb
from src.predictor import Predictor, spectrum


def default_checkpoint() -> str:
    """CHECKPOINT env var, else the config's train.checkpoint if trained, else the first model."""
    if os.getenv("CHECKPOINT"):
        return os.environ["CHECKPOINT"]
    path = yaml.safe_load(open("configs/config.yaml"))["train"]["checkpoint"]
    return path if Path(path).exists() else "checkpoints/best.pt"


app = FastAPI(title="AI Image Detector")
predictor = Predictor(default_checkpoint())
predictor.warmup()  # so the first request takes ~0.2 s instead of ~1.7 s


def b64png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    return {"ok": True, "device": predictor.device}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(413, "Image larger than 25 MB")
    try:
        img = open_rgb(io.BytesIO(raw))  # decoded once, used by every step
        result = predictor.predict(raw, img)
        result["gradcam_png"] = b64png(predictor.heatmap(img))
        result["spectrum_png"] = b64png(spectrum(img))
    except UnidentifiedImageError:
        raise HTTPException(400, "Not an image file this tool can read (use JPEG, PNG or WebP)")
    except Exception as e:
        raise HTTPException(400, f"Could not process image: {e}")
    return result
