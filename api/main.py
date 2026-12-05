"""FastAPI backend.  uvicorn api.main:app --reload"""
import base64
import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.predictor import Predictor, spectrum

app = FastAPI(title="AI Image Detector")
predictor = Predictor(os.getenv("CHECKPOINT", "checkpoints/best.pt"))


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
        result = predictor.predict(raw)
        from PIL import Image
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        result["gradcam_png"] = b64png(predictor.heatmap(img))
        result["spectrum_png"] = b64png(spectrum(raw))
    except Exception as e:
        raise HTTPException(400, f"Could not process image: {e}")
    return result
