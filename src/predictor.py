"""Inference + Grad-CAM + frequency spectrum + metadata check, used by the API."""
import io

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from src.data import build_transforms
from src.labels import GENERATORS
from src.model import load_detector

AI_SOFTWARE_HINTS = ("stable diffusion", "midjourney", "dall", "firefly", "comfyui", "automatic1111",
                     "novelai", "invokeai", "imagen", "flux")


class _FakeLogit(nn.Module):
    """Grad-CAM needs a single output tensor: expose the 'fake' logit."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0].unsqueeze(1)


class Predictor:
    def __init__(self, ckpt_path="checkpoints/best.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ck = load_detector(ckpt_path, self.device)
        self.size = ck["image_size"]
        self.tf = build_transforms(self.size, ck["mean"], ck["std"], train=False)
        bb = self.model.backbone
        self.is_vit = hasattr(bb, "blocks")
        target = bb.blocks[-1].norm1 if self.is_vit else list(bb.children())[-3]
        self.prefix = getattr(bb, "num_prefix_tokens", 1)
        self.cam = GradCAM(_FakeLogit(self.model), [target],
                           reshape_transform=self._reshape if self.is_vit else None)

    def _reshape(self, t):
        t = t[:, self.prefix:, :]
        s = int(t.shape[1] ** 0.5)
        return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)

    @torch.no_grad()
    def classify(self, img: Image.Image):
        x = self.tf(img).unsqueeze(0).to(self.device)
        lb, lg = self.model(x)
        p_fake = torch.sigmoid(lb).item()
        gen = torch.softmax(lg, 1)[0].cpu().numpy()
        return p_fake, {g: float(v) for g, v in zip(GENERATORS, gen)}

    def heatmap(self, img: Image.Image) -> Image.Image:
        x = self.tf(img).unsqueeze(0).to(self.device)
        cam = self.cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])[0]  # explain the "AI" logit
        rgb = np.asarray(img.resize((self.size, self.size)), dtype=np.float32) / 255
        return Image.fromarray(show_cam_on_image(rgb, cam, use_rgb=True))

    def predict(self, raw: bytes):
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        p_fake, gens = self.classify(img)
        fake_gens = {k: v for k, v in gens.items() if k != "real"}
        return {
            "prob_ai": p_fake,
            "verdict": "AI-generated" if p_fake >= 0.5 else "Real",
            "likely_generator": max(fake_gens, key=fake_gens.get) if p_fake >= 0.5 else None,
            "generator_probs": gens,
            "metadata": metadata_check(raw),
        }


def spectrum(raw: bytes) -> Image.Image:
    """Log-magnitude FFT; AI images often show grid / star patterns here."""
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    g = cv2.resize(g, (512, 512))
    g = g - cv2.GaussianBlur(g, (0, 0), 3)  # high-pass to expose artifacts
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return Image.fromarray(cv2.applyColorMap(mag, cv2.COLORMAP_INFERNO)[:, :, ::-1])


def metadata_check(raw: bytes) -> dict:
    img = Image.open(io.BytesIO(raw))
    exif = {ExifTags.TAGS.get(k, str(k)): str(v)[:200] for k, v in img.getexif().items()}
    text = " ".join([*exif.values(), *map(str, img.info.values())]).lower()
    hits = [h for h in AI_SOFTWARE_HINTS if h in text]
    return {
        "camera": " ".join(filter(None, [exif.get("Make"), exif.get("Model")])) or None,
        "software": exif.get("Software"),
        "has_exif": bool(exif),
        "c2pa_marker": b"c2pa" in raw or b"jumb" in raw,  # Content Credentials manifest present
        "ai_software_hints": hits,  # e.g. SD "parameters" text chunk in PNGs
        "note": "Metadata is easy to strip or fake; treat it as a hint, not proof.",
    }
