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
from torchvision import transforms as T

from src.data import build_transforms, open_rgb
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
        self.generators = ck["generators"]  # class names this checkpoint was trained with
        self.size = ck["image_size"]
        self.tf = build_transforms(self.size, ck["mean"], ck["std"], train=False)
        # the exact pixels the model sees (short side resized, center crop), for the Grad-CAM overlay
        self.view = T.Compose([T.Resize(self.size), T.CenterCrop(self.size)])
        bb = self.model.backbone
        self.is_vit = hasattr(bb, "blocks")
        self.target = bb.blocks[-1].norm1 if self.is_vit else list(bb.children())[-3]
        self.prefix = getattr(bb, "num_prefix_tokens", 1)

    def _reshape(self, t):
        t = t[:, self.prefix:, :]
        s = int(t.shape[1] ** 0.5)
        return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)

    def warmup(self):
        """Run each step once (CUDA kernels, autotuning), so the first real request is fast."""
        img = Image.new("RGB", (self.size, self.size), (128, 128, 128))
        self.classify(img)
        self.heatmap(img)

    @torch.no_grad()
    def classify(self, img: Image.Image):
        x = self.tf(img).unsqueeze(0).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):  # fp16: faster on GPU
            lb, lg = self.model(x)
        p_fake = torch.sigmoid(lb.float()).item()
        gen = torch.softmax(lg.float(), 1)[0].cpu().numpy()
        return p_fake, {g: float(v) for g, v in zip(self.generators, gen)}

    def heatmap(self, img: Image.Image) -> Image.Image:
        """Grad-CAM of the "AI" logit, drawn over the same center crop the model looked at.
        The hooks exist only during this call: a GradCAM object kept alive would also record
        (and keep in memory) the activations of every classify() call."""
        x = self.tf(img).unsqueeze(0).to(self.device)
        with GradCAM(_FakeLogit(self.model), [self.target],
                     reshape_transform=self._reshape if self.is_vit else None) as cam:
            m = cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])[0]
        rgb = np.asarray(self.view(img), dtype=np.float32) / 255
        return Image.fromarray(show_cam_on_image(rgb, m, use_rgb=True))

    def predict(self, raw: bytes, img: Image.Image = None):
        """raw: the file bytes (for the metadata check). img: the decoded image, if the caller has it."""
        if img is None:
            img = open_rgb(io.BytesIO(raw))  # same decoding as training (fast path for huge JPEGs)
        p_fake, gens = self.classify(img)
        fake_gens = {k: v for k, v in gens.items() if k != "real"}
        return {
            "prob_ai": p_fake,
            "verdict": "AI-generated" if p_fake >= 0.5 else "Real",
            "likely_generator": max(fake_gens, key=fake_gens.get) if p_fake >= 0.5 else None,
            "generator_probs": gens,
            "metadata": metadata_check(raw),
        }


def spectrum(img: Image.Image, size: int = 512) -> Image.Image:
    """Log-magnitude FFT of the high-passed center crop (size x size) at the image's own resolution.
    Resizing the whole image first would blur away or alias the fine periodic traces that the
    upsampling layers of generators leave: AI images often show grid / star patterns here."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    if min(g.shape) < size:  # small image: scale it up so the crop fits
        s = size / min(g.shape)
        g = cv2.resize(g, (max(size, round(g.shape[1] * s)), max(size, round(g.shape[0] * s))),
                       interpolation=cv2.INTER_CUBIC)
    y, x = (g.shape[0] - size) // 2, (g.shape[1] - size) // 2
    g = g[y:y + size, x:x + size]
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
