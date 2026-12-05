"""Robustness corruptions: the model trains on these so it survives compression and resizing."""
import hashlib
import io
import random

import numpy as np
from PIL import Image, ImageFilter


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def webp(img: Image.Image, quality: int) -> Image.Image:
    """Lossy WebP re-save (many websites and apps serve images as WebP)."""
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# Standard IJG luminance quantization table (quality 50), used to estimate JPEG quality.
_STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
             14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
             18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
             49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]


def jpeg_quality(path) -> int | None:
    """Estimate the quality (1-100) a JPEG file was saved with, from its luminance table.
    Returns None for non-JPEG files."""
    try:
        with Image.open(path) as im:
            q = getattr(im, "quantization", None)
            if not q:
                return None
            t = q[0]  # luminance table (natural order is fine: we average all 64 ratios)
    except Exception:
        return None
    scale = sum(t[i] * 100.0 / _STD_LUMA[i] for i in range(64)) / 64
    quality = 100 - scale / 2 if scale <= 100 else 5000 / scale
    return int(min(100, max(1, round(quality))))


class MatchJpeg:
    """JPEG-compresses non-JPEG (PNG/WebP/BMP) images at a quality drawn from the real photos of the
    same source.

    Why: in GenImage every real photo is a JPEG and every AI image is a PNG; in OpenFake 98% of reals
    are JPEG but ~74% of fakes are PNG/WebP. Without this the model can learn "JPEG traces = real"
    instead of what AI images look like. Training draws a random quality; validation uses a fixed one
    per file (repeatable).
    """

    NON_JPEG = {".png", ".bmp", ".webp"}

    def __init__(self, qualities_by_source: dict, deterministic=False):
        self.q = {s: list(v) for s, v in qualities_by_source.items() if v}
        self.deterministic = deterministic
        self.legacy = False

    def __setstate__(self, state):
        # A training process started with the older version (one quality list for all sources) pickles
        # {"qualities", "deterministic"}; its DataLoader workers re-import this file, so accept that too.
        if "qualities" in state:
            state = {"q": {None: list(state["qualities"])}, "deterministic": state["deterministic"], "legacy": True}
        self.__dict__.update(state)

    def applies_to(self, path: str, source: str) -> bool:
        ext = path[path.rfind("."):].lower()
        if self.legacy:
            return bool(self.q[None]) and ext in {".png", ".bmp"}  # old behaviour, unchanged
        return source in self.q and ext in self.NON_JPEG

    def __call__(self, img: Image.Image, path: str, source: str) -> Image.Image:
        qs = self.q[None if self.legacy else source]
        if self.deterministic:
            q = qs[int(hashlib.md5(path.encode()).hexdigest(), 16) % len(qs)]
        else:
            q = random.choice(qs)
        return jpeg(img, q)


def rescale(img: Image.Image, factor: float) -> Image.Image:
    w, h = img.size
    small = img.resize((max(8, int(w * factor)), max(8, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BICUBIC)


def blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def noise(img: Image.Image, sigma: float) -> Image.Image:
    """Gaussian pixel noise (sensor noise, re-captures). Seeded from `random`, which PyTorch seeds per worker."""
    a = np.asarray(img, dtype=np.float32)
    a = a + np.random.default_rng(random.getrandbits(32)).normal(0.0, sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def sharpen(img: Image.Image, radius: float, percent: int = 100) -> Image.Image:
    """Unsharp mask, as many apps apply after downscaling."""
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=0))


class RandomCorruption:
    """With probability p, degrade the image the way sharing and re-saving do: some of rescale /
    blur / noise / sharpen in random order, then usually a lossy re-save (JPEG, sometimes WebP).
    Same pickled state as the older version (only p)."""

    DEGRADE = (("rescale", 0.6), ("blur", 0.4), ("noise", 0.2), ("sharpen", 0.15))  # (op, chance)
    COMPRESS = 0.85  # chance of a final lossy re-save: JPEG q30-95 (75%) or WebP q40-95 (25%)

    def __init__(self, p=0.7):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        ops = [op for op, chance in self.DEGRADE if random.random() < chance]
        random.shuffle(ops)
        for op in ops:
            if op == "rescale":
                img = rescale(img, random.uniform(0.25, 0.9))
            elif op == "blur":
                img = blur(img, random.uniform(0.1, 1.5))
            elif op == "noise":
                img = noise(img, random.uniform(1.0, 5.0))
            else:
                img = sharpen(img, random.uniform(0.5, 2.0), random.randint(50, 150))
        if not ops or random.random() < self.COMPRESS:
            img = jpeg(img, random.randint(30, 95)) if random.random() < 0.75 else webp(img, random.randint(40, 95))
        return img


class Condition:
    """Picklable fixed corruption (DataLoader workers on Windows can't pickle lambdas)."""

    OPS = {"jpeg": jpeg, "webp": webp, "rescale": rescale, "blur": blur}

    def __init__(self, *steps):
        self.steps = steps  # e.g. ("rescale", 0.5), ("jpeg", 70)

    def __call__(self, img):
        for op, arg in self.steps:
            img = self.OPS[op](img, arg)
        return img


# Fixed conditions for the robustness report
TEST_CONDITIONS = {
    "clean": Condition(),
    "jpeg_90": Condition(("jpeg", 90)),
    "jpeg_70": Condition(("jpeg", 70)),
    "jpeg_50": Condition(("jpeg", 50)),
    "webp_75": Condition(("webp", 75)),
    "resize_0.5": Condition(("rescale", 0.5)),
    "resize_0.25": Condition(("rescale", 0.25)),
    "blur_1.0": Condition(("blur", 1.0)),
    "jpeg_70+resize_0.5": Condition(("rescale", 0.5), ("jpeg", 70)),
}
