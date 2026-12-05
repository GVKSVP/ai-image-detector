"""Robustness corruptions: the model trains on these so it survives compression and resizing."""
import hashlib
import io
import random

from PIL import Image, ImageFilter


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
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


class RandomCorruption:
    """Applies 1-3 random corruptions (JPEG, rescale, blur) with probability p."""

    def __init__(self, p=0.7):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        ops = random.sample(["jpeg", "rescale", "blur"], k=random.randint(1, 3))
        for op in ops:
            if op == "jpeg":
                img = jpeg(img, random.randint(30, 95))
            elif op == "rescale":
                img = rescale(img, random.uniform(0.25, 0.9))
            else:
                img = blur(img, random.uniform(0.1, 1.5))
        return img


class Condition:
    """Picklable fixed corruption (DataLoader workers on Windows can't pickle lambdas)."""

    def __init__(self, *steps):
        self.steps = steps  # e.g. ("rescale", 0.5), ("jpeg", 70)

    def __call__(self, img):
        for op, arg in self.steps:
            img = {"jpeg": jpeg, "rescale": rescale, "blur": blur}[op](img, arg)
        return img


# Fixed conditions for the robustness report
TEST_CONDITIONS = {
    "clean": Condition(),
    "jpeg_90": Condition(("jpeg", 90)),
    "jpeg_70": Condition(("jpeg", 70)),
    "jpeg_50": Condition(("jpeg", 50)),
    "resize_0.5": Condition(("rescale", 0.5)),
    "resize_0.25": Condition(("rescale", 0.25)),
    "blur_1.0": Condition(("blur", 1.0)),
    "jpeg_70+resize_0.5": Condition(("rescale", 0.5), ("jpeg", 70)),
}
