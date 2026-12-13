"""Robustness corruptions: the model trains on these so it survives compression and resizing."""
import hashlib
import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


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

    def applies_to(self, path: str, source: str) -> bool:
        return source in self.q and path[path.rfind("."):].lower() in self.NON_JPEG

    def __call__(self, img: Image.Image, path: str, source: str) -> Image.Image:
        qs = self.q[source]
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
    blur / noise / sharpen / screenshot in random order, then usually a lossy re-save (JPEG, sometimes
    WebP; a screenshot is often kept lossless). Same pickled state as the older version (only p).
    The screenshot step (since stage 3): stage 2 missed many more AI images after a screenshot
    (Reddit 72% -> 45% caught for a 600 px screenshot sent as JPEG), because it never saw an image
    resampled to a display size inside app UI. Its settings are random here; the test conditions
    (SHARING_CONDITIONS) use fixed ones."""

    DEGRADE = (("rescale", 0.6), ("blur", 0.4), ("noise", 0.2), ("sharpen", 0.15), ("screenshot", 0.12))  # (op, chance)
    COMPRESS = 0.85  # chance of a final lossy re-save: JPEG q30-95 (75%) or WebP q40-95 (25%)
    COMPRESS_SCREENSHOT = 0.5  # ... after a screenshot (often shared as the PNG itself)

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
            elif op == "screenshot":
                img = screenshot(img, random.randint(360, 1400), frame=random.random() < 0.6,
                                 dark=random.random() < 0.3)
            else:
                img = sharpen(img, random.uniform(0.5, 2.0), random.randint(50, 150))
        compress = self.COMPRESS_SCREENSHOT if "screenshot" in ops else self.COMPRESS
        if not ops or random.random() < compress:
            img = jpeg(img, random.randint(30, 95)) if random.random() < 0.75 else webp(img, random.randint(40, 95))
        return img


def screenshot(img: Image.Image, width: int, frame: bool = True, dark: bool = False) -> Image.Image:
    """A screenshot of the image shown in an app: resampled to `width` px wide (bilinear, as browsers and
    phones do; at most 1.7x as tall), framed by plain UI (a status bar, margins, two caption lines below;
    light or dark theme) and saved lossless, so the model sees resampling + UI, not a new compression.
    frame=False: the resampled image only (a cropped screenshot)."""
    w, h = img.size
    scale = min(width / w, 1.7 * width / h)
    sw, sh = max(8, round(w * scale)), max(8, round(h * scale))
    shown = img.resize((sw, sh), Image.BILINEAR)
    if not frame:
        return shown
    bg, bar, text = ((24, 24, 24), (0, 0, 0), (150, 150, 150)) if dark else ((245, 245, 245), (18, 18, 18), (110, 110, 110))
    m, top, bottom = max(4, round(0.04 * sw)), max(8, round(0.07 * sh)), max(10, round(0.12 * sh))
    canvas = Image.new("RGB", (sw + 2 * m, sh + top + bottom), bg)
    canvas.paste(shown, (m, top))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, top // 2], fill=bar)  # status bar
    line = max(2, bottom // 7)
    for k, frac in enumerate((0.75, 0.45)):  # caption text as gray bars
        y0 = top + sh + (k + 1) * bottom // 3 - line // 2
        draw.rectangle([m, y0, m + round(sw * frac), y0 + line], fill=text)
    return canvas


def _perspective_coeffs(src, dst):
    """PIL PERSPECTIVE coefficients mapping output points `dst` to input points `src`."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def rephoto(img: Image.Image, width: int) -> Image.Image:
    """A phone photo of the image on a screen: shown at `width` px, captured slightly skewed at 1.25x
    the pixels, with the screen's pixel grid (moire), a cooler and flatter tone, mild vignetting, sensor
    noise, a little blur and the phone's JPEG. Repeatable (fixed seed)."""
    w, h = img.size
    scale = min(width / w, 1.7 * width / h)
    sw, sh = max(8, round(w * scale)), max(8, round(h * scale))
    shown = img.resize((sw, sh), Image.BILINEAR)
    W, H = round(sw * 1.25), round(sh * 1.25)
    dx, dy = 0.035 * sw, 0.03 * sh  # keystone: the phone is not held quite square to the screen
    src = [(dx, dy), (sw - dx * 0.4, 0), (sw, sh - dy * 0.5), (0, sh)]
    a = np.asarray(shown.transform((W, H), Image.PERSPECTIVE, _perspective_coeffs(src, [(0, 0), (W, 0), (W, H), (0, H)]),
                                   Image.BICUBIC), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    period = 1.25 * 3.0 * 1.04  # the screen's RGB stripes (3 px) seen at the capture scale, slightly off-grid
    grid = 1 - 0.07 * (np.sin(np.pi * xx / period) ** 2) - 0.04 * (np.sin(np.pi * yy / period) ** 2)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    a = a * grid[..., None] * (1 - 0.12 * r2)[..., None]  # vignetting
    a = 255 * (np.clip(a, 0, 255) / 255) ** 1.1 * 0.92 + 12  # flatter tone
    a = a * np.array([0.97, 0.99, 1.04], np.float32)  # cooler white balance
    a = a + np.random.default_rng(0).normal(0.0, 3.0, a.shape)
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    return jpeg(out, 88)


class Condition:
    """Picklable fixed corruption (DataLoader workers on Windows can't pickle lambdas)."""

    OPS = {"jpeg": jpeg, "webp": webp, "rescale": rescale, "blur": blur, "screenshot": screenshot, "rephoto": rephoto}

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

# How images are passed on besides re-saving: a phone screenshot (1080 px wide), a desktop screenshot of
# the image at 600 px sent through a chat app (JPEG 80), and a phone photo of the image on a screen.
# Kept apart from TEST_CONDITIONS because the calibration draws its val corruptions from that list.
SHARING_CONDITIONS = {
    "screenshot": Condition(("screenshot", 1080)),
    "screenshot_600+jpeg_80": Condition(("screenshot", 600), ("jpeg", 80)),
    "rephoto": Condition(("rephoto", 1000)),
}
ALL_CONDITIONS = {**TEST_CONDITIONS, **SHARING_CONDITIONS}


def _shrink(img: Image.Image, factor: float) -> Image.Image:
    """A real downsize (the image stays smaller), as platforms do: Lanczos, unlike rescale."""
    return img.resize((max(8, round(img.width * factor)), max(8, round(img.height * factor))), Image.LANCZOS)


def wild_share(img: Image.Image, key: str) -> Image.Image:
    """A repeatable "found on the internet" history for one image (the same key always gives the same
    chain): most images are downsized by a platform (long side 720-1600 px), some are screenshots
    (phone 1080 px or a 600 px desktop crop), every one gets a lossy save (JPEG 70-92 or WebP 75-90), and
    about a third are shared on again (slightly smaller, JPEG 75-88). Used for the in-the-wild val set
    (src.calibrate --wild): the fixed conditions apply one step each, real re-shared images had several."""
    rnd = random.Random(int(hashlib.md5(("wild" + key).encode()).hexdigest()[:12], 16))
    if rnd.random() < 0.2:
        img = screenshot(img, rnd.choice((1080, 600)), frame=rnd.random() < 0.6, dark=rnd.random() < 0.3)
    elif rnd.random() < 0.8:
        side = rnd.choice((720, 1080, 1280, 1600))
        if max(img.size) > side:
            img = _shrink(img, side / max(img.size))
    img = jpeg(img, rnd.randint(70, 92)) if rnd.random() < 0.75 else webp(img, rnd.randint(75, 90))
    if rnd.random() < 0.35:
        if rnd.random() < 0.5 and min(img.size) > 300:
            img = _shrink(img, rnd.uniform(0.6, 0.9))
        img = jpeg(img, rnd.randint(75, 88))
    return img


def apply_condition(img: Image.Image, cond: str, key: str = "") -> Image.Image:
    """A named condition (ALL_CONDITIONS), or "wild" = wild_share keyed by `key` (the file path)."""
    return wild_share(img, key) if cond == "wild" else ALL_CONDITIONS[cond](img)
