"""Robustness corruptions: the model trains on these so it survives compression and resizing."""
import io
import random

from PIL import Image, ImageFilter


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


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
