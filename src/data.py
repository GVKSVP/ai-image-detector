"""Dataset + transforms reading from the manifest CSV."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from src.augment import RandomCorruption


DRAFT_MIN_SIDE = 2048  # JPEGs whose short side is at least this are decoded at reduced scale
DRAFT_SIZE = 512       # ... keeping both sides >= this (stage 1 used 1024)


def open_rgb(src) -> Image.Image:
    """Open an image (path or file object) as RGB.
    Very large JPEGs (e.g. 24-50 MP Pexels photos in OpenFake) are decoded at 1/2-1/8 scale using
    JPEG DCT scaling, which is many times faster (3x vs a 1024 px target); both sides stay >= 512 px
    and the model sees 224 px crops anyway. It also narrows the size gap between huge camera photos
    and ~1024 px AI images. Used by training, evaluation and the app, so all see the same pixels."""
    img = Image.open(src)
    if img.format == "JPEG" and min(img.size) >= DRAFT_MIN_SIDE:
        img.draft("RGB", (DRAFT_SIZE, DRAFT_SIZE))
    return img.convert("RGB")


# Whole-image scan: besides the center crop, the model looks at its mirror image and a 3x3 grid of
# overlapping square tiles, each about 45% of the image's area (the scale of the training crops,
# RandomResizedCrop 0.4-1.0), so the edges and corners count too. Verdict = the mean logit of the views.
SCAN_GRID, SCAN_AREA = 3, 0.45


def scan_boxes(w: int, h: int, n: int = SCAN_GRID, area: float = SCAN_AREA) -> list:
    """(left, top, right, bottom) of the n x n grid tiles, row by row."""
    c = int(min(w, h, (area * w * h) ** 0.5))
    xs = [round(i * (w - c) / (n - 1)) for i in range(n)]
    ys = [round(i * (h - c) / (n - 1)) for i in range(n)]
    return [(x, y, x + c, y + c) for y in ys for x in xs]


def scan_views_center(img: Image.Image, size: int) -> list:
    """The first two scan views: the normal center crop and its mirror image."""
    center = T.CenterCrop(size)(T.Resize(size)(img))
    return [center, center.transpose(Image.FLIP_LEFT_RIGHT)]


def scan_tile(img: Image.Image, box, size: int) -> Image.Image:
    return img.crop(box).resize((size, size), Image.BICUBIC)


def scan_views(img: Image.Image, size: int) -> list:
    """[center crop, its mirror, 9 grid tiles], each size x size. View 0 is exactly the normal center crop."""
    return scan_views_center(img, size) + [scan_tile(img, b, size) for b in scan_boxes(*img.size)]


def build_transforms(image_size, mean, std, train, robust_p=0.7):
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if train:
        return T.Compose([
            RandomCorruption(robust_p),
            T.RandomResizedCrop(image_size, scale=(0.4, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            *norm,
        ])
    return T.Compose([T.Resize(image_size), T.CenterCrop(image_size), *norm])


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, pre_transform=None, match_jpeg=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.pre = pre_transform  # e.g. a fixed corruption for robustness tests
        self.match_jpeg = match_jpeg  # MatchJpeg: removes the PNG-vs-JPEG shortcut (see augment.py)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        # An unreadable file (corrupt, or a format PIL can't open) is replaced by the next readable row,
        # image AND labels together, so it never adds a mislabeled blank image to training.
        for k in range(len(self.df)):
            r = self.df.iloc[(i + k) % len(self.df)]
            try:
                img = open_rgb(r.path)
                break
            except Exception as e:
                print(f"WARNING: unreadable image skipped: {r.path} ({type(e).__name__}: {e})", flush=True)
        else:
            raise RuntimeError("no readable image in the dataset")
        if self.match_jpeg and self.match_jpeg.applies_to(r.path, r.source):
            img = self.match_jpeg(img, r.path, r.source)
        if self.pre:
            img = self.pre(img)
        return (self.transform(img),
                torch.tensor(r.binary, dtype=torch.float32),
                torch.tensor(r.generator, dtype=torch.long))


def real_jpeg_qualities(df: pd.DataFrame, max_files=1000, seed=0) -> dict:
    """{source: JPEG qualities of its real photos}, for sources that also contain non-JPEG files
    (GenImage, OpenFake). MatchJpeg compresses those files at these qualities so the file format
    can't give the label away."""
    from src.augment import MatchJpeg, jpeg_quality

    ext = df.path.str.lower().str.extract(r"(\.[a-z0-9]+)$")[0]
    non_jpeg = ext.isin(MatchJpeg.NON_JPEG)
    out = {}
    for source in sorted(df[non_jpeg].source.unique()):
        reals = df[(df.source == source) & (df.binary == 0) & ext.isin([".jpg", ".jpeg"])]
        if reals.empty:
            continue
        paths = reals.path.sample(min(max_files, len(reals)), random_state=seed)
        out[source] = [q for q in (jpeg_quality(p) for p in paths) if q]
    return out


def sample_weights(df: pd.DataFrame, source_weights: dict, folder_weights: dict | None = None) -> pd.Series:
    """Each source gets its configured share, and inside a source real/fake are balanced.
    folder_weights {folder name: factor} makes images in those folders that many times likelier to be drawn
    than the rest of their (source, real/fake) group; the group's total share stays the same."""
    factor = pd.Series(1.0, index=df.index)
    if folder_weights:
        factor = df.path.map(lambda p: folder_weights.get(Path(p).parent.name, 1.0)).astype(float)
    keys = [df.source, df.binary]
    share = df.source.map(lambda s: source_weights.get(s, 1.0)).astype(float)
    return share * factor / factor.groupby(keys).transform("sum")


def balanced_sampler(df: pd.DataFrame, source_weights: dict, num_samples: int, folder_weights: dict | None = None):
    w = sample_weights(df, source_weights, folder_weights)
    return WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double), num_samples, replacement=True)
