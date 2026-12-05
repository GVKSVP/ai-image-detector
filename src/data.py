"""Dataset + transforms reading from the manifest CSV."""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from src.augment import RandomCorruption


DRAFT_SIZE = 1024


def open_rgb(src) -> Image.Image:
    """Open an image (path or file object) as RGB.
    Very large JPEGs (e.g. 24-45 MP Pexels photos in OpenFake) are decoded at 1/2-1/8 scale using
    JPEG DCT scaling, which is many times faster; the short side stays >= 1024 px and the model
    sees 224 px crops anyway. Used by training, evaluation and the app, so all see the same pixels."""
    img = Image.open(src)
    if img.format == "JPEG" and min(img.size) >= 2 * DRAFT_SIZE:
        img.draft("RGB", (DRAFT_SIZE, DRAFT_SIZE))
    return img.convert("RGB")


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
        r = self.df.iloc[i]
        try:
            img = open_rgb(r.path)
        except Exception:
            img = Image.new("RGB", (256, 256))  # unreadable file: keep the batch going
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


def balanced_sampler(df: pd.DataFrame, source_weights: dict, num_samples: int):
    """Each source gets its configured share, and inside a source real/fake are balanced."""
    group = df.groupby(["source", "binary"]).size()
    w = df.apply(lambda r: source_weights.get(r.source, 1.0) / group[(r.source, r.binary)], axis=1)
    return WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double), num_samples, replacement=True)
