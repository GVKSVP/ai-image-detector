"""Dataset + transforms reading from the manifest CSV."""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from src.augment import RandomCorruption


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
    def __init__(self, df: pd.DataFrame, transform, pre_transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.pre = pre_transform  # e.g. a fixed corruption for robustness tests

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        try:
            img = Image.open(r.path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))  # unreadable file: keep the batch going
        if self.pre:
            img = self.pre(img)
        return (self.transform(img),
                torch.tensor(r.binary, dtype=torch.float32),
                torch.tensor(r.generator, dtype=torch.long))


def balanced_sampler(df: pd.DataFrame, source_weights: dict, num_samples: int):
    """Each source gets its configured share, and inside a source real/fake are balanced."""
    group = df.groupby(["source", "binary"]).size()
    w = df.apply(lambda r: source_weights.get(r.source, 1.0) / group[(r.source, r.binary)], axis=1)
    return WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double), num_samples, replacement=True)
