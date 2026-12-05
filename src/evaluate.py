"""Robustness report on the test split (CIFAKE test + your own fresh images).

python -m src.evaluate            -> prints a table and writes reports/robustness.csv
"""
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from src.augment import TEST_CONDITIONS
from src.data import ManifestDataset, build_transforms
from src.labels import GENERATORS, IGNORE
from src.model import load_detector
from src.train import evaluate


def main(cfg_path="configs/config.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_detector(cfg["train"]["checkpoint"], device)
    tf = build_transforms(ck["image_size"], ck["mean"], ck["std"], train=False)
    df = pd.read_csv(cfg["data"]["manifest"])
    test = df[df.split == "test"]

    rows = []
    for source, sdf in test.groupby("source"):
        for name, fn in TEST_CONDITIONS.items():
            dl = DataLoader(ManifestDataset(sdf, tf, fn), batch_size=64, num_workers=4)
            m = evaluate(model, dl, device)
            rows.append({"source": source, "condition": name, **m})
            print(f"{source:10s} {name:20s} acc={m['acc']:.3f} auc={m['auc']:.3f} gen_acc={m['gen_acc']:.3f}")

    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("reports/robustness.csv", index=False)

    # Generator confusion matrix on clean test images with a known generator
    known = test[test.generator != IGNORE]
    preds = []
    dl = DataLoader(ManifestDataset(known, tf), batch_size=64, num_workers=4)
    with torch.no_grad():
        for x, _, _ in dl:
            preds.append(model(x.to(device))[1].argmax(1).cpu())
    cm = confusion_matrix(known.generator, torch.cat(preds).numpy(), labels=range(len(GENERATORS)))
    cm_df = pd.DataFrame(cm, index=GENERATORS, columns=GENERATORS)
    cm_df.to_csv("reports/generator_confusion.csv")
    print("\nGenerator confusion (rows = true):\n", cm_df)


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
