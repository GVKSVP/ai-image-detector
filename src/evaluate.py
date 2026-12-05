"""Robustness report on the test split (CIFAKE, ArtiFact, OpenFake unseen-generator + Reddit tests,
your own fresh images).

python -m src.evaluate                                   -> uses train.checkpoint from configs/config.yaml
python -m src.evaluate configs/config.yaml checkpoints/best.pt   -> a specific checkpoint
python -m src.evaluate configs/stage1.yaml checkpoints/best.pt reports/stage1   -> + output folder

Writes:
  reports/robustness.csv          accuracy / AUC / generator accuracy per test source x corruption
  reports/per_generator.csv       clean images: share flagged as AI, per source folder (= generator)
  reports/generator_confusion.csv generator confusion matrix on clean test images with a known generator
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

MAX_PER_SOURCE = 5000  # per test source and condition; keeps the report fast (±0.6% at 95% confidence)


@torch.no_grad()
def predict(model, df, tf, device, pre=None):
    dl = DataLoader(ManifestDataset(df, tf, pre), batch_size=64, num_workers=4)
    probs, gens = [], []
    for x, _, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            lb, lg = model(x.to(device))
        probs.append(torch.sigmoid(lb.float()).cpu()); gens.append(lg.argmax(1).cpu())
    return torch.cat(probs).numpy(), torch.cat(gens).numpy()


def main(cfg_path="configs/config.yaml", ckpt_path=None, out_dir="reports"):
    cfg = yaml.safe_load(open(cfg_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = ckpt_path or cfg["train"]["checkpoint"]
    model, ck = load_detector(ckpt_path, device)
    print(f"checkpoint {ckpt_path} (epoch {ck.get('epoch')}, {len(ck['generators'])} generator classes)")
    tf = build_transforms(ck["image_size"], ck["mean"], ck["std"], train=False)
    df = pd.read_csv(cfg["data"]["manifest"])
    test = pd.concat(g.sample(min(len(g), MAX_PER_SOURCE), random_state=0)
                     for _, g in df[df.split == "test"].groupby("source"))
    print("test images per source:", test.source.value_counts().to_dict())

    rows = []
    for source, sdf in test.groupby("source"):
        for name, fn in TEST_CONDITIONS.items():
            dl = DataLoader(ManifestDataset(sdf, tf, fn), batch_size=64, num_workers=4)
            m = evaluate(model, dl, device)
            rows.append({"source": source, "condition": name, "n": len(sdf), **m})
            print(f"{source:16s} {name:20s} acc={m['acc']:.3f} auc={m['auc']:.3f} gen_acc={m['gen_acc']:.3f}", flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)

    # Clean images: per folder (= generator or real-photo source), how many are flagged as AI
    p, g = predict(model, test, tf, device)
    t = test.assign(prob_ai=p, folder=test.path.map(lambda s: Path(s).parent.name))
    per = (t.groupby(["source", "folder", "binary"])
            .agg(n=("prob_ai", "size"), flagged_ai=("prob_ai", lambda v: float((v >= 0.5).mean())),
                 mean_prob_ai=("prob_ai", "mean"))
            .reset_index().sort_values(["source", "binary", "flagged_ai"]))
    per.to_csv(out / "per_generator.csv", index=False)
    print("\nPer generator (clean): share flagged as AI (want ~1.0 for fakes, ~0.0 for reals)")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Generator confusion matrix on clean test images with a known generator (current class list)
    known = t.generator != IGNORE
    names = GENERATORS if len(ck["generators"]) <= len(GENERATORS) else ck["generators"]
    cm = confusion_matrix(t.generator[known], g[known.values], labels=range(len(names)))
    cm_df = pd.DataFrame(cm, index=names, columns=names)
    cm_df.to_csv(out / "generator_confusion.csv")
    print("\nGenerator confusion (rows = true):\n", cm_df)


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:4])
