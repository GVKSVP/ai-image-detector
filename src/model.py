"""Two-head detector: real/fake + which generator. An ensemble of several is described by a small JSON
spec (ENSEMBLE_SUFFIX) and loads like a checkpoint: load_detector(spec) gives one model whose logits are
the members' average."""
import json
from pathlib import Path

import timm
import torch
from torch import nn

from src.labels import GENERATORS, GENERATORS_V1


class Detector(nn.Module):
    def __init__(self, backbone="vit_base_patch16_clip_224.openai", pretrained=True, dropout=0.2,
                 num_generators=len(GENERATORS), drop_path=0.0):
        super().__init__()
        self.backbone_name = backbone
        # drop_path: stochastic depth (randomly skips residual blocks while training; no effect at inference)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path)
        d = self.backbone.num_features
        self.binary_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))
        self.gen_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, num_generators))

    def forward(self, x):
        f = self.backbone(x)
        return self.binary_head(f).squeeze(1), self.gen_head(f)

    def data_config(self):
        return timm.data.resolve_model_data_config(self.backbone)


def checkpoint_generators(ckpt) -> list:
    """Class names a checkpoint was trained with (old checkpoints: the original 6)."""
    return list(ckpt.get("generators", GENERATORS_V1))


def load_weights(model: Detector, ckpt) -> str:
    """Load a checkpoint into `model`, growing the generator head if the model has more classes.
    Old rows are copied (class indices 0..k-1 never change); new rows keep their fresh init."""
    state = dict(ckpt["model"])
    w, b = state.pop("gen_head.1.weight"), state.pop("gen_head.1.bias")
    res = model.load_state_dict(state, strict=False)
    missing = set(res.missing_keys) - {"gen_head.1.weight", "gen_head.1.bias"}
    if missing or res.unexpected_keys:
        raise ValueError(f"checkpoint does not match the model: missing {sorted(missing)[:5]}, "
                         f"unexpected {res.unexpected_keys[:5]}")
    head = model.gen_head[1]
    k = w.shape[0]
    if k > head.out_features:
        raise ValueError(f"checkpoint has {k} generator classes, model only {head.out_features}")
    with torch.no_grad():
        head.weight[:k] = w
        head.bias[:k] = b
    return f"loaded {k} generator rows into a {head.out_features}-class head" if k < head.out_features else "loaded all weights"


ENSEMBLE_SUFFIX = ".ens.json"  # e.g. checkpoints/ensemble/v2v3.ens.json: {"members": ["checkpoints/v2/best.pt", ...]}


class Ensemble(nn.Module):
    """Members with the same classes and input size; the binary and generator logits are the mean of
    theirs. The input is normalized as member 0 expects; a member trained with another mean / std (e.g.
    DINOv3: ImageNet statistics, CLIP: its own) gets it re-normalized. Member 0 supplies the features
    (fingerprints) and the Grad-CAM layer."""

    def __init__(self, members, norms=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.backbone = self.members[0].backbone  # the same module, not a copy
        # per member i > 0: x_i = x * a + b turns member 0's normalization into member i's (None = same)
        self.renorm = [None]
        for i in range(1, len(members)):
            if norms is None or [list(v) for v in norms[i]] == [list(v) for v in norms[0]]:
                self.renorm.append(None)
            else:
                (m0, s0), (mi, si) = norms[0], norms[i]
                t = lambda v: torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1)
                self.register_buffer(f"renorm_a{i}", t(s0) / t(si))
                self.register_buffer(f"renorm_b{i}", (t(m0) - t(mi)) / t(si))
                self.renorm.append(i)

    def _input(self, x, i):
        if self.renorm[i] is None:
            return x
        return x * getattr(self, f"renorm_a{i}").to(x.dtype) + getattr(self, f"renorm_b{i}").to(x.dtype)

    def logits_and_features(self, x):
        f = self.members[0].backbone(x)
        outs = [(self.members[0].binary_head(f).squeeze(1), self.members[0].gen_head(f))]
        outs += [m(self._input(x, i)) for i, m in enumerate(self.members) if i > 0]
        return (torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0), f)

    def forward(self, x):
        return self.logits_and_features(x)[:2]


def is_ensemble(path) -> bool:
    return str(path).endswith(ENSEMBLE_SUFFIX)


def checkpoint_identity(path) -> dict:
    """What a calibration file is tied to: {"epoch", "val_auc"}. For an ensemble, from its members."""
    if is_ensemble(path):
        ids = [checkpoint_identity(m) for m in ensemble_members(path)]
        return {"epoch": "+".join(str(i["epoch"]) for i in ids),
                "val_auc": sum(i["val_auc"] for i in ids) / len(ids)}
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": ck.get("epoch"), "val_auc": ck["val"]["auc"]}


def ensemble_members(path) -> list:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    members = spec["members"]
    if len(members) < 2:
        raise ValueError(f"{path}: an ensemble needs at least 2 members")
    return members


def _load_ensemble(path, device):
    loaded = [load_detector(m, device) for m in ensemble_members(path)]
    first = loaded[0][1]
    norm = lambda v: list(v) if isinstance(v, (list, tuple)) else v
    for m, (_, ck) in zip(ensemble_members(path)[1:], loaded[1:]):
        for k in ("generators", "image_size"):  # mean / std may differ: the ensemble re-normalizes
            if norm(ck[k]) != norm(first[k]):
                raise ValueError(f"{path}: member {m} differs in {k}")
    ids = [{"epoch": ck.get("epoch"), "val_auc": ck["val"]["auc"]} for _, ck in loaded]
    ck = {k: first[k] for k in ("generators", "image_size", "mean", "std", "backbone")}
    ck.update(epoch="+".join(str(i["epoch"]) for i in ids), val={"auc": sum(i["val_auc"] for i in ids) / len(ids)},
              members=ensemble_members(path))
    norms = [(ck_i["mean"], ck_i["std"]) for _, ck_i in loaded]
    return Ensemble([m for m, _ in loaded], norms).to(device).eval(), ck


# best first (README: "Which model"): v2 + v3 + DINOv3, then stage 2 + stage 3, all averaged
ENSEMBLES = [Path("checkpoints/ensemble/v2v6dino.ens.json"), Path("checkpoints/ensemble/v2v3dino.ens.json"),
             Path("checkpoints/ensemble/v2v3.ens.json")]


def default_checkpoint() -> str:
    """The model the app and tools use: CHECKPOINT env var, else the first ensemble in ENSEMBLES whose spec
    and members are all here, else the config's train.checkpoint if trained, else the first model."""
    import logging
    import os

    import yaml
    if os.getenv("CHECKPOINT"):
        return os.environ["CHECKPOINT"]
    for ens in ENSEMBLES:
        try:
            if ens.exists() and all(Path(m).exists() for m in ensemble_members(ens)):
                return ens.as_posix()
        except (ValueError, KeyError) as e:  # unreadable spec: try the next one
            logging.getLogger(__name__).warning("ignoring %s: %r", ens, e)
    path = yaml.safe_load(open("configs/config.yaml"))["train"]["checkpoint"]
    return path if Path(path).exists() else "checkpoints/best.pt"


def load_detector(ckpt_path, device="cpu"):
    if is_ensemble(ckpt_path):
        return _load_ensemble(ckpt_path, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    gens = checkpoint_generators(ckpt)
    m = Detector(ckpt["backbone"], pretrained=False, num_generators=len(gens))
    m.load_state_dict(ckpt["model"])
    ckpt["generators"] = gens
    return m.to(device).eval(), ckpt
