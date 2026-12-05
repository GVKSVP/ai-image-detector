"""Two-head detector: real/fake + which generator."""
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


def load_detector(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    gens = checkpoint_generators(ckpt)
    m = Detector(ckpt["backbone"], pretrained=False, num_generators=len(gens))
    m.load_state_dict(ckpt["model"])
    ckpt["generators"] = gens
    return m.to(device).eval(), ckpt
