"""Two-head detector: real/fake + which generator."""
import timm
import torch
from torch import nn

from src.labels import GENERATORS


class Detector(nn.Module):
    def __init__(self, backbone="vit_base_patch16_clip_224.openai", pretrained=True, dropout=0.2):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.binary_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))
        self.gen_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, len(GENERATORS)))

    def forward(self, x):
        f = self.backbone(x)
        return self.binary_head(f).squeeze(1), self.gen_head(f)

    def data_config(self):
        return timm.data.resolve_model_data_config(self.backbone)


def load_detector(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = Detector(ckpt["backbone"], pretrained=False)
    m.load_state_dict(ckpt["model"])
    return m.to(device).eval(), ckpt
