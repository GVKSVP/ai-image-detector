"""Ensemble spec (src.model): loads like a checkpoint, averages the members' logits, member 0's features."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.labels import GENERATORS
from src.model import Detector, checkpoint_identity, is_ensemble, load_detector

BACKBONE = "test_vit"  # timm's tiny test ViT, random weights (no download)


def save_member(path, seed, epoch, auc, size=160, mean=(0.5, 0.5, 0.5)):
    torch.manual_seed(seed)
    m = Detector(BACKBONE, pretrained=False)
    torch.save({"model": m.state_dict(), "backbone": BACKBONE, "generators": list(GENERATORS),
                "image_size": size, "mean": list(mean), "std": [0.5, 0.5, 0.5], "epoch": epoch,
                "val": {"auc": auc}}, path)


class TestEnsemble(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.a, self.b, self.spec = d / "a.pt", d / "b.pt", d / "ab.ens.json"
        save_member(self.a, 0, 6, 0.98)
        save_member(self.b, 1, 5, 0.96)
        self.spec.write_text(json.dumps({"members": [str(self.a), str(self.b)]}), encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def test_average_and_features(self):
        ens, ck = load_detector(self.spec)
        (ma, _), (mb, _) = load_detector(self.a), load_detector(self.b)
        x = torch.randn(3, 3, 160, 160)
        with torch.no_grad():
            lb, lg = ens(x)
            la, ga = ma(x)
            lbb, gb = mb(x)
            _, _, f = ens.logits_and_features(x)
            fa = ma.backbone(x)
        torch.testing.assert_close(lb, (la + lbb) / 2)
        torch.testing.assert_close(lg, (ga + gb) / 2)
        torch.testing.assert_close(f, fa)
        self.assertIs(ens.backbone, ens.members[0].backbone)
        self.assertEqual(ck["generators"], list(GENERATORS))
        self.assertEqual(ck["image_size"], 160)

    def test_identity(self):
        self.assertTrue(is_ensemble(self.spec))
        self.assertFalse(is_ensemble(self.a))
        ident = checkpoint_identity(self.spec)
        self.assertEqual(ident["epoch"], "6+5")
        self.assertAlmostEqual(ident["val_auc"], 0.97)
        _, ck = load_detector(self.spec)
        self.assertEqual((ck["epoch"], ck["val"]["auc"]), (ident["epoch"], ident["val_auc"]))
        self.assertEqual(checkpoint_identity(self.a), {"epoch": 6, "val_auc": 0.98})

    def test_mismatch_and_single_member(self):
        save_member(self.b, 1, 5, 0.96, mean=(0.4, 0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "differs in mean"):
            load_detector(self.spec)
        self.spec.write_text(json.dumps({"members": [str(self.a)]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "at least 2"):
            load_detector(self.spec)


if __name__ == "__main__":
    unittest.main()
