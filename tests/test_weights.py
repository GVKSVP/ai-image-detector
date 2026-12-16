"""src.weights: packing the app's ensemble and downloading it again (no network: the download is faked)."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from src import weights
from src.model import checkpoint_identity, load_detector
from tests.test_ensemble import save_member


class TestWeights(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)
        for d in ("a", "b", "ensemble"):
            Path("checkpoints", d).mkdir(parents=True)
        save_member("checkpoints/a/best.pt", 0, 6, 0.98)
        save_member("checkpoints/b/best.pt", 1, 5, 0.96)
        self.spec = Path("checkpoints/ensemble/ab.ens.json")
        self.spec.write_text(json.dumps({"members": ["checkpoints/a/best.pt", "checkpoints/b/best.pt"]}))
        self.spec.with_suffix(".calib.json").write_text("{}")
        Path("NOTE.md").write_text("license")
        self.files = weights.pack("release", "weights.json", "https://example.test/v1", self.spec, ["NOTE.md"])

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def get(self, change=lambda b: b):
        def urlopen(req, timeout):
            return io.BytesIO(change(Path("release", req.full_url.rsplit("/", 1)[1]).read_bytes()))
        with mock.patch("urllib.request.urlopen", urlopen), contextlib.redirect_stdout(io.StringIO()):
            return weights.get("weights.json")

    def test_round_trip(self):
        self.assertEqual([f["asset"] for f in self.files],
                         ["ensemble-ab.ens.json", "ensemble-ab.ens.calib.json", "a-best.pt", "b-best.pt", "NOTE.md"])
        x = torch.randn(2, 3, 160, 160)
        with torch.no_grad():
            before = load_detector(self.spec)[0](x)[0]
        ident = checkpoint_identity(self.spec)
        Path("checkpoints").rename("original")
        self.assertEqual(self.get(), 5)
        self.assertEqual(checkpoint_identity(self.spec), ident)  # its calibration still belongs to it
        with torch.no_grad():
            after = load_detector(self.spec)[0](x)[0]
        torch.testing.assert_close(after, before, atol=0.01, rtol=0)
        self.assertEqual(self.get(), 0)

    def test_own_file_is_kept(self):
        own = Path("checkpoints/a/best.pt").read_bytes()
        self.get()
        self.assertEqual(Path("checkpoints/a/best.pt").read_bytes(), own)

    def test_wrong_download_is_refused(self):
        Path("checkpoints/a/best.pt").unlink()
        for change in (lambda b: b[:-1] + bytes([b[-1] ^ 1]), lambda b: b[:100], lambda b: b + b"x"):
            with self.assertRaises(ValueError):
                self.get(change)
            self.assertEqual(list(Path("checkpoints/a").iterdir()), [])

    def test_paths_stay_in_checkpoints(self):
        for bad in ("../x.pt", "checkpoints/../../x", "/etc/x", "C:/x", "src/model.py", "checkpoints\\..\\x"):
            with self.assertRaises(ValueError):
                weights._safe(bad)


if __name__ == "__main__":
    unittest.main()
