"""Predictor.predict with the scan and explanations, on a tiny random 2-model ensemble (CPU, no download).

What the website relies on: it shows the quick verdict (explain=false) first and then replaces it with the
explain=true result, so both calls must give the same numbers. The survival test scores the corrupted
copies in a second model pass; each of its numbers must be that copy's own score."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.augment import TEST_CONDITIONS
from src.model import checkpoint_identity
from src.predictor import SCAN_VIEWS, STABILITY_CONDITIONS, Predictor
from tests.test_ensemble import save_member

BAND = [0.4, 0.6]


def calib(identity):
    sec = {"binary_temperature": 1.3, "generator_temperature": 0.9, "threshold": 0.5, "uncertain_band": BAND}
    modes = {"cautious": {"threshold": 0.8, "uncertain_band": [0.6, 0.8]},
             "sensitive": {"threshold": 0.2, "uncertain_band": [0.1, 0.2]}}
    return {**identity_keys(identity), **sec, "scan": {**sec, "views": SCAN_VIEWS, "modes": modes}}


def identity_keys(identity):
    return {"checkpoint_epoch": identity["epoch"], "checkpoint_val_auc": identity["val_auc"]}


class TestPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = Path(cls.dir.name)
        a, b, spec = d / "a.pt", d / "b.pt", d / "ab.ens.json"
        save_member(a, 0, 6, 0.98)
        save_member(b, 1, 5, 0.96)
        spec.write_text(json.dumps({"members": [str(a), str(b)]}), encoding="utf-8")
        spec.with_suffix(".calib.json").write_text(json.dumps(calib(checkpoint_identity(spec))), encoding="utf-8")
        cls.p = Predictor(str(spec), device="cpu", workers=4, scan_default=True)
        cls.img = Image.effect_noise((300, 220), 60).convert("RGB")
        buf = io.BytesIO()
        cls.img.save(buf, format="PNG")
        cls.raw = buf.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.p.pool.shutdown()
        cls.p.runner.shutdown()
        cls.dir.cleanup()

    def test_calibrated_scan_is_used(self):
        self.assertTrue(self.p.info["calibrated"])
        self.assertTrue(self.p.use_scan())

    def test_explain_gives_the_quick_verdict(self):
        quick = self.p.predict(self.raw, explain=False)
        full = self.p.predict(self.raw, explain=True, image_format="jpeg")
        for k in ("verdict", "pixel_verdict", "prob_ai", "generator_probs"):
            self.assertEqual(quick[k], full[k], k)
        self.assertEqual(quick["scan"]["tiles"], full["scan"]["tiles"])

    def test_survival_numbers_are_each_copys_own_score(self):
        full = self.p.predict(self.raw, explain=True, image_format="jpeg")
        self.assertEqual(list(full["stability"]), list(STABILITY_CONDITIONS))
        alone = self.p.predict_batch([TEST_CONDITIONS[c](self.img) for c in STABILITY_CONDITIONS])
        for c, r in zip(STABILITY_CONDITIONS, alone):
            self.assertAlmostEqual(full["stability"][c], r["prob_ai"], places=5, msg=c)

    def test_explanation_images(self):
        full = self.p.predict(self.raw, explain=True, image_format="jpeg")
        for k in ("gradcam_jpeg", "ai_map_jpeg", "spectrum_jpeg"):
            Image.open(io.BytesIO(base64.b64decode(full[k]))).verify()
        quick = self.p.predict(self.raw, explain=False)
        self.assertFalse(any(k in quick for k in ("gradcam_jpeg", "ai_map_jpeg", "spectrum_jpeg", "stability")))

    def test_every_alert_level_from_one_pass(self):
        # the website draws all three levels on one gauge from a single result
        one = self.p.predict(self.raw, explain=False)
        self.assertEqual(set(one["cutoffs"]), {"cautious", "balanced", "sensitive"})
        self.assertEqual(one["cutoffs"]["cautious"], {"threshold": 0.8, "uncertain_band": [0.6, 0.8]})
        self.assertEqual(one["cutoffs"]["balanced"], {"threshold": 0.5, "uncertain_band": BAND})
        for m in ("cautious", "balanced", "sensitive"):
            r = self.p.predict(self.raw, explain=False, mode=m)
            self.assertEqual(r["verdict"], one["verdict_by_mode"][m], m)
            self.assertEqual(r["verdict_by_mode"], one["verdict_by_mode"], m)


if __name__ == "__main__":
    unittest.main()
