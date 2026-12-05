import os
import pickle
import tempfile
import unittest

from PIL import Image

from src.augment import MatchJpeg, RandomCorruption, TEST_CONDITIONS, jpeg, jpeg_quality


def photo(size=(96, 64)):
    # smooth gradient plus some texture, so JPEG tables and resizing behave like on a real picture
    w, h = size
    img = Image.effect_noise(size, 40).convert("RGB")
    grad = Image.linear_gradient("L").resize(size).convert("RGB")
    return Image.blend(img, grad, 0.6)


class TestConditions(unittest.TestCase):
    def test_every_condition(self):
        img = photo()
        self.assertGreaterEqual(len(TEST_CONDITIONS), 5)
        for name, cond in TEST_CONDITIONS.items():
            out = cond(img)
            self.assertEqual(out.mode, "RGB", name)
            self.assertEqual(out.size, img.size, name)

    def test_clean_is_identity(self):
        img = photo()
        self.assertEqual(TEST_CONDITIONS["clean"](img).tobytes(), img.tobytes())

    def test_conditions_picklable(self):
        for cond in TEST_CONDITIONS.values():
            self.assertEqual(pickle.loads(pickle.dumps(cond)).steps, cond.steps)


class TestJpegQuality(unittest.TestCase):
    def test_estimates_saved_quality(self):
        img = photo()
        with tempfile.TemporaryDirectory() as d:
            for q in (50, 75, 90):
                p = os.path.join(d, f"q{q}.jpg")
                img.save(p, "JPEG", quality=q)
                self.assertLessEqual(abs(jpeg_quality(p) - q), 2, q)

    def test_non_jpeg_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.png")
            photo().save(p)
            self.assertIsNone(jpeg_quality(p))
            self.assertIsNone(jpeg_quality(os.path.join(d, "missing.jpg")))


class TestMatchJpeg(unittest.TestCase):
    def test_pickle_roundtrip(self):
        m = MatchJpeg({"genimage": [75, 90], "openfake": [60]}, deterministic=True)
        m2 = pickle.loads(pickle.dumps(m))
        self.assertEqual(m2.q, m.q)
        self.assertTrue(m2.deterministic)
        self.assertTrue(m2.applies_to("x/a.png", "openfake"))
        self.assertFalse(m2.applies_to("x/a.jpg", "openfake"))
        self.assertFalse(m2.applies_to("x/a.png", "unknown_source"))

    def test_call_is_deterministic_and_rgb(self):
        m = MatchJpeg({"s": [50, 70, 90]}, deterministic=True)
        img = photo()
        a, b = m(img, "p/1.png", "s"), m(img, "p/1.png", "s")
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual((a.mode, a.size), ("RGB", img.size))

    def test_legacy_state(self):
        m = MatchJpeg.__new__(MatchJpeg)
        m.__setstate__({"qualities": [80, 90], "deterministic": True})
        self.assertTrue(m.applies_to("a.png", "anything"))
        self.assertFalse(m.applies_to("a.webp", "anything"))  # the old version handled PNG/BMP only
        out = m(photo(), "a.png", "anything")
        self.assertEqual(out.size, photo().size)


class TestRandomCorruption(unittest.TestCase):
    def test_returns_pil_image(self):
        img = photo()
        rc = RandomCorruption(p=1.0)
        for _ in range(15):
            out = rc(img)
            self.assertIsInstance(out, Image.Image)
            self.assertEqual(out.mode, "RGB")

    def test_p_zero_is_identity(self):
        img = photo()
        self.assertIs(RandomCorruption(p=0.0)(img), img)

    def test_picklable(self):
        self.assertEqual(pickle.loads(pickle.dumps(RandomCorruption(0.3))).p, 0.3)

    def test_jpeg_helper(self):
        out = jpeg(photo(), 30)
        self.assertEqual(out.size, photo().size)


if __name__ == "__main__":
    unittest.main()
