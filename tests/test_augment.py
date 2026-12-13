import os
import pickle
import tempfile
import unittest

from PIL import Image

from src.augment import (ALL_CONDITIONS, SHARING_CONDITIONS, MatchJpeg, RandomCorruption, TEST_CONDITIONS, jpeg,
                         jpeg_quality, screenshot, wild_share, apply_condition)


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


class TestSharingConditions(unittest.TestCase):
    def test_kept_apart_from_the_calibration_list(self):
        # the calibration draws val corruptions from TEST_CONDITIONS by hash: adding to it would change them
        self.assertFalse(set(SHARING_CONDITIONS) & set(TEST_CONDITIONS))
        self.assertEqual(list(ALL_CONDITIONS), list(TEST_CONDITIONS) + list(SHARING_CONDITIONS))

    def test_every_size_and_repeatable(self):
        for size in ((32, 32), (300, 1000), (2048, 1536)):
            img = photo(size)
            for name, cond in SHARING_CONDITIONS.items():
                a, b = cond(img), cond(img)
                self.assertEqual(a.mode, "RGB", name)
                self.assertGreaterEqual(min(a.size), 8, name)
                self.assertEqual(a.tobytes(), b.tobytes(), name)  # fixed seed: same image, same result
                self.assertEqual(pickle.loads(pickle.dumps(cond)).steps, cond.steps)

    def test_screenshot_frames_the_resampled_image(self):
        img = photo((400, 300))
        out = screenshot(img, 1080)
        self.assertGreater(out.width, 1080)                     # 1080 px of image plus side margins
        self.assertEqual(out.getpixel((out.width // 2, 2)), (18, 18, 18))  # status bar
        self.assertEqual(out.getpixel((1, out.height // 2)), (245, 245, 245))  # margin
        tall = screenshot(photo((300, 3000)), 1080)            # very tall images are fitted to 1.7x the width
        self.assertLess(tall.height, 1.7 * 1080 * 1.3)


class TestWildShare(unittest.TestCase):
    def test_repeatable_per_key_and_varied_across_keys(self):
        img = photo((1400, 900))
        a, b = wild_share(img, "x/1.png"), wild_share(img, "x/1.png")
        self.assertEqual(a.tobytes(), b.tobytes())  # same file, same history (the val set is fixed)
        sizes = {wild_share(img, f"x/{k}.png").size for k in range(40)}
        self.assertGreater(len(sizes), 3)  # different files get different histories
        for k in range(40):
            out = wild_share(img, f"x/{k}.png")
            self.assertEqual(out.mode, "RGB")
            self.assertLessEqual(max(out.size), 1.2 * 1400)  # never upscaled (screenshot frames add a little)

    def test_small_images_and_apply_condition(self):
        for size in ((32, 32), (200, 150)):
            self.assertEqual(wild_share(photo(size), "s.png").mode, "RGB")
        img = photo()
        self.assertEqual(apply_condition(img, "wild", "k").tobytes(), wild_share(img, "k").tobytes())
        self.assertEqual(apply_condition(img, "jpeg_70").tobytes(), TEST_CONDITIONS["jpeg_70"](img).tobytes())
        self.assertEqual(apply_condition(img, "screenshot").size, SHARING_CONDITIONS["screenshot"](img).size)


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


class TestRandomCorruption(unittest.TestCase):
    def test_returns_pil_image(self):
        img = photo()
        rc = RandomCorruption(p=1.0)
        for _ in range(15):
            out = rc(img)
            self.assertIsInstance(out, Image.Image)
            self.assertEqual(out.mode, "RGB")

    def test_screenshot_step(self):
        rc = RandomCorruption(p=1.0)
        rc.DEGRADE = (("screenshot", 1.0),)  # instance attribute: only this step, every time
        sizes = set()
        for size in ((32, 32), (640, 480)):
            for _ in range(8):
                out = rc(photo(size))
                self.assertEqual(out.mode, "RGB")
                sizes.add(out.size)
        self.assertGreater(len(sizes), 4)  # random display widths (and frames)
        self.assertNotIn("DEGRADE", pickle.loads(pickle.dumps(RandomCorruption(0.3))).__dict__)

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
