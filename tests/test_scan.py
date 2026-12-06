import unittest

import numpy as np
from PIL import Image

from src.data import scan_boxes, scan_views
from src.predictor import SCAN_VIEWS, TILE_NAMES, ai_map, scan_reason


class TestScan(unittest.TestCase):
    def test_tiles_cover_the_whole_image(self):
        for w, h in [(1000, 600), (600, 1000), (224, 224), (32, 32), (1500, 500)]:
            boxes = scan_boxes(w, h)
            self.assertEqual(len(boxes), 9)
            covered = np.zeros((h, w), bool)
            for l, t, r, b in boxes:
                self.assertTrue(0 <= l < r <= w and 0 <= t < b <= h)
                self.assertEqual(r - l, b - t)  # square tiles
                covered[t:b, l:r] = True
            self.assertTrue(covered.all(), (w, h))

    def test_views(self):
        img = Image.effect_noise((640, 480), 40).convert("RGB")
        views = scan_views(img, 224)
        self.assertEqual(len(views), SCAN_VIEWS)
        self.assertTrue(all(v.size == (224, 224) for v in views))
        np.testing.assert_array_equal(np.asarray(views[1]), np.asarray(views[0])[:, ::-1])  # the mirror

    def test_ai_map_colors_follow_the_tiles(self):
        img = Image.new("RGB", (900, 900), (128, 128, 128))
        tiles = [0.0] * 9
        tiles[0] = 1.0  # top-left AI, everything else real
        m = np.asarray(ai_map(img, tiles)).astype(int)
        self.assertEqual(m.shape[:2], (768, 768))
        self.assertGreater(m[5, 5, 0], m[5, 5, 1])  # top-left corner: red
        self.assertGreater(m[-5, -5, 1], m[-5, -5, 0])  # bottom-right: green

    def test_reason_names_the_odd_part(self):
        tiles = [0.1] * 9
        tiles[8] = 0.95
        line = scan_reason(tiles, "Real")
        self.assertIn(TILE_NAMES[8], line)
        self.assertIn("edited or composited", line)
        self.assertIn("looks the same throughout", scan_reason([0.9] * 9, "AI-generated"))


if __name__ == "__main__":
    unittest.main()
