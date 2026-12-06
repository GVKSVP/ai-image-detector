import unittest

import torch
from PIL import Image

from src.expert import NativeCrop, NoiseExpert, expert_views, highpass_bank


class TestExpert(unittest.TestCase):
    def test_highpass_ignores_flat_color(self):
        """The filters only respond to change: a flat image (any color) gives a zero residual."""
        bank = highpass_bank()
        self.assertEqual(tuple(bank.shape), (9, 1, 5, 5))
        x = torch.ones(1, 3, 32, 32) * torch.tensor([0.2, 0.5, 0.9]).view(1, 3, 1, 1) * 255
        r = torch.nn.functional.conv2d(x, bank, padding=2, groups=3)[..., 4:-4, 4:-4]
        self.assertLess(float(r.abs().max()), 1e-3)

    def test_native_crop_never_resizes_big_images(self):
        img = Image.effect_noise((800, 600), 40).convert("RGB")
        x = NativeCrop(256, train=False)(img)
        self.assertEqual(tuple(x.shape), (3, 256, 256))
        left, top = (800 - 256) // 2, (600 - 256) // 2
        ref = torch.tensor(list(img.crop((left, top, left + 256, top + 256)).getdata()), dtype=torch.float32)
        self.assertTrue(torch.allclose(x.permute(1, 2, 0).reshape(-1, 3) * 255, ref, atol=0.5))  # same pixels

    def test_small_images_are_scaled_up(self):
        for train in (True, False):
            self.assertEqual(tuple(NativeCrop(256, train)(Image.new("RGB", (32, 48))).shape), (3, 256, 256))

    def test_views_and_forward(self):
        views = expert_views(Image.effect_noise((300, 1000), 40).convert("RGB"), 256)
        self.assertEqual(len(views), 5)
        self.assertTrue(all(tuple(v.shape) == (3, 256, 256) for v in views))
        m = NoiseExpert(pretrained=False).eval()
        with torch.no_grad():
            self.assertEqual(tuple(m(torch.stack(views[:2])).shape), (2,))


if __name__ == "__main__":
    unittest.main()
