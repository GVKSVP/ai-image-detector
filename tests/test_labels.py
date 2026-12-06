import unittest

from src.labels import GENERATORS, GEN_TO_IDX, IGNORE, generator_from_name

CASES = {
    "real": "real", "real_laion": "real", "real_pexels": "real", "Real": "real", "coco": "real", "ffhq": "real",
    "imagenet": "real", "nature": "real",
    "realistic-vision": "stable_diffusion", "realvisxl": "stable_diffusion", "sd-1.5": "stable_diffusion",
    "SD15": "stable_diffusion", "sdxl": "stable_diffusion", "stable-diffusion-3.5": "stable_diffusion",
    "juggernaut-xl": "stable_diffusion", "Wukong": "stable_diffusion", "dreamshaper_8": "stable_diffusion",
    "adm_imagenet": "other_diffusion", "ADM": "other_diffusion", "glide": "other_diffusion",
    "z-image-turbo": "other_diffusion", "ideogram": "other_diffusion", "recraft-v3": "other_diffusion",
    "hidream": "other_diffusion",
    "imagen-4.0": "google", "nano-banana-pro": "google", "gemini": "google",
    "gpt-image-1.5": "openai", "dall-e-3": "openai", "DALLE2": "openai", "openai-4o": "openai",
    "midjourney-7": "midjourney", "Midjourney": "midjourney", "mj": "midjourney",
    "chroma": "flux", "mystic": "flux", "amateur-photography": "flux", "flux.2-klein-9b": "flux",
    "flux-1.1-pro": "flux", "flux-2-pro-25-11-25": "flux",
    "4o-26-3-25": "openai", "google": "google", "other_diffusion": "other_diffusion", "gan": "gan", "recraft-v3-24-7-25": "other_diffusion", "halfmoon-4-4-25": "other_diffusion",
    "imagen-4-ultra-24-7-25": "google", "midjourney-5.2": "midjourney", "janus-7b": "other_diffusion",
    "BigGAN": "gan", "stylegan": "gan", "ProGAN": "gan",
    "fake": None, "ai": None, "unknown": None,
}


class TestLabels(unittest.TestCase):
    def test_folder_names(self):
        wrong = {k: (generator_from_name(k), v) for k, v in CASES.items() if generator_from_name(k) != v}
        self.assertEqual(wrong, {}, "name -> (got, expected)")

    def test_results_are_valid_classes(self):
        for name in CASES:
            r = generator_from_name(name)
            self.assertTrue(r is None or r in GEN_TO_IDX, name)

    def test_class_table(self):
        self.assertEqual(GENERATORS[0], "real")
        self.assertEqual(len(GENERATORS), 8)
        self.assertEqual(len(set(GENERATORS)), 8)
        self.assertEqual([GEN_TO_IDX[g] for g in GENERATORS], list(range(8)))
        self.assertLess(IGNORE, 0)


if __name__ == "__main__":
    unittest.main()
