import unittest

from src.report import seen_in_training

TRAIN = {"recraft-v3-24-7-25", "ideogram", "flux.2-klein-4b", "midjourney-6", "sdxl"}


class TestSeenInTraining(unittest.TestCase):
    def test_same_name_with_date_suffix(self):
        self.assertTrue(seen_in_training("recraft-v3", TRAIN))
        self.assertTrue(seen_in_training("SDXL", TRAIN))

    def test_alias(self):
        self.assertTrue(seen_in_training("ideogram-2.0", TRAIN))

    def test_siblings_and_new_versions_stay_unseen(self):
        for f in ("flux.2-klein-9b", "midjourney-7", "recraft-v2", "recraft", "gpt-image-2"):
            self.assertFalse(seen_in_training(f, TRAIN), f)


if __name__ == "__main__":
    unittest.main()
