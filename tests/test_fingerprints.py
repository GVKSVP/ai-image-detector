import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.fingerprints import MIN_IMAGES, FingerprintBank

D = 16


def fake_embed(raws):
    """A file's 'fingerprint' is its bytes interpreted as a direction: b'<k>:<noise seed>'."""
    out = []
    for r in raws:
        k, seed = r.decode().split(":")
        v = np.zeros(D, np.float32)
        v[int(k)] = 5.0
        out.append(v + np.random.default_rng(int(seed)).normal(0, 1, D))
    return np.stack(out)


class TestFingerprintBank(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, name, k, n):
        d = self.root / name
        d.mkdir()
        for i in range(n):
            (d / f"{i}.png").write_bytes(f"{k}:{i}".encode())

    def bank(self):
        b = FingerprintBank(fake_embed, self.root / "none.pt", root=self.root)
        b.reload()
        return b

    def test_empty_bank_matches_nothing(self):
        self.assertIsNone(self.bank().match(np.ones(D)))

    def test_too_few_examples_are_skipped(self):
        self.make("tiny", 0, MIN_IMAGES - 1)
        b = FingerprintBank(fake_embed, self.root / "none.pt", root=self.root)
        s = b.reload()
        self.assertEqual(s["generators"], {})
        self.assertIn("tiny", s["skipped"])

    def test_matches_own_kind_not_others(self):
        self.make("gen_a", 0, 20)
        self.make("gen_b", 1, 20)
        b = self.bank()
        a_like = fake_embed([b"0:999"])[0]
        m = b.match(a_like)
        self.assertEqual(m["name"], "gen_a")
        self.assertTrue(m["match"])
        unrelated = fake_embed([b"7:998"])[0]
        self.assertFalse(b.match(unrelated)["match"])

    def test_reference_file_raises_the_cutoff(self):
        self.make("gen_a", 0, 20)
        refs = fake_embed([f"0:{1000 + i}".encode() for i in range(50)])  # references look like gen_a
        np.savez(self.root / "m.refs.npz", features=refs)
        b = FingerprintBank(fake_embed, self.root / "m.pt", root=self.root)
        s = b.reload()
        self.assertTrue(s["reference_file"])
        no_refs = self.bank().items["gen_a"]["threshold"]
        self.assertGreater(b.items["gen_a"]["threshold"], no_refs)


if __name__ == "__main__":
    unittest.main()
