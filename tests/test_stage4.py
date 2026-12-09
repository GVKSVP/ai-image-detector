"""Stage-4 pieces: folder weights in the sampler, the held-out split and the tar index of src.download_extra."""
import io
import tarfile
import unittest
from unittest import mock

import pandas as pd

from src import download_extra as dx
from src.data import sample_weights


def frame():
    rows = [("openfake", 0, f"data/raw/openfake/train/real_laion/{i}.jpg") for i in range(6)]
    rows += [("openfake", 1, f"data/raw/openfake/train/sdxl/{i}.png") for i in range(4)]
    rows += [("openfake", 1, f"data/raw/openfake/train/midjourney-7/{i}.png") for i in range(2)]
    rows += [("cifake", b, f"data/raw/cifake/train/{'real' if b == 0 else 'fake'}/{i}.jpg") for b in (0, 1) for i in range(3)]
    return pd.DataFrame(rows, columns=["source", "binary", "path"])


class TestFolderWeights(unittest.TestCase):
    def test_without_folder_weights_every_group_gets_its_share(self):
        df = frame()
        w = sample_weights(df, {"openfake": 2.0, "cifake": 0.3})
        g = w.groupby([df.source, df.binary]).sum()
        self.assertAlmostEqual(g[("openfake", 0)], 2.0)
        self.assertAlmostEqual(g[("openfake", 1)], 2.0)
        self.assertAlmostEqual(g[("cifake", 1)], 0.3)
        self.assertEqual(w[df.binary.eq(1) & df.source.eq("openfake")].nunique(), 1)  # uniform inside the group

    def test_folder_weight_boosts_the_folder_keeps_group_totals(self):
        df = frame()
        w = sample_weights(df, {"openfake": 2.0, "cifake": 0.3}, {"midjourney-7": 5.0})
        g = w.groupby([df.source, df.binary]).sum()
        for key, total in {("openfake", 0): 2.0, ("openfake", 1): 2.0, ("cifake", 0): 0.3, ("cifake", 1): 0.3}.items():
            self.assertAlmostEqual(g[key], total)
        mj = w[df.path.str.contains("midjourney-7")].iloc[0]
        sd = w[df.path.str.contains("/sdxl/")].iloc[0]
        self.assertAlmostEqual(mj / sd, 5.0)
        self.assertAlmostEqual(w[df.path.str.contains("real_laion")].iloc[0], 2.0 / 6)  # reals untouched


class TestHeldOut(unittest.TestCase):
    def test_deterministic_and_about_the_right_share(self):
        names = [f"img_{i}.png" for i in range(4000)]
        first = [dx.held_out(n) for n in names]
        self.assertEqual(first, [dx.held_out(n) for n in names])
        self.assertTrue(0.12 < sum(first) / len(names) < 0.18)
        self.assertIn("weak_test", str(dx.dest("midjourney-7", next(n for n, h in zip(names, first) if h))))
        self.assertIn("openfake", str(dx.dest("midjourney-7", next(n for n, h in zip(names, first) if not h))))


class TestTarIndex(unittest.TestCase):
    def test_headers_give_name_offset_and_size(self):
        buf = io.BytesIO()
        files = {"mj-a.png": b"\x89PNG" + b"x" * 1000, "mj-a.json": b"{}", "mj-" + "b" * 120 + ".png": b"y" * 513}
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:  # GNU: long names use an 'L' entry
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        raw = buf.getvalue()

        def fake_get(url, rng=None, tries=6):
            return raw[rng[0]:rng[1] + 1]

        with mock.patch.object(dx, "get", fake_get), mock.patch.object(dx, "cdn", lambda u: u):
            rows = dx._tar_headers(7)
        self.assertEqual([r[0] for r in rows], list(files))
        for name, part, off, size in rows:
            self.assertEqual(part, 7)
            self.assertEqual(raw[off:off + size], files[name])


if __name__ == "__main__":
    unittest.main()
