import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.build_manifest import auto_split, drop_duplicates, row, skipped


class TestDropDuplicates(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def mk(self, name, data, split, binary, source="s"):
        p = self.d / name
        p.write_bytes(data)
        return {"path": str(p).replace("\\", "/"), "binary": binary, "generator": 0, "source": source, "split": split}

    def run_dedup(self, rows):
        return drop_duplicates(pd.DataFrame(rows)).reset_index(drop=True)

    def names(self, df):
        return sorted(Path(p).name for p in df.path)

    def test_test_copy_wins_over_train_and_val(self):
        data = os.urandom(5000)
        out = self.run_dedup([self.mk("a_train.bin", data, "train", 1), self.mk("a_test.bin", data, "test", 1),
                              self.mk("a_val.bin", data, "val", 1)])
        self.assertEqual(self.names(out), ["a_test.bin"])

    def test_val_wins_over_train(self):
        data = os.urandom(5000)
        out = self.run_dedup([self.mk("t.bin", data, "train", 0), self.mk("v.bin", data, "val", 0)])
        self.assertEqual(self.names(out), ["v.bin"])

    def test_conflicting_labels_drop_the_group(self):
        data = os.urandom(5000)
        other = os.urandom(5000)
        out = self.run_dedup([self.mk("r.bin", data, "train", 0), self.mk("f.bin", data, "test", 1),
                              self.mk("keep.bin", other, "train", 1)])
        self.assertEqual(self.names(out), ["keep.bin"])

    def test_same_head_different_tail_both_kept(self):
        head = os.urandom(1 << 16)
        out = self.run_dedup([self.mk("x.bin", head + os.urandom(40_000), "train", 1),
                              self.mk("y.bin", head + os.urandom(40_000), "test", 1)])
        self.assertEqual(self.names(out), ["x.bin", "y.bin"])

    def test_big_identical_files_collapse(self):
        data = os.urandom(100_000)
        out = self.run_dedup([self.mk("x.bin", data, "train", 1), self.mk("y.bin", data, "test", 1)])
        self.assertEqual(self.names(out), ["y.bin"])

    def test_same_size_different_content_kept(self):
        out = self.run_dedup([self.mk("x.bin", os.urandom(3000), "train", 1),
                              self.mk("y.bin", os.urandom(3000), "train", 0)])
        self.assertEqual(len(out), 2)

    def test_unique_files_kept(self):
        out = self.run_dedup([self.mk("x.bin", b"a" * 10, "train", 1), self.mk("y.bin", b"b" * 20, "train", 0),
                              self.mk("z.bin", b"c" * 20, "train", 0)])
        self.assertEqual(len(out), 3)

    def test_no_two_files_share_a_size(self):
        # Regression: this used to crash (`.assign(size=...)` on an empty selection gave NaN paths).
        out = self.run_dedup([self.mk("x.bin", b"a" * 10, "train", 1), self.mk("y.bin", b"b" * 20, "val", 0),
                              self.mk("z.bin", b"c" * 30, "test", 0)])
        self.assertEqual(self.names(out), ["x.bin", "y.bin", "z.bin"])


class TestHelpers(unittest.TestCase):
    def test_skipped(self):
        self.assertTrue(skipped(Path("train/tiny-random-sd")))
        self.assertTrue(skipped(Path("train/Tiny-Random-Flux")))
        self.assertFalse(skipped(Path("train/flux.1-dev")))
        self.assertFalse(skipped(Path("train/real_laion")))

    def test_auto_split_deterministic(self):
        paths = [Path(f"data/raw/x/train/real/img_{i}.jpg") for i in range(2000)]
        a = [auto_split(p, 5) for p in paths]
        self.assertEqual(a, [auto_split(p, 5) for p in paths])
        share = a.count("val") / len(a)
        self.assertTrue(0.03 < share < 0.07, share)
        self.assertEqual(set(auto_split(p, 0) for p in paths), {"train"})
        self.assertEqual(set(auto_split(p, 100) for p in paths), {"val"})

    def test_row(self):
        r = row("a" + chr(92) + "b.png", "real", "src", "train")
        self.assertEqual((r["binary"], r["generator"], r["path"]), (0, 0, "a/b.png"))
        r = row("a/b.png", "flux", "src", "test")
        self.assertEqual((r["binary"], r["generator"]), (1, 7))
        self.assertEqual(row("a/b.png", None, "src", "test")["generator"], -100)


if __name__ == "__main__":
    unittest.main()
