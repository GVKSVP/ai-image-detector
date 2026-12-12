"""Stage-5 pieces of src.download_extra: real photos from parquet shards, the held-out real_test split, resume."""
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from src import download_data
from src import download_extra as dx


def img_bytes(fmt, color):
    buf = io.BytesIO()
    Image.new("RGB", (16, 12), color).save(buf, fmt)
    return buf.getvalue()


class TestRealDest(unittest.TestCase):
    def test_held_out_goes_to_real_test_rest_to_openfake_train(self):
        names = [f"real_pets_{i:04x}.jpg" for i in range(400)]
        out = next(n for n in names if dx.held_out(n))
        inn = next(n for n in names if not dx.held_out(n))
        self.assertEqual(dx.real_dest("real_pets", out).parts[-4:], ("real_test", "test", "real_pets", out))
        self.assertEqual(dx.real_dest("real_pets", inn).parts[-4:], ("openfake", "train", "real_pets", inn))

    def test_sets_are_real_folders(self):  # build_manifest labels real_* folders as real photos
        self.assertTrue(all(k.startswith("real_") for k in dx.REAL_SETS))


class TestRealSet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.raw, self.dl = root / "raw", root / "dl"
        self.jpg, self.png = img_bytes("JPEG", "red"), img_bytes("PNG", "blue")
        rows = [{"bytes": self.jpg, "path": None}, {"bytes": self.jpg, "path": None},  # same photo asked twice
                {"bytes": self.png, "path": None}, {"bytes": b"not an image", "path": None},
                {"bytes": None, "path": None}]
        self.parquet = root / "src.parquet"
        pq.write_table(pa.table({"image": rows, "question": [str(i) for i in range(5)]}), self.parquet, row_group_size=2)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_download(self, repo, fn, dest, sha256=None):
        self.calls.append((repo, fn, sha256))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.parquet.read_bytes())
        return dest

    def run_set(self):
        sib = {"data/train-00000-of-00001.parquet": {"lfs": {"sha256": "abc"}}, "data/other.parquet": {}, "README.md": {}}
        with mock.patch.object(dx, "RAW", self.raw), mock.patch.object(dx, "META", self.raw / "_meta"), \
                mock.patch.object(dx, "siblings", lambda repo: sib), \
                mock.patch.object(download_data, "fast_download", self.fake_download), \
                mock.patch.dict(os.environ, {"DOWNLOAD_TMP": str(self.dl)}):
            return dx.real_set("real_pets")

    def test_saves_each_image_once_as_stored_and_marks_the_shard(self):
        self.assertEqual(self.run_set(), 0)
        self.assertEqual(self.calls, [("timm/oxford-iiit-pet", "data/train-00000-of-00001.parquet", "abc")])
        files = sorted(p for p in self.raw.rglob("*") if p.is_file() and "_meta" not in p.parts)
        self.assertEqual(sorted(p.suffix for p in files), [".jpg", ".png"])   # duplicate, garbage and empty skipped
        self.assertEqual({p.read_bytes() for p in files}, {self.jpg, self.png})  # bytes never re-encoded
        for p in files:
            self.assertTrue(p.name.startswith("real_pets_"))
            self.assertEqual(p.parent.name, "real_pets")
            self.assertIn(p.parts[-4], ("openfake", "real_test"))
        self.assertEqual(len(list((self.raw / "_meta" / "real_sets").glob("*.done"))), 1)
        self.assertFalse(any(self.dl.rglob("*.parquet")))  # the downloaded shard is removed

    def test_second_run_skips_finished_shards(self):
        self.run_set()
        self.calls.clear()
        self.run_set()
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
