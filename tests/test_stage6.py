"""Stage-6 phone-photo picker (no network)."""
import unittest

from src import download_extra as dx


def info(user, w=4000, mime="image/jpeg", lic="CC BY-SA 4.0", thumb=True, h=3000):
    return {"user": user, "width": w, "height": h, "mime": mime,
            "thumburl": "https://upload.example/thumb.jpg" if thumb else None,
            "extmetadata": {"LicenseShortName": {"value": lic}}}


class TestPhonePick(unittest.TestCase):
    def test_filters(self):
        infos = {"File:a.jpg": info("u1"), "File:b.png": info("u2", mime="image/png"),
                 "File:c.jpg": info("u3", lic="All rights reserved"), "File:d.jpg": info("u4", w=1500, h=1100),
                 "File:e.jpg": info("u5", thumb=False), "File:f.jpg": info("u6", lic="CC0")}
        got = {t for t, _ in dx.phone_pick(infos, 10, {})}
        self.assertEqual(got, {"File:a.jpg", "File:f.jpg"})

    def test_uploader_caps(self):
        infos = {f"File:{i}.jpg": info("busy") for i in range(50)}
        infos.update({f"File:x{i}.jpg": info(f"u{i}") for i in range(5)})
        count = {}
        got = dx.phone_pick(infos, 100, count, per_user_cat=15, per_user_all=60)
        self.assertEqual(sum(ii["user"] == "busy" for _, ii in got), 15)
        self.assertEqual(len(got), 20)
        # the overall cap carries over to the next category
        count["busy"] = 59
        got2 = dx.phone_pick({f"File:y{i}.jpg": info("busy") for i in range(10)}, 100, count)
        self.assertEqual(len(got2), 1)

    def test_fixed_order_and_limit(self):
        infos = {f"File:{i}.jpg": info(f"u{i}") for i in range(30)}
        a = [t for t, _ in dx.phone_pick(infos, 7, {})]
        b = [t for t, _ in dx.phone_pick(dict(reversed(list(infos.items()))), 7, {})]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 7)

    def test_held_out_by_uploader(self):
        users = [f"user{i}" for i in range(200)]
        out = {u: {dx.phone_dest(f"File:{u}_{k}.jpg", u).parts[2] for k in range(5)} for u in users}
        self.assertTrue(all(len(v) == 1 for v in out.values()))      # all of one uploader's photos together
        test_share = sum(v == {"real_test"} for v in out.values()) / len(users)
        self.assertTrue(0.05 < test_share < 0.3)
        p = dx.phone_dest("File:x.jpg", "user0")
        self.assertTrue(p.name.startswith("real_phone_") and p.parent.name == "real_phone")


if __name__ == "__main__":
    unittest.main()


class TestPhonesSkip(unittest.TestCase):
    def test_api_failure_skips_category(self):
        """A Commons failure in one category is counted and skipped; the next category still runs and is marked."""
        import tempfile
        from pathlib import Path
        from unittest import mock
        calls = []

        def fake_cat(cat, rows, user_count, meta_path):
            calls.append(cat)
            if cat == "A":
                raise RuntimeError("Commons API failed")
            return 3, 3, 10

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(dx, "META", Path(d)), mock.patch.object(dx, "PHONE_CATS", ["A", "B"]), \
                mock.patch.object(dx, "_phone_cat", fake_cat):
            failed = dx.phones()
            marks = list((Path(d) / "commons_phones").glob("*.done"))
            self.assertEqual(calls, ["A", "B"])
            self.assertEqual(failed, 1)
            self.assertEqual(len(marks), 1)          # only B is done; a rerun retries A
            calls.clear()
            dx.phones()
            self.assertEqual(calls, ["A"])
