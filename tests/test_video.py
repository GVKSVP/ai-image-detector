import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from src import provenance, video


def clip(n=30, size=(160, 96), fps=10):
    """A small mp4v clip (OpenCV's bundled FFmpeg can write it on every platform) whose brightness
    rises frame by frame, so a frame's position can be read back from its pixels."""
    fd, p = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), int(255 * i / (n - 1)), np.uint8))
    w.release()
    raw = open(p, "rb").read()
    os.remove(p)
    return raw


class TestReadFrames(unittest.TestCase):
    def test_even_sample_in_order(self):
        frames, info = video.read_frames(clip(), 6)
        self.assertEqual(info["frames_total"], 30)
        self.assertEqual(info["frames_sampled"], 6)
        self.assertEqual((info["width"], info["height"]), (160, 96))
        self.assertAlmostEqual(info["duration_s"], 3.0, places=1)
        times = [t for t, _ in frames]
        self.assertEqual(times, sorted(times))
        self.assertAlmostEqual(times[0], 0.0)
        self.assertAlmostEqual(times[-1], 2.9)  # short clips: first to last frame
        bright = [np.asarray(img).mean() for _, img in frames]
        self.assertEqual(bright, sorted(bright))
        self.assertEqual(frames[0][1].mode, "RGB")

    def test_more_frames_asked_than_exist(self):
        frames, info = video.read_frames(clip(n=4), 16)
        self.assertEqual(len(frames), 4)

    def test_large_frames_downscaled(self):
        frames, info = video.read_frames(clip(n=3, size=(2560, 1440)), 2)
        self.assertEqual(max(frames[0][1].size), video.MAX_SIDE)
        self.assertEqual(info["width"], 2560)  # the info keeps the original size

    def test_not_a_video(self):
        for raw in (b"", b"hello", b"\x89PNG\r\n\x1a\n" + b"0" * 100):
            with self.assertRaises(ValueError):
                video.read_frames(raw, 4)

    def test_sniff(self):
        self.assertTrue(video.looks_like_video(clip(n=2)))
        self.assertTrue(video.looks_like_video(b"\x1a\x45\xdf\xa3" + b"0" * 20))  # WebM / MKV
        self.assertFalse(video.looks_like_video(b"RIFF\x00\x00\x00\x00WEBPVP8 "))  # a WebP image
        self.assertFalse(video.looks_like_video(b"\xff\xd8\xff\xe0"))


class TestSummary(unittest.TestCase):
    def test_combine_is_mean_logit(self):
        res = [{"prob_ai": 0.9, "generator_probs": {"real": 0.1, "flux": 0.9}},
               {"prob_ai": 0.1, "generator_probs": {"real": 0.9, "flux": 0.1}},
               {"error": "unreadable"}]
        p, gens = video.combine(res)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(gens["flux"], 0.5)
        p, _ = video.combine([{"prob_ai": 0.99, "generator_probs": {"real": 0.0}}] * 3)
        self.assertAlmostEqual(p, 0.99)

    def test_frame_reason(self):
        line = video.frame_reason([0.0, 1.0, 2.0], [0.02, 0.9, 0.03], ["Real", "AI-generated", "Real"])
        self.assertIn("1 of 3", line)
        self.assertIn("changes a lot", line)
        self.assertIn("at 1.0 s", line)
        self.assertIn("consistent", video.frame_reason([None] * 3, [0.1, 0.2, 0.15], ["Real"] * 3))

    def test_partly_ai_needs_more_than_one_frame(self):
        v = ["Real"] * 16
        self.assertEqual(video.partly_ai(list(range(16)), v), [])
        v[5] = "AI-generated"  # one frame alone is within the false-alarm rate
        self.assertEqual(video.partly_ai(list(range(16)), v), [])
        v[6] = "AI-generated"
        self.assertEqual(video.partly_ai(list(range(16)), v), [5, 6])
        v40 = ["Real"] * 40
        v40[1] = v40[2] = v40[3] = "AI-generated"  # 3 of 40 is under 10%
        self.assertEqual(video.partly_ai(list(range(40)), v40), [])


SIGNED_MP4 = bytes([0, 0, 0, 24]) + b"ftypmp42c2pa" + b"0" * 64


class TestInspectVideo(unittest.TestCase):
    def test_unsigned_video_has_no_evidence(self):
        md = provenance.inspect_video(clip(n=2))
        self.assertNotEqual(md.get("points_to"), "ai")
        self.assertIsNone((md.get("c2pa") or {}).get("verification"))

    def test_trusted_ai_declaration(self):
        fake = {"status": "trusted", "signer": "Example AI", "signed_by": None, "time": None, "claim_generator": "Example Video",
                "source_type": "trainedAlgorithmicMedia", "codes": []}
        with mock.patch.object(provenance, "verify_c2pa", return_value=fake):
            md = provenance.inspect_video(SIGNED_MP4)
        self.assertEqual((md.get("points_to"), md.get("strength")), ("ai", "verified"))
        fake["status"] = "tampered"  # copied or broken credentials: only a weak hint
        with mock.patch.object(provenance, "verify_c2pa", return_value=fake):
            md = provenance.inspect_video(SIGNED_MP4)
        self.assertEqual((md.get("points_to"), md.get("strength")), ("ai", "weak"))

    def test_never_raises(self):
        for raw in (b"", b"\x00" * 10, os.urandom(500)):
            self.assertIsInstance(provenance.inspect_video(raw), dict)


class TestEvaluate(unittest.TestCase):
    def test_folder_report(self):
        class Stub:  # stands in for the model: brighter clips score higher
            def __init__(self, ckpt, scan_default=None):
                pass

            def use_scan(self, scan):
                return False

            def predict_video(self, raw, n_frames=16, mode=None):
                frames, info = video.read_frames(raw, n_frames)
                p = float(np.mean([np.asarray(f).mean() for _, f in frames]) / 255)
                cut = {"cautious": 0.8, "balanced": 0.5, "sensitive": 0.3}[mode]
                v = "AI-generated" if p >= cut else "Real"
                return {"verdict": v, "prob_ai": p, "basis": "pixels", "video": info,
                        "frames": [{"verdict": v} for _ in frames]}

        with tempfile.TemporaryDirectory() as d:
            for label, group, level in (("ai", "gen", 200), ("real", "cam", 40)):
                os.makedirs(os.path.join(d, label, group))
                for i in range(2):
                    fd, tmp = tempfile.mkstemp(suffix=".mp4")
                    os.close(fd)
                    w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
                    for _ in range(6):
                        w.write(np.full((48, 64, 3), level + i, np.uint8))
                    w.release()
                    os.replace(tmp, os.path.join(d, label, group, f"c{i}.mp4"))
            with open(os.path.join(d, "ai", "gen", "broken.mp4"), "wb") as f:
                f.write(b"not a video")
            with mock.patch("src.predictor.Predictor", Stub):
                rows = video.evaluate(d, "x/best.pt", n_frames=4, out=os.path.join(d, "r.csv"))
            self.assertEqual(len(rows), 5)
            self.assertEqual(sum("error" in r for r in rows), 1)
            ok = [r for r in rows if "prob_ai" in r]
            self.assertTrue(all(r["verdict_balanced"] == ("AI-generated" if r["label"] == "ai" else "Real") for r in ok))
            self.assertTrue(os.path.exists(os.path.join(d, "r.csv")))


if __name__ == "__main__":
    unittest.main()
