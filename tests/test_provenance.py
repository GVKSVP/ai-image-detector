import io
import json
import os
import random
import statistics
import struct
import time
import unittest
import zlib

from PIL import Image, PngImagePlugin

from src.provenance import fuse, inspect

A1111 = ("a cat\nNegative prompt: x\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 512x512, "
         "Model: juggernautXL_v9")
XMP_AI = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description '
          b'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" xmp:CreatorTool="Midjourney" '
          b'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/'
          b'trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>')


def png(extra=None, text=None):
    b = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    for k, v in (text or {}).items():
        info.add_text(k, v)
    Image.new("RGB", (8, 8), "red").save(b, "PNG", pnginfo=info)
    d = b.getvalue()
    if extra:  # insert a chunk before IEND
        t, p = extra
        d = d[:-12] + struct.pack(">I", len(p)) + t + p + struct.pack(">I", zlib.crc32(t + p)) + d[-12:]
    return d


def jpg(exif=None, app=None):
    b = io.BytesIO()
    Image.new("RGB", (8, 8)).save(b, "JPEG", exif=exif or b"")
    d = b.getvalue()
    return d[:2] + app + d[2:] if app else d


def seg(marker, payload):
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def cbor_text(s):
    s = s.encode()
    return bytes([0x60 + len(s)]) + s


def c2pa_blob(generator, source_type):
    t = cbor_text
    return (b"\x00\x00\x00\x30jumb\x00\x00\x00\x28jumdc2pa" + t("claim_generator_info") + t("name") + t(generator)
            + t("digitalSourceType") + t("http://cv.iptc.org/newscodes/digitalsourcetype/" + source_type))


def user_comment_jpeg(text):
    im = Image.new("RGB", (8, 8))
    e = im.getexif()
    e.get_ifd(0x8769)[0x9286] = b"ASCII\x00\x00\x00" + text.encode()
    b = io.BytesIO()
    im.save(b, "JPEG", exif=e)
    return b.getvalue()


def canon_jpeg():
    e = Image.Exif()
    e[0x010F], e[0x0110], e[0x0131] = "Canon", "Canon EOS R5", "Firmware 1.0"
    ifd = e.get_ifd(0x8769)
    ifd[0x829A], ifd[0x8827], ifd[0x829D] = 0.004, 200, 2.8
    b = io.BytesIO()
    Image.new("RGB", (8, 8)).save(b, "JPEG", exif=e)
    return b.getvalue()


class TestInspect(unittest.TestCase):
    def test_a1111_png_chunk(self):
        r = inspect(png(text={"parameters": A1111}))
        self.assertEqual(r["points_to"], "ai")
        self.assertEqual(r["strength"], "strong")
        self.assertEqual(r["generator_hint"], "stable_diffusion")

    def test_a1111_in_jpeg_exif(self):
        r = inspect(user_comment_jpeg(A1111))
        self.assertEqual(r["points_to"], "ai")
        self.assertTrue(r["has_exif"])

    def test_comfyui_flux(self):
        wf = json.dumps({"3": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors"}}})
        r = inspect(png(text={"prompt": wf, "workflow": "{}"}))
        self.assertEqual(r["generator_hint"], "flux")
        self.assertEqual(r["points_to"], "ai")

    def test_xmp_digital_source_type(self):
        r = inspect(jpg(app=seg(0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + XMP_AI)))
        self.assertEqual(r["strength"], "strong")
        self.assertEqual(r["generator_hint"], "midjourney")
        self.assertEqual(r["source_type"], "trainedAlgorithmicMedia")

    def test_xmp_digital_capture_is_not_ai(self):
        xmp = XMP_AI.replace(b"trainedAlgorithmicMedia", b"digitalCapture").replace(b"Midjourney", b"Adobe Photoshop")
        r = inspect(png(extra=(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp)))
        self.assertIsNone(r["points_to"])
        self.assertEqual(r["source_type"], "digitalCapture")

    def test_c2pa_png_declares_ai(self):
        r = inspect(png(extra=(b"caBX", c2pa_blob("ChatGPT", "trainedAlgorithmicMedia"))))
        self.assertTrue(r["c2pa"]["present"])
        self.assertEqual(r["c2pa"]["claim_generator"], "ChatGPT")
        self.assertTrue(r["c2pa"]["declares_ai"])
        self.assertEqual(r["generator_hint"], "openai")
        self.assertFalse(r["c2pa"]["verified"])  # not a real signed manifest, so never verified

    def test_c2pa_jpeg_app11(self):
        blob = c2pa_blob("ChatGPT", "trainedAlgorithmicMedia")
        r = inspect(jpg(app=seg(0xEB, b"JP\x00\x01\x00\x00\x00\x01" + blob)))
        self.assertTrue(r["c2pa_marker"])
        self.assertEqual(r["generator_hint"], "openai")

    def test_c2pa_camera_capture_is_not_ai(self):
        r = inspect(png(extra=(b"caBX", c2pa_blob("Leica M11", "digitalCapture"))))
        self.assertIs(r["c2pa"]["declares_ai"], False)
        self.assertIsNone(r["points_to"])

    def test_camera_exif_is_weak_real(self):
        r = inspect(canon_jpeg())
        self.assertEqual(r["camera"], "Canon EOS R5")
        self.assertEqual(r["points_to"], "real")
        self.assertEqual(r["strength"], "weak")

    def test_bad_input_never_raises(self):
        good = png(text={"parameters": A1111})
        g2 = jpg(app=seg(0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + XMP_AI))
        cases = [b"", os.urandom(500), good[:40], good[:70], g2[:30], g2[:200],
                 b"RIFF\x10\x00\x00\x00WEBPEXIF\xff\xff\xff\xff", b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"]
        for d in cases:
            self.assertIsInstance(inspect(d), dict)
        rng = random.Random(1)
        for _ in range(100):
            d = bytearray(rng.choice([good, g2]))
            for _ in range(5):
                d[rng.randrange(len(d))] = rng.randrange(256)
            self.assertIsInstance(inspect(bytes(d)), dict)

    def test_speed(self):
        raw = png(text={"parameters": A1111})
        times = []
        for _ in range(40):
            t = time.perf_counter()
            inspect(raw)
            times.append(time.perf_counter() - t)
        self.assertLess(statistics.median(times), 0.005)


class TestFuse(unittest.TestCase):
    GP = {"real": 0.2, "openai": 0.5, "flux": 0.3}

    def test_strong_declaration_overrides_real_pixels(self):
        f = fuse(0.1, self.GP, inspect(png(text={"parameters": A1111})))
        self.assertEqual(f["verdict"], "AI-generated")
        self.assertEqual(f["likely_generator"], "stable_diffusion")
        self.assertEqual(f["basis"], "metadata+pixels")
        self.assertGreaterEqual(f["prob_ai_final"], 0.99)

    def test_camera_exif_never_changes_verdict(self):
        meta = inspect(canon_jpeg())
        f = fuse(0.1, self.GP, meta)
        self.assertEqual((f["verdict"], f["basis"]), ("Real", "pixels"))
        f = fuse(0.9, self.GP, meta)
        self.assertEqual(f["verdict"], "AI-generated")
        self.assertEqual(f["likely_generator"], "openai")

    def test_uncertain_is_kept(self):
        f = fuse(0.5, self.GP, inspect(b""), pixel_verdict="Uncertain")
        self.assertEqual(f["verdict"], "Uncertain")
        self.assertIsNone(f["likely_generator"])

    def test_unknown_pixel_generator_survives(self):
        f = fuse(0.9, self.GP, inspect(b""), pixel_verdict="AI-generated", pixel_generator="unknown")
        self.assertEqual(f["likely_generator"], "unknown")

    def test_verdict_from_threshold(self):
        self.assertEqual(fuse(0.4, self.GP, {})["verdict"], "Real")
        self.assertEqual(fuse(0.6, self.GP, None)["verdict"], "AI-generated")


def fake_verification(status, source_type, signer="Google LLC"):
    return lambda raw: {"status": status, "signer": signer, "signed_by": "Test signer", "time": None,
                        "claim_generator": "Test Generator", "source_type": source_type, "codes": [],
                        "trust_list": True}


class TestC2paVerification(unittest.TestCase):
    """How each verification outcome changes the evidence (the c2pa library itself is stubbed, so
    these run without it and without real signed files)."""

    def run_with(self, status, source_type, blob_source="trainedAlgorithmicMedia"):
        from unittest import mock
        with mock.patch("src.provenance.verify_c2pa", fake_verification(status, source_type)):
            return inspect(png(extra=(b"caBX", c2pa_blob("Test Generator", blob_source))))

    def test_trusted_ai_is_verified(self):
        r = self.run_with("trusted", "trainedAlgorithmicMedia")
        self.assertTrue(r["c2pa"]["verified"])
        self.assertEqual((r["points_to"], r["strength"]), ("ai", "verified"))
        f = fuse(0.1, TestFuse.GP, r, pixel_verdict="Real")
        self.assertEqual((f["verdict"], f["basis"]), ("AI-generated", "verified-c2pa+pixels"))
        self.assertGreaterEqual(f["prob_ai_final"], 0.999)
        self.assertTrue(any("verified" in x for x in f["reasons"]))

    def test_valid_but_untrusted_signer_stays_strong(self):
        r = self.run_with("valid", "trainedAlgorithmicMedia")
        self.assertFalse(r["c2pa"]["verified"])
        self.assertEqual((r["points_to"], r["strength"]), ("ai", "strong"))

    def test_tampered_ai_claim_is_only_a_hint(self):
        # credentials copied onto another image must not convict it
        r = self.run_with("tampered", None)
        self.assertEqual((r["points_to"], r["strength"]), ("ai", "weak"))
        f = fuse(0.1, TestFuse.GP, r, pixel_verdict="Real")
        self.assertEqual((f["verdict"], f["basis"]), ("Real", "pixels"))
        self.assertTrue(any("FAILED" in x for x in r["evidence"]))

    def test_library_reading_wins_over_the_text_scan(self):
        # the text scan sees "trainedAlgorithmicMedia" somewhere in the blob, but the verified active
        # manifest (and its history) says camera capture
        r = self.run_with("trusted", "digitalCapture")
        self.assertIs(r["c2pa"]["declares_ai"], False)
        self.assertEqual((r["points_to"], r["strength"]), ("real", "verified"))

    def test_verified_capture_settles_uncertain_but_never_overrules_ai_pixels(self):
        r = self.run_with("trusted", "digitalCapture", blob_source="digitalCapture")
        f = fuse(0.5, TestFuse.GP, r, pixel_verdict="Uncertain")
        self.assertEqual((f["verdict"], f["basis"]), ("Real", "verified-c2pa+pixels"))
        f = fuse(0.95, TestFuse.GP, r, pixel_verdict="AI-generated")
        self.assertEqual((f["verdict"], f["basis"]), ("AI-generated", "pixels"))
        self.assertTrue(any("photo of a screen" in x for x in f["reasons"]))

    def test_without_the_library(self):
        r = self.run_with("not_checked", None)
        self.assertEqual((r["points_to"], r["strength"]), ("ai", "strong"))  # the old, unverified behavior
        self.assertTrue(any("NOT verified" in x for x in r["evidence"]))

    def test_unreadable_manifest_never_raises(self):
        from src.provenance import verify_c2pa
        v = verify_c2pa(png(extra=(b"caBX", c2pa_blob("X", "trainedAlgorithmicMedia"))))
        self.assertIn(v["status"], ("unreadable", "not_checked"))


if __name__ == "__main__":
    unittest.main()
