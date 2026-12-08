import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.check_folder import label_of, report, share

MODES = ("cautious", "balanced", "sensitive")


def row(file, label, verdict, p):
    return {"file": file, "group": str(Path(file).parent), "label": label, "prob_ai": p, "generator": None,
            **{f"verdict_{m}": verdict for m in MODES}}


class TestLabels(unittest.TestCase):
    def test_folder_names(self):
        cases = {
            "real/phone/a.jpg": "real", "Real/a.jpg": "real", "real_whatsapp/a.jpg": "real",
            "ai/chatgpt/a.png": "ai", "AI/a.png": "ai", "fake/a.png": "ai", "generated/x/a.png": "ai",
            "midjourney/a.png": "ai", "openai/a.png": "ai", "flux/a.webp": "ai",
            "unsorted/a.jpg": None, "a.jpg": None, "realistic/a.jpg": None,
            "real/ai/a.jpg": "real",  # the first labeled folder counts
        }
        for path, want in cases.items():
            with self.subTest(path=path):
                self.assertEqual(label_of(Path(path)), want)

    def test_file_name_is_not_a_label(self):
        self.assertIsNone(label_of(Path("photos/real.jpg")))
        self.assertIsNone(label_of(Path("photos/ai.png")))


class TestReport(unittest.TestCase):
    def test_share(self):
        rows = [row("a/1.jpg", "real", "Real", .1), row("a/2.jpg", "real", "AI-generated", .9)]
        self.assertEqual(share(rows, "balanced", "AI-generated"), .5)
        self.assertEqual(share([], "balanced", "Real"), 0.0)

    def test_report_marks_mistakes_and_skips_uncertain(self):
        rows = [row("real/1.jpg", "real", "Real", .02), row("real/2.jpg", "real", "AI-generated", .95),
                row("ai/3.png", "ai", "AI-generated", .99), row("ai/4.png", "ai", "Uncertain", .5),
                row("other/5.png", None, "Real", .1), {"file": "real/bad.jpg", "group": "real", "label": "real", "error": "unreadable"}]
        buf = io.StringIO()
        with redirect_stdout(buf):
            report(rows, MODES)
        out = buf.getvalue()
        self.assertIn("real/2.jpg: real -> AI-generated (95%)", out)
        self.assertNotIn("ai/4.png: ai ->", out)  # Uncertain is not a mistake
        self.assertIn("AUC real vs AI", out)
        self.assertIn("1 file(s) could not be read", out)
        self.assertEqual(out.count("<- wrong"), 1)


if __name__ == "__main__":
    unittest.main()
