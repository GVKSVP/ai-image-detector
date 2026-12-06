"""Per-stage latency of the detector, in ms.

    python -m src.benchmark [checkpoint] [--device cpu|cuda] [--runs N] [--threads T] [--images FILE ...]

Without --images it picks 4 kinds of files from data/manifest.csv: a 32x32 CIFAKE JPEG, a ~768x512 Kaggle
JPEG, a ~1024 px OpenFake PNG and a >20 MP Pexels JPEG. Each stage runs once as warm-up, then N times;
the table shows the median. Stages inside predict() overlap in a thread pool, so they don't add up to
its total. The /analyze rows go through FastAPI's TestClient (multipart upload + JSON), with the result
cache cleared before each run, except the "repeat upload" row, which measures a cache hit.
"""
import argparse
import csv
import io
import os
import statistics
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # as in api/main.py; torch imports numpy before the API does

KINDS = [  # label, path test, size test (w, h)
    ("cifake 32px", lambda p: "/cifake/" in p, lambda w, h: max(w, h) <= 64),
    ("kaggle 768px", lambda p: "/kaggle/" in p, lambda w, h: 600 <= max(w, h) <= 1000),
    ("openfake png 1024", lambda p: "/openfake/" in p and p.endswith(".png"), lambda w, h: 900 <= max(w, h) <= 1200),
    ("pexels >20MP", lambda p: "/real_pexels/" in p, lambda w, h: w * h > 20e6),
]


def pick_images(manifest="data/manifest.csv") -> dict:
    """First file of each kind in manifest order (deterministic)."""
    from PIL import Image
    found = {}
    with open(manifest, newline="") as f:
        for row in csv.DictReader(f):
            for label, is_kind, size_ok in KINDS:
                if label in found or not is_kind(row["path"]):
                    continue
                try:
                    with Image.open(row["path"]) as im:
                        if size_ok(*im.size):
                            found[label] = row["path"]
                except OSError:
                    pass
            if len(found) == len(KINDS):
                break
    return {label: found[label] for label, *_ in KINDS if label in found}


def median_ms(fn, runs, before=None):
    """Median wall time of fn() over `runs` runs after one warm-up run. before(): untimed setup."""
    times = []
    for i in range(runs + 1):
        if before:
            before()
        t = time.perf_counter()
        fn()
        if i:
            times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="model file (default: as the API picks it)")
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--images", nargs="+", help="image files to use instead of the manifest picks")
    args = ap.parse_args()
    if args.checkpoint:
        os.environ["CHECKPOINT"] = args.checkpoint
    if args.device:
        os.environ["DEVICE"] = args.device

    import pandas  # noqa: F401  before torch (see src/predictor.py: pyarrow imports slowly after torch)
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from fastapi.testclient import TestClient

    t = time.perf_counter()
    import api.main as api  # loads the model and warms it up; every stage below uses this same predictor
    from src import provenance
    from src.augment import TEST_CONDITIONS
    from src.data import open_rgb
    from src.predictor import STABILITY_CONDITIONS, ai_map, encode_image, image_facts, overlay, spectrum
    P = api.predictor
    sync = torch.cuda.synchronize if P.amp else (lambda: None)  # CUDA runs async: wait before stopping the clock
    gpu = f" ({torch.cuda.get_device_name()})" if P.amp else f", {torch.get_num_threads()} threads"
    print(f"model {P.info} on {P.device}{gpu}; load + warm-up {time.perf_counter() - t:.1f} s", flush=True)

    images = {os.path.basename(p): p for p in args.images} if args.images else pick_images()
    client = TestClient(api.app)
    rows = {}
    for label, path in images.items():
        raw = open(path, "rb").read()
        img = open_rgb(io.BytesIO(raw))
        view, x = P._prep(img)
        x1 = x[None]
        x4 = torch.stack([x] + [P._prep(TEST_CONDITIONS[c](img))[1] for c in STABILITY_CONDITIONS])
        cam = P._forward(x1, cam=True)[2]
        x11 = torch.stack(P._inputs(img, True))  # whole-image scan: 11 views
        hm, sp = overlay(view, cam), spectrum(img)
        last = {}  # the last response per request kind, for the size rows

        def post(kind="", **params):
            resp = client.post("/analyze", params=params, files={"file": (os.path.basename(path), raw)})
            assert resp.status_code == 200, resp.text
            last[kind] = resp

        n = args.runs
        r = {
            "decode": median_ms(lambda: open_rgb(io.BytesIO(raw)), n),
            "resize + crop + normalize": median_ms(lambda: P._prep(img), n),
            "3 survival copies (parallel)": median_ms(
                lambda: list(P.pool.map(lambda c: P._prep(TEST_CONDITIONS[c](img))[1], STABILITY_CONDITIONS)), n),
            "model, verdict only": median_ms(lambda: (P._forward(x1), sync()), n),
            "model + Grad-CAM": median_ms(lambda: (P._forward(x1, cam=True), sync()), n),
            "model + Grad-CAM, batch 4": median_ms(lambda: (P._forward(x4, cam=True), sync()), n),
            "heatmap overlay": median_ms(lambda: overlay(view, cam), n),
            "spectrum": median_ms(lambda: spectrum(img), n),
            "metadata (provenance)": median_ms(lambda: (provenance.inspect(raw), image_facts(raw)), n),
            "encode 2 images, png": median_ms(lambda: (encode_image(hm, "png"), encode_image(sp, "png")), n),
            "encode 2 images, jpeg": median_ms(lambda: (encode_image(hm, "jpeg"), encode_image(sp, "jpeg")), n),
            "predict(), verdict only": median_ms(lambda: P.predict(raw, scan=False), n),
            "predict(), explain": median_ms(lambda: P.predict(raw, explain=True, image_format="jpeg", scan=False), n),
            "/analyze?explain=false": median_ms(lambda: post("fast", explain="false", scan="false"), n, api.cache.clear),
            "/analyze (explain, png)": median_ms(lambda: post("png", scan="false"), n, api.cache.clear),
            "/analyze (explain, jpeg)": median_ms(lambda: post("jpeg", image_format="jpeg", scan="false"), n, api.cache.clear),
            "/analyze repeat upload": median_ms(lambda: post("png", scan="false"), n),  # cache hit
        }
        if P.scan_calib is not None:  # whole-image scan (11 views) and the AI map
            r.update({
                "scan: 11 views prepared": median_ms(lambda: P._inputs(img, True), n),
                "scan: model, 11 views": median_ms(lambda: (P._forward(x11), sync()), n),
                "scan: AI map": median_ms(lambda: ai_map(img, [0.5] * 9), n),
                "scan: predict(), verdict": median_ms(lambda: P.predict(raw, scan=True), n),
                "scan: predict(), explain": median_ms(lambda: P.predict(raw, explain=True, image_format="jpeg", scan=True), n),
            })
        for kind in ("fast", "png", "jpeg"):
            r[f"response KB ({kind})"] = len(last[kind].content) / 1024
        rows[label] = r
        print(f"{label}: {path} ({len(raw) / 1e6:.2f} MB, {img.width}x{img.height} decoded)\n  "
              + ", ".join(f"{k} {v:.1f}" for k, v in r.items()), flush=True)  # in case a later image fails

    labels = list(rows)
    print(f"\nmedian ms of {args.runs} runs after a warm-up run, device {P.device}{gpu}")
    print(f"{'stage':30s}" + "".join(f"{s[:18]:>19s}" for s in labels))
    for stage in rows[labels[0]]:
        print(f"{stage:30s}" + "".join(f"{rows[s][stage]:19.1f}" for s in labels))


if __name__ == "__main__":
    main()
