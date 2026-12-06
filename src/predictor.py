"""Inference, Grad-CAM, frequency spectrum, survival test and provenance, used by the API.

Speed:
- ONE model pass gives the verdict and the Grad-CAM. Autograd starts at the Grad-CAM layer (the last
  block's norm1), so the backward covers one block instead of all twelve, and no weight gradients are
  made (pytorch-grad-cam backprops the whole network and fills 344 MB of them).
- Work that doesn't need the model (metadata, spectrum, corrupted copies, image encoding) runs in a
  small thread pool while the model runs.
- Requests run one at a time on a long-lived inference thread (see _on_inference_thread).
"""
import base64
import contextlib
import functools
import io
import json
import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas  # noqa: F401  before torch: src.data needs pandas, which loads pyarrow. On Windows pyarrow
#                 takes ~50 s to import once torch is loaded, but 0.5 s before it (python -X importtime).
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

from src import provenance
from src.augment import TEST_CONDITIONS, jpeg_quality
from src.data import build_transforms, open_rgb
from src.model import load_detector

log = logging.getLogger(__name__)

# Survival test: the image is re-scored under these fixed corruptions from the robustness report, in the
# same batch as the clean image. webp_75 is left out: WebP encoding takes 50-200 ms per image on the CPU,
# 5-10x the other three together, and it would sit on the critical path before the model pass.
STABILITY_CONDITIONS = ("jpeg_50", "resize_0.5", "blur_1.0")
CONDITION_NAMES = {"jpeg_50": "JPEG 50", "resize_0.5": "resize ×0.5", "blur_1.0": "blur", "webp_75": "WebP 75"}
GENERATOR_NAMES = {"stable_diffusion": "Stable Diffusion", "midjourney": "Midjourney",
                   "openai": "OpenAI (DALL·E / GPT-Image)", "dalle": "DALL·E", "gan": "a GAN",
                   "other_diffusion": "another diffusion model", "google": "Google (Imagen / Gemini)",
                   "flux": "FLUX"}
# Encodings for the explanation images. PNG is the default so existing API clients keep working;
# JPEG q90 encodes ~20x faster and is 4-5x smaller (the 512x512 spectrum is noise-like, so PNG barely
# compresses it), and looks the same for these visualizations.
IMAGE_FORMATS = {"png": {"format": "PNG"}, "jpeg": {"format": "JPEG", "quality": 90}}


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def _timed(fn):
    t0 = time.perf_counter()
    return fn(), _ms(t0)


def _join(words):
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _shown_path(path) -> str:
    """Checkpoint path relative to the project, else only its file name (no local folders in responses)."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(path).name


def describe_error(e: Exception) -> str:
    if isinstance(e, UnidentifiedImageError):
        return "Not an image file this tool can read (use JPEG, PNG or WebP)"
    return f"Could not process image: {e}"


# ------------------------------------------------------------------ calibration and verdict
def load_calibration(ckpt_path, ck):
    """<checkpoint>.calib.json (temperatures, threshold, uncertain band), used only if it was fitted on
    this exact checkpoint: a file left from another epoch would move the threshold of a different model."""
    path = Path(ckpt_path).with_suffix(".calib.json")
    if not path.exists():
        return None
    try:
        c = json.loads(path.read_text())
        same = (c["checkpoint_epoch"] == ck.get("epoch")
                and math.isclose(c["checkpoint_val_auc"], ck["val"]["auc"], abs_tol=1e-6))
        band = c.get("uncertain_band")
        valid = (c["binary_temperature"] > 0 and c["generator_temperature"] > 0
                 and 0 < c.get("threshold", 0.5) < 1 and (band is None or band[0] <= band[1]))
    except Exception as e:  # unreadable JSON, missing keys, checkpoint without val metrics
        log.warning("ignoring %s: %r", path.name, e)
        return None
    if not same:
        log.warning("ignoring %s: made for epoch %s / val AUC %s, but the checkpoint is epoch %s / val AUC %s",
                    path.name, c["checkpoint_epoch"], c["checkpoint_val_auc"], ck.get("epoch"), ck["val"]["auc"])
        return None
    if not valid:
        log.warning("ignoring %s: invalid temperature, threshold or band", path.name)
        return None
    return c


def pixel_decision(p_ai: float, gens: dict, calib=None) -> dict:
    """Verdict and generator from the pixel model alone. Without calibration: threshold 0.5, and never
    "Uncertain" or "unknown" (the behavior before calibration existed)."""
    c = calib or {}
    band = c.get("uncertain_band")
    if band and band[0] <= p_ai <= band[1]:
        verdict = "Uncertain"
    else:
        verdict = "AI-generated" if p_ai >= c.get("threshold", 0.5) else "Real"
    ai = {k: v for k, v in gens.items() if k != "real"}
    closest = max(ai, key=ai.get)
    share = ai[closest] / (sum(ai.values()) or 1.0)  # renormalized over the AI families only
    likely = None
    if verdict == "AI-generated":
        below = c.get("unknown_generator_below")
        likely = "unknown" if below is not None and share < below else closest
    return {"verdict": verdict, "likely_generator": likely, "closest": closest, "share": share}


def pixel_reasons(p_ai: float, d: dict, calib, facts: dict) -> list:
    """Short plain-English lines on what the pixels say and how much to trust it."""
    thr = (calib or {}).get("threshold", 0.5)
    r = [f"Pixels: the model rates this image {p_ai:.0%} likely to be AI-generated"
         + (" (calibrated)." if calib else ".")]
    if d["verdict"] == "Uncertain":
        lo, hi = calib["uncertain_band"]
        r.append(f"That is inside the uncertain range ({lo:.0%} to {hi:.0%}), so the pixels alone don't decide it.")
    elif abs(p_ai - thr) < 0.15:
        r.append(f"That is close to the {thr:.0%} threshold, so it is a weak call.")
    elif p_ai >= 0.95 or p_ai <= 0.05:
        r.append("That is a clear call, far from the threshold.")
    if d["verdict"] == "AI-generated":
        name = GENERATOR_NAMES.get(d["closest"], d["closest"])
        if d["likely_generator"] == "unknown":
            r.append(f"No generator family it knows fits well (closest: {name}, {d['share']:.0%}); "
                     "it may come from a newer or unseen generator.")
        else:
            r.append(f"Its traces look most like {name} ({d['share']:.0%} among the AI families it knows).")
    w, h = facts.get("width"), facts.get("height")
    if w and h and min(w, h) < 224:
        r.append(f"The image is only {w}×{h} pixels, so there is little detail to judge.")
    q = facts.get("jpeg_quality")
    if q and q < 60:
        r.append(f"It is a strongly compressed JPEG (quality about {q}), which can hide generator traces.")
    return r


def stability_reason(verdict: str, cond_verdicts: dict) -> str:
    """One line: does the pixel verdict survive re-encoding?"""
    name = {c: CONDITION_NAMES.get(c, c) for c in cond_verdicts}
    changed = {c: v for c, v in cond_verdicts.items() if v != verdict}
    if not changed:
        return f"Survival test: the verdict stays {verdict} after {_join(name.values())}."
    parts = [f"{v} after {_join(name[c] for c in changed if changed[c] == v)}" for v in dict.fromkeys(changed.values())]
    held = [name[c] for c in cond_verdicts if c not in changed]
    return f"Survival test: the verdict changes to {_join(parts)}" + (f"; it holds after {_join(held)}." if held else ".")


def image_facts(raw: bytes) -> dict:
    """Format, size and JPEG quality, from the file header only (no pixel decode)."""
    try:
        with Image.open(io.BytesIO(raw)) as im:
            facts = {"format": im.format, "width": im.width, "height": im.height}
    except Exception:
        return {}
    facts["jpeg_quality"] = jpeg_quality(io.BytesIO(raw)) if facts["format"] == "JPEG" else None
    return facts


# ------------------------------------------------------------------ images
def encode_image(img: Image.Image, fmt: str = "png") -> str:
    buf = io.BytesIO()
    img.save(buf, **IMAGE_FORMATS[fmt])
    return base64.b64encode(buf.getvalue()).decode()


def overlay(view: Image.Image, cam: np.ndarray) -> Image.Image:
    """Grad-CAM heatmap (jet colors, 50/50 blend) over the 224 crop the model looked at. Same math as
    pytorch-grad-cam's show_cam_on_image, without importing that package: it pulls in scipy and
    matplotlib, about 800 MB more committed memory per process on a many-core machine."""
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    out = 0.5 * np.float32(heat) / 255 + 0.5 * np.asarray(view, dtype=np.float32) / 255
    return Image.fromarray(np.uint8(255 * out / np.max(out)))


def _minmax(m):  # the scaling step of pytorch-grad-cam's scale_cam_image
    m = m - np.min(m)
    return m / (1e-7 + np.max(m))


def spectrum(img: Image.Image, size: int = 512) -> Image.Image:
    """Log-magnitude FFT of the high-passed center crop (size x size) at the image's own resolution.
    Resizing the whole image first would blur away or alias the fine periodic traces that the
    upsampling layers of generators leave: AI images often show grid / star patterns here."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    if min(g.shape) < size:  # small image: scale it up so the crop fits
        s = size / min(g.shape)
        g = cv2.resize(g, (max(size, round(g.shape[1] * s)), max(size, round(g.shape[0] * s))),
                       interpolation=cv2.INTER_CUBIC)
    y, x = (g.shape[0] - size) // 2, (g.shape[1] - size) // 2
    g = g[y:y + size, x:x + size]
    g = g - cv2.GaussianBlur(g, (0, 0), 3)  # high-pass to expose artifacts
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return Image.fromarray(cv2.applyColorMap(mag, cv2.COLORMAP_INFERNO)[:, :, ::-1])


# ------------------------------------------------------------------ predictor
def _on_inference_thread(method):
    """Run a Predictor method on its one long-lived inference thread, whichever thread calls it.
    Why: every NEW thread that runs torch ops keeps ~9 MB of native per-thread state after it ends
    (measured on Windows: +9.3 MB per call when each call came from a fresh thread, +0 from the same
    thread), and web servers run requests on short-lived worker threads."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        if threading.current_thread().name.startswith("inference"):
            return method(self, *args, **kwargs)
        return self.runner.submit(method, self, *args, **kwargs).result()
    return run


class Predictor:
    def __init__(self, ckpt_path="checkpoints/best.pt", device=None, workers=6):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = torch.device(self.device).type == "cuda"  # fp16 on GPU
        self.model, ck = load_detector(ckpt_path, self.device)
        self.model.requires_grad_(False)  # Grad-CAM needs the gradient of one activation, not of the weights
        self.generators = ck["generators"]  # class names this checkpoint was trained with
        self.size = ck["image_size"]
        self.tf = build_transforms(self.size, ck["mean"], ck["std"], train=False)  # exactly as in evaluation
        # its first two steps: the pixels the model sees (short side resized, center crop), for the overlay.
        # tf(view(img)) == tf(img), because Resize and CenterCrop leave a 224x224 image unchanged.
        self.view = T.Compose([T.Resize(self.size), T.CenterCrop(self.size)])
        bb = self.model.backbone
        self.is_vit = hasattr(bb, "blocks")
        self.target = bb.blocks[-1].norm1 if self.is_vit else list(bb.children())[-3]
        self.prefix = getattr(bb, "num_prefix_tokens", 1)
        self.calib = load_calibration(ckpt_path, ck)
        self.info = {"checkpoint": _shown_path(ckpt_path), "epoch": ck.get("epoch"),
                     "calibrated": self.calib is not None}
        self.lock = threading.Lock()  # one model call at a time: the Grad-CAM hook sits on the shared model
        self.runner = ThreadPoolExecutor(1, thread_name_prefix="inference")  # see _on_inference_thread
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="predictor")  # long-lived helper threads

    def warmup(self):
        """Run every step once (kernels, thread pool, codecs), so the first real request is fast."""
        buf = io.BytesIO()
        Image.effect_noise((2 * self.size, 2 * self.size), 40).convert("RGB").save(buf, format="PNG")
        self.predict(buf.getvalue())
        self.predict(buf.getvalue(), explain=True, image_format="jpeg")

    def _reshape(self, t):  # ViT tokens -> (B, C, h, w), the same reshape as used with pytorch-grad-cam
        t = t[:, self.prefix:, :]
        s = int(t.shape[1] ** 0.5)
        return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)

    def _prep(self, img):
        """The crop the model sees (also the Grad-CAM background) and its normalized input tensor."""
        v = self.view(img)
        return v, self.tf(v)

    def _forward(self, x, cam=False):
        """Binary and generator logits for a batch. With cam=True also the Grad-CAM map of image 0's AI
        logit, from the same pass, with the same math as pytorch-grad-cam's GradCAM on the same layer."""
        x = x.to(self.device)
        amp = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with self.lock:
            if not cam:
                with torch.inference_mode(), amp:
                    lb, lg = self.model(x)
                return lb.float(), lg.float(), None
            acts = []

            def start_graph(module, inputs, out):
                # autograd starts here: the layers before ran without it (no weight requires a gradient)
                out = out.detach().requires_grad_()
                acts.append(out)
                return out

            handle = self.target.register_forward_hook(start_graph)
            try:
                with torch.enable_grad(), amp:
                    lb, lg = self.model(x)
            finally:
                handle.remove()  # nothing stays attached, so nothing is kept between calls
            grad, = torch.autograd.grad(lb[0], acts[0])
        a, g = acts[0][:1].detach().float(), grad[:1].float()
        if self.is_vit:
            a, g = self._reshape(a), self._reshape(g)
        w = g.mean(dim=(2, 3), keepdim=True)  # channel weights: the average gradient
        m = torch.relu((w * a).sum(1))[0].cpu().numpy()
        # scale_cam_image per layer (min-max, resize to the input), then again after the layer average
        m = _minmax(np.maximum(cv2.resize(np.float32(_minmax(m)), (x.shape[-1], x.shape[-2])), 0))
        return lb.detach().float(), lg.detach().float(), m

    def _scores(self, lb, lg):
        """Raw and calibrated P(AI), and calibrated generator probabilities, per image."""
        c = self.calib or {}
        p_raw = torch.sigmoid(lb).tolist()
        p = torch.sigmoid(lb / c.get("binary_temperature", 1.0)).tolist()
        g = torch.softmax(lg / c.get("generator_temperature", 1.0), 1).tolist()
        return p_raw, p, [dict(zip(self.generators, row)) for row in g]

    @_on_inference_thread
    def classify(self, img: Image.Image):
        """P(AI) and generator probabilities for one decoded image (calibrated when a calibration is used)."""
        _, x = self._prep(img)
        _, p, g = self._scores(*self._forward(x[None])[:2])
        return p[0], g[0]

    @_on_inference_thread
    def heatmap(self, img: Image.Image) -> Image.Image:
        """Grad-CAM of the "AI" logit, drawn over the same center crop the model looked at."""
        v, x = self._prep(img)
        return overlay(v, self._forward(x[None], cam=True)[2])

    def _verdict(self, p_raw, p, gens, meta, facts):
        """Pixel verdict (calibrated), then fused with the file's own provenance metadata."""
        d = pixel_decision(p, gens, self.calib)
        fused = provenance.fuse(p, gens, meta, (self.calib or {}).get("threshold", 0.5),
                                pixel_verdict=d["verdict"], pixel_generator=d["likely_generator"])
        pixel = pixel_reasons(p, d, self.calib, facts)
        reasons = pixel + fused["reasons"] if fused["basis"] == "pixels" else fused["reasons"] + pixel
        return {
            "verdict": fused["verdict"],
            "prob_ai": p,  # pixel model, calibrated when a calibration file is used
            "prob_ai_raw": p_raw,  # pixel model, uncalibrated
            "prob_ai_final": fused["prob_ai_final"],  # after the metadata
            "pixel_verdict": d["verdict"],
            "likely_generator": fused["likely_generator"],
            "generator_probs": gens,
            "basis": fused["basis"],
            "reasons": reasons,
            "metadata": meta,
            "image": facts,
            "model": dict(self.info),
        }

    @_on_inference_thread
    def predict(self, raw: bytes, img: Image.Image = None, explain=False, image_format="png"):
        """Everything the API returns for one file. explain=True adds the Grad-CAM and spectrum images
        (base64, keys gradcam_<format> / spectrum_<format>) and the survival test, in the same model pass.
        raw: the file bytes. img: the decoded image, if the caller has it."""
        t0 = time.perf_counter()
        times = {}
        meta_job = self.pool.submit(_timed, lambda: (provenance.inspect(raw), image_facts(raw)))
        if img is None:
            img = open_rgb(io.BytesIO(raw))  # same decoding as training (fast path for huge JPEGs)
        times["decode"] = _ms(t0)
        t = time.perf_counter()
        if explain:  # the corrupted copies first: the model pass waits for them, the spectrum can finish later
            variant_jobs = [self.pool.submit(lambda c=c: self._prep(TEST_CONDITIONS[c](img))[1])
                            for c in STABILITY_CONDITIONS]
            spec_job = self.pool.submit(_timed, lambda: encode_image(spectrum(img), image_format))
        view, x = self._prep(img)
        x = torch.stack([x] + ([j.result() for j in variant_jobs] if explain else []))
        times["prepare"] = _ms(t)
        t = time.perf_counter()
        lb, lg, cam = self._forward(x, cam=explain)
        p_raw, p, gens = self._scores(lb, lg)
        times["model"] = _ms(t)
        (meta, facts), times["metadata"] = meta_job.result()
        out = self._verdict(p_raw[0], p[0], gens[0], meta, facts)
        if explain:
            t = time.perf_counter()
            out[f"gradcam_{image_format}"] = encode_image(overlay(view, cam), image_format)
            times["heatmap"] = _ms(t)
            out[f"spectrum_{image_format}"], times["spectrum"] = spec_job.result()
            out["stability"] = dict(zip(STABILITY_CONDITIONS, p[1:]))
            cond_verdicts = {c: pixel_decision(pc, gc, self.calib)["verdict"]
                             for c, pc, gc in zip(STABILITY_CONDITIONS, p[1:], gens[1:])}
            out["reasons"].append(stability_reason(out["pixel_verdict"], cond_verdicts))
        out["timings_ms"] = {**times, "total": _ms(t0)}
        return out

    @_on_inference_thread
    def predict_batch(self, raws: list) -> list:
        """Verdicts for several files with ONE batched model pass (no explanation images). A file that
        can't be read gets {"error": message} in its place."""
        metas = [self.pool.submit(lambda r=r: (provenance.inspect(r), image_facts(r))) for r in raws]

        def prep(raw):
            try:
                return self._prep(open_rgb(io.BytesIO(raw)))[1]
            except Exception as e:
                return e

        xs = list(self.pool.map(prep, raws))  # decode + crop in parallel
        ok = [i for i, x in enumerate(xs) if isinstance(x, torch.Tensor)]
        out = [{"error": describe_error(x)} if isinstance(x, Exception) else None for x in xs]
        if ok:
            p_raw, p, gens = self._scores(*self._forward(torch.stack([xs[i] for i in ok]))[:2])
            for k, i in enumerate(ok):
                out[i] = self._verdict(p_raw[k], p[k], gens[k], *metas[i].result())
        return out
