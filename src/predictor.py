"""Inference, Grad-CAM, frequency spectrum, survival test and provenance, used by the API.

Speed:
- ONE model pass gives the verdict and the Grad-CAM. Autograd starts at the Grad-CAM layer (the last
  block's norm1), so the backward covers one block instead of all twelve, and no weight gradients are
  made (pytorch-grad-cam backprops the whole network and fills 344 MB of them).
- Work that doesn't need the model (metadata, spectrum, corrupted copies, image encoding) runs in a
  small thread pool while the model runs.
- Requests run one at a time on a long-lived inference thread (see _on_inference_thread).

Whole-image scan (scan=True, the default when the calibration file has a "scan" section): the model
also looks at the mirror image and a 3x3 grid of tiles (src.data.scan_views), all in the same batch; the
verdict is the mean logit of the 11 views, calibrated separately. On the stage-2 test sets it catches
more AI images at the same false-alarm rate than the center crop alone (PROJECT_LOG, 2026-12-06).
The tiles' own scores make the "AI map".

Second expert (src.expert): if the calibration file has an "expert" section with "use": true (it beat the
scan alone on val) and its checkpoint exists, a native-resolution noise model scores 5 crops and a fitted
logistic regression combines it with the scan's mean logit. Only with the scan, which it was fitted on.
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
from src.fingerprints import FingerprintBank
from src.augment import TEST_CONDITIONS, jpeg_quality
from src.data import build_transforms, open_rgb, scan_boxes, scan_tile, scan_views, scan_views_center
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
TILE_NAMES = ("top-left", "top", "top-right", "left", "center", "right", "bottom-left", "bottom", "bottom-right")
SCAN_VIEWS = 11  # center, mirror, 9 tiles
MODES = ("cautious", "balanced", "sensitive")  # alert levels, fitted by src.calibrate (see fit_modes there)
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
    for sec in (c, c.get("scan") or {}, c.get("expert") or {}):
        if sec.get("modes") is not None and not _valid_modes(sec["modes"]):
            log.warning("ignoring the alert levels in %s: invalid", path.name)
            sec.pop("modes")
    sc = c.get("scan")
    if sc is not None and not (sc.get("binary_temperature", 0) > 0 and sc.get("generator_temperature", 0) > 0
                               and sc.get("views") == SCAN_VIEWS):
        log.warning("ignoring the scan section of %s: invalid", path.name)
        c.pop("scan")
    return c


def _valid_modes(modes) -> bool:
    try:
        return all(0 < m["threshold"] < 1 and m["uncertain_band"][0] <= m["uncertain_band"][1]
                   for m in modes.values())
    except (TypeError, KeyError, IndexError, AttributeError):
        return False


def with_mode(calib, mode=None):
    """(calibration with the alert level's cut-offs, the level used). A level the calibration doesn't
    have (no calibration, or one fitted before alert levels existed) falls back to balanced."""
    m = ((calib or {}).get("modes") or {}).get(mode) if mode not in (None, "balanced") else None
    if m is None:
        return calib, "balanced"
    return {**calib, "threshold": m["threshold"], "uncertain_band": m["uncertain_band"], "mode_fit": m}, mode


def mode_reason(mode, calib):
    m = (calib or {}).get("mode_fit")
    if mode == "balanced" or not m:
        return None
    v = m.get("val", {})
    what = "few false alarms" if mode == "cautious" else "catching more AI images"
    line = (f"Alert level '{mode}' ({what}): AI-generated from {m['threshold']:.0%}, "
            f"Uncertain from {m['uncertain_band'][0]:.0%}.")
    if "real_flagged_ai" in v:
        line += (f" In validation it flagged {v['real_flagged_ai']:.1%} of real photos "
                 f"and caught {v['ai_caught']:.0%} of AI images.")
    return line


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


def scan_reason(tiles: list, verdict: str) -> str:
    """One line on the 3x3 tiles: does the whole image agree, or does one part stand out?"""
    hi, lo = max(range(9), key=tiles.__getitem__), min(range(9), key=tiles.__getitem__)
    line = f"Whole-image scan (center, mirror and 9 tiles): the tiles score {tiles[lo]:.0%} to {tiles[hi]:.0%} AI"
    if tiles[hi] - tiles[lo] < 0.5:
        return line + ", so the image looks the same throughout."
    part = TILE_NAMES[hi] if verdict != "Real" else TILE_NAMES[lo]
    return line + (f"; the {TILE_NAMES[hi]} part looks most AI-like (see the AI map): it may be edited or composited."
                   if verdict != "AI-generated" else f"; the {part} part looks most AI-like.")


def ai_map(img: Image.Image, tiles: list, max_side: int = 768) -> Image.Image:
    """The image tinted green (real) to red (AI) by the tiles that cover each pixel (overlaps averaged)."""
    k = min(1.0, max_side / max(img.size))
    w, h = max(1, round(img.width * k)), max(1, round(img.height * k))
    # display only: a cheap resize (thumbnail's Lanczos took ~30 ms on a 1024 px image)
    small = img.resize((w, h), Image.BILINEAR, reducing_gap=2.0)
    # the tile average on a coarse grid (1/8 of the display size), then scaled up: the per-pixel math at
    # full display size was most of the map's time
    gw, gh = max(1, w // 8), max(1, h // 8)
    sx, sy = gw / img.width, gh / img.height
    acc, cnt = np.zeros((gh, gw), np.float32), np.zeros((gh, gw), np.float32)
    for (l, t, r, b), p in zip(scan_boxes(*img.size), tiles):
        acc[round(t * sy):round(b * sy), round(l * sx):round(r * sx)] += p
        cnt[round(t * sy):round(b * sy), round(l * sx):round(r * sx)] += 1
    p = acc / np.maximum(cnt, 1)
    tint = np.stack([np.clip(2 * p, 0, 1), np.clip(2 * (1 - p), 0, 1), np.zeros_like(p)], -1) * 255
    alpha = 0.45 * (cnt > 0).astype(np.float32)  # pixels no tile covers (very wide panoramas) stay untinted
    tint = cv2.resize(tint, (w, h), interpolation=cv2.INTER_NEAREST)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_NEAREST)[..., None]
    out = (1 - alpha) * np.asarray(small, np.float32) + alpha * tint
    return Image.fromarray(np.uint8(out))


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
    def __init__(self, ckpt_path="checkpoints/best.pt", device=None, workers=6, scan_default=None):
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
        self.scan_calib = (self.calib or {}).get("scan")  # the whole-image scan needs its own calibration
        # scan when the request doesn't say: None = only on a GPU (on a CPU 11 views take ~1 s instead of ~0.15 s)
        self.scan_default = self.amp if scan_default is None else bool(scan_default)
        self.info = {"checkpoint": _shown_path(ckpt_path), "epoch": ck.get("epoch"),
                     "calibrated": self.calib is not None, "scan_available": self.scan_calib is not None,
                     "scan_default": self.scan_calib is not None and self.scan_default,
                     "modes_available": bool((self.calib or {}).get("modes"))}
        self.lock = threading.Lock()  # one model call at a time: the Grad-CAM hook sits on the shared model
        self.runner = ThreadPoolExecutor(1, thread_name_prefix="inference")  # see _on_inference_thread
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="predictor")  # long-lived helper threads
        self.expert, self.expert_fit = None, None
        ex = (self.calib or {}).get("expert") or {}
        if ex.get("use") and not Path(ex.get("checkpoint", "")).exists():
            log.warning("the calibration turns the second expert on, but %s is missing: running without it",
                        ex.get("checkpoint"))
        elif self.scan_calib is not None and ex.get("use"):
            from src.expert import load_expert
            self.expert, eck = load_expert(ex["checkpoint"], self.device)
            self.expert_fit = {**ex, "crop": eck["crop"]}
        self.info["expert"] = self.expert is not None
        self.bank = FingerprintBank(self.embed, ckpt_path)  # custom generators learned from examples
        self.bank.reload()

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

    def _inputs(self, img, scan, parallel=False):
        """Input tensors for one image: the center crop, or with scan all 11 views (center crop first).
        parallel: crop and resize the 11 views in the thread pool (same pixels; never from inside a pool job)."""
        if not scan:
            return [self._prep(img)[1]]
        if not parallel:
            return [self.tf(v) for v in scan_views(img, self.size)]
        center = self.pool.submit(lambda: [self.tf(v) for v in scan_views_center(img, self.size)])
        tiles = list(self.pool.map(lambda b: self.tf(scan_tile(img, b, self.size)), scan_boxes(*img.size)))
        return center.result() + tiles

    def use_scan(self, scan=None) -> bool:
        """Whether a request scans: as asked (None = the default), and only if the scan is calibrated."""
        return self.scan_calib is not None and (self.scan_default if scan is None else bool(scan))

    def _expert_inputs(self, img):
        from src.expert import expert_views
        return torch.stack(expert_views(img, self.expert_fit["crop"]))

    def _combine(self, lb_mean, expert_x):
        """Scan mean logits (n,) + the expert's crops (n, 5, 3, c, c) -> the combined logits and the expert's own."""
        amp = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with self.lock, torch.inference_mode(), amp:
            ze = self.expert(expert_x.flatten(0, 1).to(self.device)).float().view(len(expert_x), -1).mean(1)
        (w_main, w_exp), b = self.expert_fit["weights"], self.expert_fit["bias"]
        return w_main * lb_mean + w_exp * ze.to(lb_mean.device) + b, ze

    def _run(self, x):  # the model's forward pass, also returning the features both heads read (fingerprints)
        if hasattr(self.model, "logits_and_features"):  # an ensemble: averaged logits, member 0's features
            return self.model.logits_and_features(x)
        f = self.model.backbone(x)
        return self.model.binary_head(f).squeeze(1), self.model.gen_head(f), f

    def _forward(self, x, cam=False):
        """Binary and generator logits and features for a batch. With cam=True also the Grad-CAM map of
        image 0's AI logit, from the same pass, with the same math as pytorch-grad-cam's GradCAM."""
        x = x.to(self.device)
        amp = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with self.lock:
            if not cam:
                with torch.inference_mode(), amp:
                    lb, lg, f = self._run(x)
                return lb.float(), lg.float(), None, f.float()
            acts = []

            def start_graph(module, inputs, out):
                # autograd starts here: the layers before ran without it (no weight requires a gradient)
                out = out.detach().requires_grad_()
                acts.append(out)
                return out

            handle = self.target.register_forward_hook(start_graph)
            try:
                with torch.enable_grad(), amp:
                    lb, lg, f = self._run(x)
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
        return lb.detach().float(), lg.detach().float(), m, f.detach().float()

    def _scores(self, lb, lg, c=None):
        """Raw and calibrated P(AI), and calibrated generator probabilities, per image. c: the calibration
        to use (the scan section for averaged scan logits); default the center-crop one."""
        c = c if c is not None else (self.calib or {})
        p_raw = torch.sigmoid(lb).tolist()
        p = torch.sigmoid(lb / c.get("binary_temperature", 1.0)).tolist()
        g = torch.softmax(lg / c.get("generator_temperature", 1.0), 1).tolist()
        return p_raw, p, [dict(zip(self.generators, row)) for row in g]

    @_on_inference_thread
    def embed(self, raws: list) -> np.ndarray:
        """Fingerprints (backbone features) of image files, as used by the custom-generator bank."""
        out = []
        for i in range(0, len(raws), 32):
            xs = list(self.pool.map(lambda r: self._prep(open_rgb(io.BytesIO(r)))[1], raws[i:i + 32]))
            out.append(self._forward(torch.stack(xs))[3].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    def _custom(self, out: dict, feature):
        """Custom generators (fingerprint bank): a match names the generator; it turns an Uncertain pixel
        verdict into AI-generated, but never overrules a Real one (it only adds a reason then)."""
        m = self.bank.match(feature.cpu().numpy())
        if m is None:
            return
        out["custom_generator"] = m
        if not m["match"]:
            return
        line = (f"Fingerprint: it closely matches your examples of '{m['name']}' "
                f"(similarity {m['similarity']:.2f}, cutoff {m['threshold']:.2f}).")
        if out["verdict"] == "Uncertain" and out["basis"] == "pixels":
            out.update(verdict="AI-generated", basis="fingerprint+pixels", likely_generator=m["name"])
        elif out["verdict"] == "AI-generated":
            out["likely_generator"] = m["name"]
        else:
            line += " The pixels say real, so the verdict stays; treat it as a hint."
        out["reasons"].insert(0, line)

    @staticmethod
    def _mode(out, mode, calib):
        out["mode"] = mode
        line = mode_reason(mode, calib)
        if line:
            out["reasons"].append(line)

    def _verdict(self, p_raw, p, gens, meta, facts, calib=None):
        """Pixel verdict (calibrated), then fused with the file's own provenance metadata."""
        calib = calib if calib is not None else self.calib
        d = pixel_decision(p, gens, calib)
        fused = provenance.fuse(p, gens, meta, (calib or {}).get("threshold", 0.5),
                                pixel_verdict=d["verdict"], pixel_generator=d["likely_generator"])
        pixel = pixel_reasons(p, d, calib, facts)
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
    def predict(self, raw: bytes, img: Image.Image = None, explain=False, image_format="png", scan=None,
                mode=None):
        """Everything the API returns for one file. explain=True adds the Grad-CAM and spectrum images
        (base64, keys gradcam_<format> / spectrum_<format>) and the survival test, in the same model pass.
        raw: the file bytes. img: the decoded image, if the caller has it.
        scan: whole-image scan (None = whenever its calibration exists); adds "scan" (tile scores) and,
        with explain, the AI map image (ai_map_<format>).
        mode: alert level, one of MODES (None = balanced); "mode" in the result is the level used."""
        scan = self.use_scan(scan)
        k = SCAN_VIEWS if scan else 1
        calib = self.scan_calib if scan else self.calib
        t0 = time.perf_counter()
        times = {}
        meta_job = self.pool.submit(_timed, lambda: (provenance.inspect(raw), image_facts(raw)))
        if img is None:
            img = open_rgb(io.BytesIO(raw))  # same decoding as training (fast path for huge JPEGs)
        times["decode"] = _ms(t0)
        t = time.perf_counter()
        use_expert = scan and self.expert is not None
        if explain:
            # each corrupted copy (survival test) is made and cut into its views in its own pool job, so
            # that CPU work runs while the GPU scores the image itself (before: all views first, then
            # one model pass; the copies' views were ~40-90 ms the GPU waited for)
            def bad_inputs(c):
                b = TEST_CONDITIONS[c](img)
                return b, self._inputs(b, scan)  # serial inside a pool job (never nest pool jobs)
            bad_jobs = [self.pool.submit(bad_inputs, c) for c in STABILITY_CONDITIONS]
            spec_job = self.pool.submit(_timed, lambda: encode_image(spectrum(img), image_format))
        if use_expert:  # the expert's crops, prepared in the pool while the main inputs are made
            imgs_job = [self.pool.submit(self._expert_inputs, img)]
        view = self.view(img)
        x = torch.stack(self._inputs(img, scan, parallel=True))
        times["prepare"] = _ms(t)
        t = time.perf_counter()
        lb, lg, cam, feats = self._forward(x, cam=explain)  # image 0 = the center crop (Grad-CAM, fingerprint)
        if explain:  # then the corrupted copies (their views were made meanwhile), in a second pass
            bad = [j.result() for j in bad_jobs]
            if use_expert:
                imgs_job += [self.pool.submit(self._expert_inputs, b) for b, _ in bad]
            lb2, lg2, _, _ = self._forward(torch.stack([v for _, xs in bad for v in xs]))
            lb, lg = torch.cat([lb, lb2]), torch.cat([lg, lg2])
        tiles = torch.sigmoid(lb[2:SCAN_VIEWS] / (self.calib or {}).get("binary_temperature", 1.0)).tolist() if scan else None
        lb, lg = lb.view(-1, k).mean(1), lg.view(-1, k, lg.shape[-1]).mean(1)  # mean logit per image
        if use_expert:
            fused, ze = self._combine(lb, torch.stack([j.result() for j in imgs_job]))
            calib = {**calib, "binary_temperature": 1.0, "uncertain_band": self.expert_fit["uncertain_band"],
                     "modes": self.expert_fit.get("modes")}
            lb_main, lb = lb, fused  # the combination is already calibrated (logistic regression)
        base = calib
        calib, mode = with_mode(calib, mode)
        p_raw, p, gens = self._scores(lb, lg, calib)
        if use_expert:
            p_raw = torch.sigmoid(lb_main).tolist()
        times["model"] = _ms(t)
        (meta, facts), times["metadata"] = meta_job.result()
        out = self._verdict(p_raw[0], p[0], gens[0], meta, facts, calib)
        # every alert level's cut-offs and verdict from this same pass (the website shows them on one gauge);
        # the scores don't depend on the level, only the cut-offs do
        out["cutoffs"], out["verdict_by_mode"] = {}, {}
        for m in MODES:
            cm = with_mode(base, m)[0] or {}
            out["cutoffs"][m] = {"threshold": cm.get("threshold", 0.5), "uncertain_band": cm.get("uncertain_band")}
            out["verdict_by_mode"][m] = (out["verdict"] if cm is calib
                                         else self._verdict(p_raw[0], p[0], gens[0], meta, facts, cm)["verdict"])
        self._custom(out, feats[0])
        self._mode(out, mode, calib)
        out["model"]["scan"] = scan
        if scan:
            out["scan"] = {"views": SCAN_VIEWS, "tile_names": list(TILE_NAMES), "tiles": tiles}
            out["reasons"].append(scan_reason(tiles, out["pixel_verdict"]))
        if use_expert:
            pe = float(torch.sigmoid(ze[0]))
            out["expert"] = {"prob_ai_uncalibrated": pe}
            out["reasons"].append(f"Noise expert (native-resolution model): {pe:.0%} AI on its own; "
                                  "the verdict combines it with the main model.")
        if explain:
            t = time.perf_counter()
            out[f"gradcam_{image_format}"] = encode_image(overlay(view, cam), image_format)
            times["heatmap"] = _ms(t)
            if scan:
                out[f"ai_map_{image_format}"] = encode_image(ai_map(img, tiles), image_format)
                times["ai_map"] = _ms(t) - times["heatmap"]
            out[f"spectrum_{image_format}"], times["spectrum"] = spec_job.result()
            out["stability"] = dict(zip(STABILITY_CONDITIONS, p[1:]))
            cond_verdicts = {c: pixel_decision(pc, gc, calib)["verdict"]
                             for c, pc, gc in zip(STABILITY_CONDITIONS, p[1:], gens[1:])}
            out["reasons"].append(stability_reason(out["pixel_verdict"], cond_verdicts))
        out["timings_ms"] = {**times, "total": _ms(t0)}
        return out

    @_on_inference_thread
    def predict_batch(self, raws: list, scan=None, mode=None, all_modes=False) -> list:
        """Verdicts for several files with batched model passes (no explanation images). A file that
        can't be read gets {"error": message} in its place. An item may also be a decoded PIL image
        (a video frame): it has no file metadata. With all_modes, each result also has
        "verdict_by_mode" {level: verdict} for every alert level, from the same model pass."""
        scan = self.use_scan(scan)
        k = SCAN_VIEWS if scan else 1
        calib = self.scan_calib if scan else self.calib

        def meta_of(r):
            if isinstance(r, Image.Image):
                return {}, {"format": "frame", "width": r.width, "height": r.height}
            return provenance.inspect(r), image_facts(r)

        metas = [self.pool.submit(meta_of, r) for r in raws]

        use_expert = scan and self.expert is not None
        ex_in = {}

        def prep(raw):
            try:
                img = raw if isinstance(raw, Image.Image) else open_rgb(io.BytesIO(raw))
                x = torch.stack(self._inputs(img, scan))
                if use_expert:
                    ex_in[id(x)] = self._expert_inputs(img)
                return x
            except Exception as e:
                return e

        xs = list(self.pool.map(prep, raws))  # decode + crop in parallel
        ok = [i for i, x in enumerate(xs) if isinstance(x, torch.Tensor)]
        out = [{"error": describe_error(x)} if isinstance(x, Exception) else None for x in xs]
        if ok:
            x = torch.cat([xs[i] for i in ok])
            parts = [self._forward(x[j:j + 128]) for j in range(0, len(x), 128)]  # bounded GPU memory
            lb, lg, feats = (torch.cat([q[n] for q in parts]) for n in (0, 1, 3))
            tiles = torch.sigmoid(lb.view(-1, k)[:, 2:] / (self.calib or {}).get("binary_temperature", 1.0)).tolist()
            lb_mean, lg_mean = lb.view(-1, k).mean(1), lg.view(-1, k, lg.shape[-1]).mean(1)
            if use_expert:
                fused, _ = self._combine(lb_mean, torch.stack([ex_in[id(xs[i])] for i in ok]))
                calib = {**calib, "binary_temperature": 1.0, "uncertain_band": self.expert_fit["uncertain_band"],
                         "modes": self.expert_fit.get("modes")}
                p_raw, p, gens = self._scores(fused, lg_mean, calib)
                p_raw = torch.sigmoid(lb_mean).tolist()
            else:
                p_raw, p, gens = self._scores(lb_mean, lg_mean, calib)
            base = calib
            calib, used = with_mode(calib, mode)
            for n, i in enumerate(ok):
                out[i] = self._verdict(p_raw[n], p[n], gens[n], *metas[i].result(), calib)
                if all_modes:
                    out[i]["verdict_by_mode"] = {
                        m: self._verdict(p_raw[n], p[n], gens[n], *metas[i].result(), with_mode(base, m)[0])["verdict"]
                        for m in MODES}
                self._custom(out[i], feats[n * k])  # the center crop's features
                self._mode(out[i], used, calib)
                out[i]["model"]["scan"] = scan
                if scan:
                    out[i]["scan"] = {"views": SCAN_VIEWS, "tile_names": list(TILE_NAMES), "tiles": tiles[n]}
        return out

    def _decision_calib(self, scan, mode):
        """The calibration a batch with these settings decides with (scan section, expert band, alert level)."""
        calib = self.scan_calib if scan else self.calib
        if scan and self.expert is not None:
            calib = {**calib, "binary_temperature": 1.0, "uncertain_band": self.expert_fit["uncertain_band"],
                     "modes": self.expert_fit.get("modes")}
        return with_mode(calib, mode)

    def predict_video(self, raw: bytes, n_frames=16, scan=None, mode=None) -> dict:
        """One answer for a video: n_frames spread over it, scored in one batch, combined (mean of the
        frames' calibrated logits), then fused with the video's own C2PA Content Credentials. Decoding
        runs on the calling thread; only the model pass uses the inference thread."""
        from src import video
        t0 = time.perf_counter()
        meta_job = self.pool.submit(provenance.inspect_video, raw)
        frames, info = video.read_frames(raw, n_frames)
        times = {"decode": _ms(t0)}
        t = time.perf_counter()
        scan = self.use_scan(scan)
        res = self.predict_batch([f for _, f in frames], scan=scan, mode=mode)
        times["model"] = _ms(t)
        calib, used = self._decision_calib(scan, mode)
        p, gens = video.combine(res)
        meta = meta_job.result()
        out = self._verdict(p, p, gens, meta, {"width": info["width"], "height": info["height"]}, calib)
        out.pop("prob_ai_raw")
        ts = [tt for tt, _ in frames]
        out["reasons"].insert(1 if out["basis"] == "pixels" else len(out["reasons"]),
                              video.frame_reason(ts, [r["prob_ai"] for r in res], [r["verdict"] for r in res]))
        out["reasons"] = [r.replace("rates this image", "rates this video") for r in out["reasons"]]
        probs = [r["prob_ai"] for r in res]
        if len(probs) >= 3 and max(probs) - min(probs) > 0.5:  # the mean is clear, the frames are not
            out["reasons"] = [r for r in out["reasons"] if not r.startswith("That is a clear call")]
        hits = video.partly_ai(ts, [r["verdict"] for r in res])
        if out["verdict"] == "Real" and hits:  # most of it looks real, but some parts don't
            when = ", ".join(f"{h:.1f} s" for h in hits[:5] if h is not None)
            out.update(verdict="Uncertain", likely_generator=None)
            out["reasons"].insert(0, f"Parts look AI-generated ({len(hits)} sampled frames"
                                     + (f", around {when}" if when else "") + "), although most of the video "
                                     "looks real: it may be partly generated or edited.")
        self._mode(out, used, calib)
        out["model"]["scan"] = scan
        out["video"] = info
        out["frames"] = [{"time_s": None if tt is None else round(tt, 2), "prob_ai": r["prob_ai"],
                          "verdict": r["verdict"]} for tt, r in zip(ts, res)]
        out["timings_ms"] = {**times, "total": _ms(t0)}
        return out

