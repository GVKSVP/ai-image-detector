"""Streamlit frontend.  streamlit run app/streamlit_app.py  (start the API first)

The verdict is asked for first with explain=false (one quick model pass) and shown at once. The Grad-CAM,
spectrum and survival test come from a second request while the verdict is already on screen.
"""
import base64
import io
import os
import re

import pandas as pd
import requests
import streamlit as st
from PIL import Image

API = os.getenv("API_URL", "http://127.0.0.1:8000")
VERDICT_COLORS = {"AI-generated": "red", "Real": "green", "Uncertain": "orange"}
GENERATOR_NAMES = {"stable_diffusion": "Stable Diffusion", "midjourney": "Midjourney",
                   "openai": "OpenAI (DALL·E / GPT-Image)", "dalle": "DALL·E", "gan": "GAN",
                   "other_diffusion": "Other diffusion model", "google": "Google (Imagen / Gemini)",
                   "flux": "FLUX", "real": "Real photo"}
CONDITION_NAMES = {"jpeg_50": "JPEG 50", "resize_0.5": "resize ×0.5", "blur_1.0": "blur", "webp_75": "WebP 75"}
METADATA_FIELDS = {  # the main table; every other key is under "All metadata fields"
    "camera": "Camera", "software": "Software", "c2pa_marker": "C2PA Content Credentials marker",
    "source_type": "Digital source type", "generator_hint": "Generator named in the file",
    "ai_software_hints": "AI software hints", "points_to": "Points to", "strength": "Evidence strength",
}


def plain(text) -> str:
    """Escape Markdown, so text from the file's metadata shows as written (no links, images or colors)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~:$])", r"\\\1", str(text))


def fmt(v) -> str:
    """A metadata value as short text; new keys may hold lists or dicts."""
    if v is None or v == [] or v == {}:
        return "none found"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (list, tuple)):
        return ", ".join(map(str, v))
    if isinstance(v, dict):
        return ", ".join(f"{k}: {fmt(x)}" for k, x in v.items())
    return str(v)


def ask(raw: bytes, name: str, path: str = "/analyze", **params) -> dict:
    """POST the file to the API (/analyze or /analyze/video). On any failure show a clear error and stop the page."""
    try:
        r = requests.post(f"{API}{path}", params=params, files={"file": (name, raw)}, timeout=300)
    except requests.RequestException as e:
        st.error(f"Cannot reach the detector API at {API} ({type(e).__name__}). Start it first: uvicorn api.main:app")
        st.stop()
    try:
        body = r.json()
    except ValueError:  # not a JSON body
        body = None
    if r.status_code != 200 or not isinstance(body, dict):
        detail = body.get("detail") if isinstance(body, dict) else None
        st.error(plain(detail or r.text or f"HTTP {r.status_code}"))
        st.stop()
    return body


def show_verdict(res: dict):
    md = res.get("metadata") or {}
    c2 = md.get("c2pa") or {}
    v = c2.get("verification") or {}
    if md.get("strength") in ("strong", "verified") and md.get("points_to") == "ai":
        who = c2.get("claim_generator") or md.get("software") or GENERATOR_NAMES.get(md.get("generator_hint"))
        how = "C2PA" if c2.get("declares_ai") else "IPTC source type" if md.get("source_type") else "file metadata"
        state = (f"verified, signed by {v.get('signer') or v.get('signed_by')}" if md["strength"] == "verified"
                 else "signature valid, signer not on the trust list" if how == "C2PA" and v.get("status") == "valid"
                 else "unverified")
        st.error(f"**File declares AI origin{': ' + plain(who) if who else ''}** ({how}, {plain(state)})")
    elif md.get("strength") == "verified" and md.get("points_to") == "real":
        st.success(f"**Verified Content Credentials: camera capture**, signed by {plain(v.get('signer') or v.get('signed_by') or '?')}")
    if v.get("status") == "tampered":
        st.warning("**Content Credentials don't match this image**: it was changed after signing, "
                   "or the credentials were copied from another file.")
    verdict = res["verdict"]
    st.markdown(f"## :{VERDICT_COLORS.get(verdict, 'gray')}[{verdict}]")
    st.metric("Probability AI-generated", f"{res.get('prob_ai_final', res['prob_ai']):.1%}")
    if verdict == "Uncertain":
        st.warning("The score is in the range where this model is not reliable either way.")
    if res.get("basis") in ("metadata+pixels", "verified-c2pa+pixels"):
        st.info(f"This verdict comes from the file's own declaration in its metadata"
                + (" (cryptographically verified). " if res["basis"].startswith("verified") else ". ")
                + f"The pixels alone say {res.get('pixel_verdict')} ({res['prob_ai']:.0%} AI).")
    gen = res.get("likely_generator")
    cg = res.get("custom_generator") or {}
    if cg.get("match") and gen == cg.get("name"):
        st.markdown(f"**Most likely generator:** {plain(gen)} (learned from your examples)")
    elif gen == "unknown":
        st.markdown("**Most likely generator:** unknown")
        st.caption("No generator family the model knows fits well: it may be a newer or unseen generator.")
    elif gen:
        st.markdown(f"**Most likely generator:** {plain(GENERATOR_NAMES.get(gen, gen))}")
    if res.get("reasons"):
        st.markdown("\n".join(f"- {plain(r)}" for r in res["reasons"]))
    if md.get("camera"):
        st.caption(f"Camera EXIF: {plain(md['camera'])}. Weak evidence: EXIF is easy to copy onto any file.")
    st.bar_chart(res["generator_probs"])


def show_explanations(ex: dict):
    fmt_ = "jpeg" if "gradcam_jpeg" in ex else "png"
    has_map = f"ai_map_{fmt_}" in ex
    cols = st.columns(3 if has_map else 2)
    if has_map:
        cols[0].image(base64.b64decode(ex[f"ai_map_{fmt_}"]), width="stretch",
                      caption="AI map: each part of the whole image scored on its own (green real, red AI)")
    cols[-2].image(base64.b64decode(ex[f"gradcam_{fmt_}"]), width="stretch",
                   caption="Grad-CAM: regions that drove the AI score (the center crop the model sees)")
    cols[-1].image(base64.b64decode(ex[f"spectrum_{fmt_}"]), width="stretch",
                   caption="Frequency spectrum: AI images often show grid/star patterns")
    if ex.get("stability"):
        line = next((r for r in ex.get("reasons", []) if r.startswith("Survival test")), "Survival test")
        scores = " · ".join(f"{CONDITION_NAMES.get(c, c)} {p:.0%}" for c, p in ex["stability"].items())
        st.caption(f"{plain(line)}  \nP(AI) after re-encoding: {plain(scores)}")


def feedback_box(raw: bytes, name: str, res: dict):
    """Corrections go to the API's /feedback: saved for the next training run."""
    with st.expander("Is this verdict wrong? Tell the model"):
        with st.form("feedback"):
            truth = st.radio("What is this image really?", ["AI-generated", "Real photo"], horizontal=True,
                             index=1 if res.get("verdict") == "AI-generated" else 0)
            gen = st.selectbox("Which generator, if you know it (AI images only)",
                               ["don't know"] + [g for g in GENERATOR_NAMES if g not in ("real", "dalle")],
                               format_func=lambda g: GENERATOR_NAMES.get(g, g))
            if st.form_submit_button("Save for the next training run"):
                data = {"label": "real" if truth == "Real photo" else "ai", "generator": "" if gen == "don't know" else gen}
                try:
                    r = requests.post(f"{API}/feedback", files={"file": (name, raw)}, data=data, timeout=60)
                    r.raise_for_status()
                    st.success(f"Saved ({r.json()['total']} corrected images so far). The next training run learns from it.")
                except (requests.RequestException, ValueError, KeyError) as e:
                    st.error(f"Could not save the correction ({type(e).__name__}).")


def show_metadata(md: dict):
    st.subheader("Metadata check")
    if md.get("evidence"):
        st.markdown("\n".join(f"- {plain(e)}" for e in md["evidence"]))
    rows = [{"Field": label, "Value": plain(fmt(md.get(key)))} for key, label in METADATA_FIELDS.items() if key in md]
    if rows:
        st.table(rows)
    with st.expander("All metadata fields"):
        st.json(md)
    if md.get("note"):
        st.caption(plain(md["note"]))


st.set_page_config(page_title="AI Image Detector", layout="wide")
st.title("AI vs Real Image Detector")
st.caption("Detects AI-generated images, guesses the generator, and explains why.")

MODES = {"cautious": "Cautious: few false alarms", "balanced": "Balanced",
         "sensitive": "Sensitive: catches more AI images"}
mode = st.radio("Alert level", list(MODES), index=1, format_func=MODES.get, horizontal=True,
                help="Cautious says AI-generated only when very sure (for accusing someone, publishing). "
                     "Sensitive flags more AI images but also more real photos (for screening). "
                     "The cut-offs are fitted on validation images.")
VIDEO_TYPES = ["mp4", "m4v", "mov", "webm", "avi", "mkv"]


def show_video(raw: bytes, name: str):
    c1, c2 = st.columns([1, 1])
    with c2:
        with st.spinner("Sampling frames and analyzing..."):
            res = ask(raw, name, path="/analyze/video", mode=mode, n_frames=16)
        show_verdict(res)
    with c1:
        st.video(raw)
        v = res.get("video") or {}
        st.caption(f"{v.get('width')}×{v.get('height')}, {v.get('duration_s')} s at {v.get('fps')} fps, codec "
                   f"{plain(v.get('codec') or '?')}; {v.get('frames_sampled')} frames analyzed")
    frames = res.get("frames") or []
    if frames:
        st.subheader("AI score over the video")
        t = [f["time_s"] if f["time_s"] is not None else i for i, f in enumerate(frames)]
        st.line_chart(pd.DataFrame({"P(AI) per frame": [f["prob_ai"] for f in frames]}, index=pd.Index(t, name="seconds")))
        st.caption("Each point is one sampled frame scored like an image. A bump means that part may be "
                   "generated or edited. Tested on synthetic clips only so far: treat video verdicts with care.")
    show_metadata(res.get("metadata") or {})
    st.caption(f"Server time: {res.get('timings_ms', {}).get('total', 0):.0f} ms" + (" (cached)" if res.get("cached") else ""))


up = st.file_uploader("Upload an image or a video", type=["jpg", "jpeg", "png", "webp"] + VIDEO_TYPES)
if up and up.name.rsplit(".", 1)[-1].lower() in VIDEO_TYPES:
    show_video(up.getvalue(), up.name)
elif up:
    raw = up.getvalue()
    c1, c2 = st.columns([1, 1])
    with c2:  # the verdict first: one quick model pass
        with st.spinner("Analyzing..."):
            res = ask(raw, up.name, explain="false", mode=mode)
        show_verdict(res)
        if res.get("mode", mode) != mode:
            st.caption("This model's calibration has no alert levels yet, so the balanced level was used.")
    with c1:
        preview = Image.open(io.BytesIO(raw))
        preview.draft("RGB", (1600, 1600))  # huge JPEG photos: decode at reduced size (much faster)
        preview.thumbnail((1600, 1600))
        if preview.mode not in ("RGB", "RGBA", "L"):
            preview = preview.convert("RGB")
        st.image(preview, caption="Uploaded image", width="stretch")

    st.subheader("Why? Explainability")
    with st.spinner("Computing the AI map, Grad-CAM, spectrum and survival test..."):
        ex = ask(raw, up.name, explain="true", image_format="jpeg", mode=mode)
    show_explanations(ex)
    show_metadata(res.get("metadata") or {})
    feedback_box(raw, up.name, res)

    times = [f"{label} {r['timings_ms']['total']:.0f} ms" + (" (cached)" if r.get("cached") else "")
             for label, r in (("verdict", res), ("explanations", ex)) if "total" in r.get("timings_ms", {})]
    model = res.get("model") or {}
    st.caption(f"Server time: {', '.join(times) or 'n/a'} · model {plain(model.get('checkpoint', '?'))}, "
               f"epoch {model.get('epoch', '?')}" + (", calibrated" if model.get("calibrated") else ""))
