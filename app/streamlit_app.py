"""Streamlit frontend.  streamlit run app/streamlit_app.py  (start the API first)"""
import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI Image Detector", layout="wide")
st.title("AI vs Real Image Detector")
st.caption("Detects AI-generated images, guesses the generator, and explains why.")

up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
if up:
    raw = up.getvalue()
    try:
        with st.spinner("Analyzing..."):
            r = requests.post(f"{API}/analyze", files={"file": (up.name, raw)}, timeout=120)
    except requests.RequestException as e:
        st.error(f"Cannot reach the detector API at {API} ({type(e).__name__}). "
                 "Start it first: uvicorn api.main:app")
        st.stop()
    if r.status_code != 200:
        try:
            msg = r.json().get("detail", r.text)
        except ValueError:  # not a JSON error body
            msg = r.text or f"HTTP {r.status_code}"
        st.error(msg)
        st.stop()
    res = r.json()

    p = res["prob_ai"]
    c1, c2 = st.columns([1, 1])
    with c1:
        preview = Image.open(io.BytesIO(raw))
        preview.draft("RGB", (1600, 1600))  # huge JPEG photos: decode at reduced size (much faster)
        preview.thumbnail((1600, 1600))
        if preview.mode not in ("RGB", "RGBA", "L"):
            preview = preview.convert("RGB")
        st.image(preview, caption="Uploaded image", width="stretch")
    with c2:
        color = "red" if p >= 0.5 else "green"
        st.markdown(f"## :{color}[{res['verdict']}]")
        st.metric("Probability AI-generated", f"{p:.1%}")
        if res["likely_generator"]:
            st.markdown(f"**Most likely generator:** `{res['likely_generator']}`")
        st.bar_chart(res["generator_probs"])

    st.subheader("Why? Explainability")
    e1, e2 = st.columns(2)
    e1.image(base64.b64decode(res["gradcam_png"]), caption="Grad-CAM: regions that drove the AI score",
             width="stretch")
    e2.image(base64.b64decode(res["spectrum_png"]), caption="Frequency spectrum: AI images often show grid/star patterns",
             width="stretch")

    st.subheader("Metadata check")
    md = res["metadata"]
    st.write({
        "Camera": md["camera"] or "none found",
        "Software": md["software"] or "none found",
        "C2PA Content Credentials marker": md["c2pa_marker"],
        "AI software hints": md["ai_software_hints"] or "none",
    })
    st.caption(md["note"])
