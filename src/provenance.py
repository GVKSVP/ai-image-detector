"""Provenance: what the file itself says about where it came from.

`inspect(raw)` reads only the container structure of a JPEG / PNG / WebP file (EXIF, XMP, PNG text
chunks, C2PA "Content Credentials" boxes). It never decodes pixels, never raises, and takes about a
millisecond. `fuse()` combines that with the pixel model's answer.

Metadata is evidence about the *file*, not the pixels: it is easy to strip (most social networks do)
and easy to fake. So an explicit AI declaration is treated as strong evidence, and camera data only
as weak evidence. C2PA signatures are NOT verified here (that needs the `c2pa-python` library), so
every C2PA result is marked unverified.
"""
import json
import re
import struct
import zlib

from src.labels import GENERATORS, generator_from_name

NOTE = ("Metadata is easy to strip or fake, and most social networks remove it. Its absence means nothing; "
        "C2PA signatures are not verified here.")

# IPTC digital source types (the last path part of the URL) that mean "made by AI".
AI_SOURCE_TYPES = {"trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia",
                   "algorithmicmedia", "trainedalgorithmicdata"}
AI_TOOL_WORDS = ("stable diffusion", "stable-diffusion", "midjourney", "dall-e", "dall·e", "dalle", "comfyui",
                 "automatic1111", "invokeai", "novelai", "fooocus", "draw things", "firefly", "chatgpt",
                 "openai", "gpt-image", "imagen", "gemini", "nano banana", "flux", "sdxl", "leonardo.ai",
                 "ideogram", "playground", "dreamstudio", "bing image creator", "stability ai")
# Vendor words found in C2PA claim generators / softwareAgent -> generator class (None = AI but unclear which).
VENDOR_CLASS = (("chatgpt", "openai"), ("openai", "openai"), ("dall", "openai"), ("gpt-image", "openai"),
                ("gemini", "google"), ("google", "google"), ("sora", "openai"), ("imagen", "google"), ("nano banana", "google"), ("midjourney", "midjourney"),
                ("stability", "stable_diffusion"), ("stable diffusion", "stable_diffusion"),
                ("black forest", "flux"), ("flux", "flux"), ("firefly", "other_diffusion"),
                ("ideogram", "other_diffusion"), ("leonardo", "other_diffusion"))
CAMERA_MAKERS = ("canon", "nikon", "sony", "fujifilm", "apple", "samsung", "google", "leica", "panasonic",
                 "olympus", "om digital", "pentax", "ricoh", "hasselblad", "huawei", "xiaomi", "oneplus", "motorola")
EDITORS = ("photoshop", "lightroom", "gimp", "affinity", "capture one", "snapseed", "paint.net", "pixelmator")
MAX_TEXT = 1 << 20  # never inflate / keep more than 1 MB of one text chunk (zip-bomb guard)


# ---------------------------------------------------------------- helpers
def _clean(s):
    return re.sub(r"\s+", " ", s.replace("\x00", " ")).strip()


def _gen_from_text(text):
    """Best generator class for a free-text model / tool name, else None."""
    t = text.lower()
    for word, cls in VENDOR_CLASS:
        if word in t:
            return cls
    # generator_from_name() answers "other_diffusion" for anything unknown; that is a guess, not evidence.
    for cand in [t.strip()[:80]] + re.findall(r"[a-z0-9._-]{4,}", t):  # also names inside longer strings
        g = generator_from_name(re.sub(r"[^a-z0-9._-]+", "_", cand))
        if g and g not in ("real", "other_diffusion"):
            return g
    return None


def _hints(*texts):
    found = []
    for t in texts:
        low = (t or "").lower()
        for w in AI_TOOL_WORDS:
            if w in low and w not in found:
                found.append(w)
    return found


# ---------------------------------------------------------------- EXIF (minimal TIFF reader)
def _exif(buf):
    """Return dict with make, model, lens, software, date, exposure, gps(bool), user_comment. Never raises."""
    out = {}
    try:
        if buf[:6] == b"Exif\x00\x00":
            buf = buf[6:]
        e = "<" if buf[:2] == b"II" else ">"
        if buf[:2] not in (b"II", b"MM"):
            return out
        sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}

        def ifd(off, depth=0):
            res = {}
            n = struct.unpack_from(e + "H", buf, off)[0]
            for i in range(min(n, 200)):
                tag, typ, cnt, val = struct.unpack_from(e + "HHI4s", buf, off + 2 + 12 * i)
                size = sizes.get(typ, 1) * cnt
                if size <= 4:
                    data = val[:size]
                else:
                    vo = struct.unpack(e + "I", val)[0]
                    data = buf[vo:vo + min(size, 65536)]
                if typ == 2:
                    res[tag] = data.split(b"\x00")[0].decode("latin-1").strip()
                elif typ == 3 and len(data) >= 2:
                    res[tag] = struct.unpack(e + "H", data[:2])[0]
                elif typ == 4 and len(data) >= 4:
                    res[tag] = struct.unpack(e + "I", data[:4])[0]
                elif typ == 5 and len(data) >= 8:
                    a, b = struct.unpack(e + "II", data[:8])
                    res[tag] = a / b if b else None
                elif typ in (1, 7):
                    res[tag] = data
            return res

        i0 = ifd(struct.unpack_from(e + "I", buf, 4)[0])
        sub = {}
        if isinstance(i0.get(0x8769), int):
            sub = ifd(i0[0x8769])
        out["make"], out["model"], out["software"] = i0.get(0x010F), i0.get(0x0110), i0.get(0x0131)
        out["date"] = sub.get(0x9003) or i0.get(0x0132)
        out["lens"] = sub.get(0xA434)
        out["exposure"] = {k: sub.get(t) for k, t in (("exposure_time", 0x829A), ("f_number", 0x829D),
                                                       ("iso", 0x8827), ("focal_length", 0x920A))
                           if sub.get(t) is not None}
        out["gps"] = 0x8825 in i0  # presence only; coordinates are never read
        uc = sub.get(0x9286)
        if isinstance(uc, bytes) and uc:
            head, body = uc[:8], uc[8:]
            if head.startswith(b"UNICODE"):
                body = body.decode("utf-16-be" if e == ">" else "utf-16-le", "ignore") if body[:2] != b"\xff\xfe" \
                    else body[2:].decode("utf-16-le", "ignore")
                out["user_comment"] = body if isinstance(body, str) else ""
            else:
                out["user_comment"] = body.decode("utf-8", "ignore")
    except Exception:
        pass
    return {k: (v.strip() if isinstance(v, str) else v) for k, v in out.items() if v not in (None, "", {})}


# ---------------------------------------------------------------- container walkers
def _walk_jpeg(raw, c):
    i, n = 2, len(raw)
    while i + 4 <= n and raw[i] == 0xFF:
        m = raw[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xDA or m == 0xD9:  # start of scan: all metadata sits before it
            break
        ln = struct.unpack_from(">H", raw, i + 2)[0]
        seg = raw[i + 4:i + 2 + ln]
        if m == 0xE1 and seg.startswith(b"Exif\x00\x00"):
            c["exif_raw"] = seg
        elif m == 0xE1 and seg.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
            c["xmp"].append(seg.split(b"\x00", 1)[1].decode("utf-8", "ignore"))
        elif m == 0xEB and seg[:2] == b"JP":  # APP11 = JUMBF (C2PA)
            c["jumbf"].append(seg)
        elif m == 0xFE:
            c["text"].append(("comment", seg.decode("utf-8", "ignore")))
        i += 2 + ln


def _walk_png(raw, c):
    i, n = 8, len(raw)
    while i + 12 <= n:
        ln, typ = struct.unpack_from(">I4s", raw, i)
        d = raw[i + 8:i + 8 + ln]
        if typ == b"tEXt":
            k, _, v = d.partition(b"\x00")
            c["text"].append((k.decode("latin-1"), v[:MAX_TEXT].decode("utf-8", "ignore")))
        elif typ == b"zTXt":
            k, _, v = d.partition(b"\x00")
            c["text"].append((k.decode("latin-1"), _inflate(v[1:])))
        elif typ == b"iTXt":
            k, _, rest = d.partition(b"\x00")
            if len(rest) >= 2:
                comp, rest = rest[0], rest[2:]
                rest = rest.split(b"\x00", 2)[2] if rest.count(b"\x00") >= 2 else b""
                v = _inflate(rest) if comp else rest[:MAX_TEXT].decode("utf-8", "ignore")
                if k == b"XML:com.adobe.xmp":
                    c["xmp"].append(v)
                else:
                    c["text"].append((k.decode("utf-8", "ignore"), v))
        elif typ == b"eXIf":
            c["exif_raw"] = d
        elif typ == b"caBX":
            c["jumbf"].append(d)
        elif typ == b"IEND":
            break
        i += 12 + ln  # skipping by length: IDAT is never read


def _walk_webp(raw, c):
    i, n = 12, len(raw)
    while i + 8 <= n:
        typ, ln = struct.unpack_from("<4sI", raw, i)
        d = raw[i + 8:i + 8 + ln]
        if typ == b"EXIF":
            c["exif_raw"] = d
        elif typ == b"XMP ":
            c["xmp"].append(d.decode("utf-8", "ignore"))
        elif typ == b"C2PA":
            c["jumbf"].append(d)
        i += 8 + ln + (ln & 1)


def _inflate(b):
    try:
        return zlib.decompressobj().decompress(b, MAX_TEXT).decode("utf-8", "ignore")
    except Exception:
        return ""


# ---------------------------------------------------------------- C2PA (string level, unverified)
def _cbor_text_after(blob, key, start=0):
    """Value of the CBOR text string stored under `key` (a short key such as b'name')."""
    k = blob.find(bytes([0x60 + len(key)]) + key, start)
    if k < 0:
        return None
    p = k + 1 + len(key)
    h = blob[p] if p < len(blob) else 0
    if 0x60 <= h <= 0x77:
        return blob[p + 1:p + 1 + (h - 0x60)].decode("utf-8", "ignore")
    if h == 0x78 and p + 1 < len(blob):
        return blob[p + 2:p + 2 + blob[p + 1]].decode("utf-8", "ignore")
    return None


def _c2pa(jumbf):
    res = {"present": False, "claim_generator": None, "declares_ai": None, "verified": False}
    blob = b"".join(jumbf)
    if b"c2pa" not in blob and b"jumb" not in blob:
        return res, None
    if b"c2pa" not in blob:
        return res, None  # a JUMBF box that isn't a C2PA manifest
    res["present"] = True
    gen = None
    k = blob.find(b"claim_generator_info")
    if k >= 0:
        gen = _cbor_text_after(blob, b"name", k)
    if not gen:  # older manifests: "claim_generator": "<string>"
        gen = _cbor_text_after(blob, b"claim_generator")
    res["claim_generator"] = gen
    low = blob.lower()
    src = None
    m = re.search(rb"digitalsourcetype/([A-Za-z]+)", blob, re.I)
    if m:
        src = m.group(1).decode()
    agents = " ".join(filter(None, [gen] + [a.decode("utf-8", "ignore") for a in
                                            re.findall(rb"(?i)(?:chatgpt|openai|gpt-image[\w.-]*|firefly|dall.?e[\w.-]*|"
                                                       rb"imagen[\w.-]*|gemini[\w ]*|midjourney|"
                                                       rb"microsoft designer|bing image creator)", blob)]))
    if src and src.lower() in AI_SOURCE_TYPES:
        res["declares_ai"] = True
    elif src and src.lower() == "digitalcapture":
        res["declares_ai"] = False
    elif _hints(agents):
        res["declares_ai"] = True
    elif b"c2pa.created" in low or gen:
        res["declares_ai"] = None  # a manifest, but it says nothing about AI
    return res, (src, agents)


# ---------------------------------------------------------------- text analysis
def _json_load(s):
    try:
        return json.loads(s)
    except Exception:
        return None


def _models_from_comfy(prompt_json):
    """Checkpoint / UNet / LoRA file names in a ComfyUI API-format graph."""
    names = []
    if isinstance(prompt_json, dict):
        for node in prompt_json.values():
            ins = node.get("inputs", {}) if isinstance(node, dict) else {}
            for k in ("ckpt_name", "unet_name", "model_name", "checkpoint"):
                v = ins.get(k)
                if isinstance(v, str) and v not in names:
                    names.append(v)
    return names


def _analyze_text(c, ev, found):
    """Fill `found` (gen, tool) from PNG text chunks / JPEG comments / EXIF UserComment."""
    items = list(c["text"])
    if c.get("user_comment"):
        items.append(("UserComment", c["user_comment"]))
    for key, val in items:
        kl, vl = key.lower(), val.lower()
        if "steps:" in vl and ("sampler:" in vl or "cfg scale:" in vl or "seed:" in vl):
            m = re.search(r"model: ?([^,\n]+)", val, re.I)
            model = m.group(1).strip() if m else None
            tool = "Stable Diffusion WebUI (A1111/Forge style)"
            found.append((_gen_from_text(model) if model else None, None, True,
                          f"Generation parameters ('{key}') from {tool}" + (f", model: {model}" if model else "")))
        elif kl in ("prompt", "workflow") and val.lstrip().startswith("{"):
            j = _json_load(val)
            names = _models_from_comfy(j) if kl == "prompt" else re.findall(r'"([^"]+\.(?:safetensors|ckpt|gguf))"', val)
            if isinstance(j, dict) and (kl == "workflow" or names or any(isinstance(v, dict) and "class_type" in v
                                                                         for v in j.values())):
                gen = next((g for g in (_gen_from_text(x) for x in names) if g), None)
                found.append((gen, None, True,
                              f"ComfyUI {kl} graph" + (f" (models: {', '.join(names[:3])})" if names else "")))
        elif kl in ("invokeai_metadata", "sd-metadata", "invokeai_graph"):
            j = _json_load(val) or {}
            model = j.get("model", {}).get("model_name") if isinstance(j.get("model"), dict) else j.get("model")
            found.append((_gen_from_text(str(model)) if model else None, None, True,
                          "InvokeAI generation metadata" + (f" (model: {model})" if model else "")))
        elif kl == "software" and "novelai" in vl:
            found.append(("other_diffusion", "other_diffusion", True, "NovelAI image metadata (Software: NovelAI)"))
        elif kl == "comment" and '"steps"' in vl and '"sampler"' in vl:
            found.append(("other_diffusion", "other_diffusion", True, "NovelAI-style generation JSON in the comment"))
        elif "fooocus" in vl and ("base_model" in vl or "prompt" in vl):
            j = _json_load(val) or {}
            found.append((_gen_from_text(str(j.get("base_model", ""))) or "stable_diffusion", "stable_diffusion", True,
                          "Fooocus generation metadata"))
        elif kl in ("parameters", "description", "comment", "usercomment") and '"model"' in vl and (
                '"steps"' in vl or '"sampler"' in vl) and "novelai" not in vl:  # Draw Things / generic JSON
            j = _json_load(val) or {}
            model = j.get("model")
            found.append((_gen_from_text(str(model)) if model else None, None, True,
                          "Generation parameters JSON" + (f" (model: {model})" if model else "")))
        elif re.search(r"job id: ?[0-9a-f-]{36}", vl):  # not the bare word: prompts can mention Midjourney
            found.append(("midjourney", "midjourney", True, f"Midjourney job info in '{key}'"))


def _analyze_xmp(xmps):
    out = {"tool": None, "source_type": None, "text": ""}
    for x in xmps:
        out["text"] += x[:200000]
        m = re.search(r"CreatorTool(?:>|=\")\s*([^<\"]+)", x)
        if m and not out["tool"]:
            out["tool"] = _clean(m.group(1))
        m = re.search(r"DigitalSourceType(?:>|=\")\s*(?:<[^>]*>)?\s*([^<\"]*)", x)
        if m:
            out["source_type"] = m.group(1).strip().rstrip("/").split("/")[-1] or out["source_type"]
        if not m:
            m = re.search(r"digitalsourcetype/([A-Za-z]+)", x, re.I)
            if m:
                out["source_type"] = m.group(1)
    return out


# ---------------------------------------------------------------- public API
def _empty():
    return {"camera": None, "software": None, "has_exif": False, "c2pa_marker": False, "ai_software_hints": [],
            "c2pa": {"present": False, "claim_generator": None, "declares_ai": None, "verified": False},
            "source_type": None, "generator_hint": None, "points_to": None, "strength": None,
            "evidence": [], "note": NOTE}


def inspect(raw: bytes) -> dict:
    """Read provenance metadata from file bytes. Fast (no pixel decode) and never raises."""
    r = _empty()
    try:
        _inspect(raw, r)
    except Exception:
        pass
    return r


def _inspect(raw, r):
    c = {"xmp": [], "text": [], "jumbf": [], "exif_raw": None}
    if raw[:3] == b"\xff\xd8\xff":
        _walk_jpeg(raw, c)
    elif raw[:8] == b"\x89PNG\r\n\x1a\n":
        _walk_png(raw, c)
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        _walk_webp(raw, c)
    else:
        r["evidence"].append("Not a JPEG, PNG or WebP file: no metadata read.")
        return
    ev = r["evidence"]
    ex = _exif(c["exif_raw"]) if c["exif_raw"] else {}
    c["user_comment"] = ex.get("user_comment")
    r["has_exif"] = bool(ex)
    cam = " ".join(x for x in (ex.get("make"), ex.get("model")) if x)
    if cam and ex.get("make") and ex.get("model", "").lower().startswith(ex["make"].lower()):
        cam = ex["model"]
    r["camera"] = cam or None
    soft = ex.get("software")
    xmp = _analyze_xmp(c["xmp"])
    soft = soft or xmp["tool"]
    for k, v in c["text"]:
        if k.lower() == "software" and not soft:
            soft = _clean(v)[:100]
    r["software"] = soft
    r["source_type"] = xmp["source_type"]

    c2, c2extra = _c2pa(c["jumbf"])
    r["c2pa"], r["c2pa_marker"] = c2, c2["present"]
    if c2extra and c2extra[0] and not r["source_type"]:
        r["source_type"] = c2extra[0]

    r["ai_software_hints"] = _hints(soft, xmp["tool"], c2["claim_generator"], c2extra[1] if c2extra else "",
                                    xmp["text"][:20000])
    found = []
    _analyze_text(c, ev, found)

    strong_ai, gen = False, None
    # 1. Generator parameters (A1111, ComfyUI, ...)
    for g, fallback, _s, line in found:
        strong_ai = True
        gen = gen or g or fallback
        ev.append(line)
    # 2. IPTC / C2PA source type
    st = (r["source_type"] or "").lower()
    if st in AI_SOURCE_TYPES:
        strong_ai = True
        ev.append(f"Digital source type declared as '{r['source_type']}' (the standard label for AI-made media)")
        tool_text = " ".join(filter(None, [soft, xmp["tool"], c2["claim_generator"], c2extra[1] if c2extra else ""]))
        gen = gen or _gen_from_text(tool_text)
    elif st == "digitalcapture":
        ev.append("Digital source type declared as 'digitalCapture' (a camera capture)")
    # 3. C2PA
    if c2["present"]:
        who = c2["claim_generator"] or "unknown tool"
        ev.append(f"C2PA Content Credentials present (made by: {who}); signature NOT verified")
        if c2["declares_ai"]:
            strong_ai = True
            gen = gen or _gen_from_text(" ".join(filter(None, [c2["claim_generator"], c2extra[1] if c2extra else ""])))
            ev.append("The Content Credentials declare the image as AI-generated")
    # 4. Software / creator tool naming an AI generator, with no better proof
    tool = next((x for x in (soft, cam) if x and _hints(x)), None)  # some tools put their name in Make/Model
    if not strong_ai and tool:
        strong_ai = True
        gen = _gen_from_text(tool)
        ev.append(f"Software / device field names an AI tool: '{tool}'")
    elif not strong_ai and xmp["text"] and re.search(r"firefly|generative ?fill|generative ?expand", xmp["text"], re.I):
        ev.append("XMP mentions Adobe generative AI features (part of the image may be AI-made)")
        r["strength"], r["points_to"] = "weak", "ai"
        gen = None

    if strong_ai:
        r["points_to"], r["strength"] = "ai", "strong"
        r["generator_hint"] = gen if gen in GENERATORS and gen != "real" else None
        return
    # Weak evidence
    maker = (ex.get("make") or "").lower()
    if cam and ex.get("exposure") and any(m in maker or m in cam.lower() for m in CAMERA_MAKERS):
        r["points_to"], r["strength"] = "real", "weak"
        bits = [f"{k.replace('_', ' ')} {round(v, 4) if isinstance(v, float) else v}" for k, v in ex["exposure"].items()]
        ev.append(f"Camera EXIF: {cam}" + (f" ({', '.join(bits)})" if bits else "")
                  + (", with GPS data" if ex.get("gps") else "")
                  + ". Weak evidence: EXIF can be copied onto any file.")
    elif cam:
        ev.append(f"EXIF names a device ({cam}) but no exposure data. Weak evidence.")
    if c2["present"] and not r["points_to"]:
        ev.append("A C2PA manifest exists but declares no AI source.")
    if soft and any(e in soft.lower() for e in EDITORS):
        ev.append(f"Edited with {soft}. This says nothing about whether the original was real.")
    if r["strength"] == "weak" and r["points_to"] == "ai":
        pass
    elif not ev:
        ev.append("No provenance metadata found (common: it is stripped by most sites and apps).")


def fuse(prob_ai: float, generator_probs: dict, meta: dict, threshold: float = 0.5,
         pixel_verdict: str = None, pixel_generator: str = None) -> dict:
    """Combine the pixel model with metadata.

    Policy:
      * Strong AI declaration in the metadata (C2PA / IPTC AI source type / generation parameters /
        AI tool in the Software field) -> "AI-generated", generator from the metadata if it names one.
        Nobody puts a fake AI label on a real photo, so this overrides pixels that say "real".
      * Camera EXIF (weak, points to real) never overrides pixels: EXIF is trivially copied. It is only
        mentioned as a reason.
      * Weak AI hints only add reasons.
      * Otherwise the pixel verdict stands. `pixel_verdict` is the predictor's calibrated verdict (it may
        be "Uncertain"); if not given it is derived from `prob_ai` and `threshold`.
      * `pixel_generator` is the predictor's calibrated generator for an AI verdict (it may be "unknown"
        when no known family fits); if not given, the top AI class of `generator_probs` is used.
    """
    meta = meta or {}
    generator_probs = generator_probs or {}
    pv = pixel_verdict or ("AI-generated" if prob_ai >= threshold else "Real")
    ai_gens = {k: v for k, v in generator_probs.items() if k != "real"}
    top = pixel_generator or (max(ai_gens, key=ai_gens.get) if ai_gens else None)
    ev = meta.get("evidence") or []
    out = {"verdict": pv, "prob_ai_final": float(prob_ai), "likely_generator": top if pv == "AI-generated" else None,
           "basis": "pixels", "reasons": []}
    if meta.get("points_to") == "ai" and meta.get("strength") == "strong":
        out.update(verdict="AI-generated", prob_ai_final=max(float(prob_ai), 0.99), basis="metadata+pixels",
                   likely_generator=meta.get("generator_hint") or top)
        out["reasons"] += ev[:3]
        if pv == "Real":
            out["reasons"].append("The pixels alone looked real, but the file declares itself AI-made, "
                                  "which is rarely done falsely.")
    else:
        if meta.get("points_to") == "ai":
            out["reasons"] += ev[:2]
        if meta.get("points_to") == "real" and meta.get("strength") == "weak":
            note = "This does not change the verdict: EXIF is easy to copy."
            out["reasons"] += [ev[0] + " " + note] if ev else [note]
    return out
