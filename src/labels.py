"""Generator classes and mapping of dataset folder names onto them.

Indices 0-5 are unchanged from the first 6-class model, so its weights carry over;
'dalle' was renamed 'openai' (DALL-E + GPT-Image) and 'google', 'flux' were appended.
"""
import re

GENERATORS =["real", "stable_diffusion", "midjourney", "openai", "gan", "other_diffusion", "google", "flux"]
# Class list of checkpoints saved before the 8-class change (they have no "generators" entry).
GENERATORS_V1 = ["real", "stable_diffusion", "midjourney", "dalle", "gan", "other_diffusion"]
GEN_TO_IDX = {g: i for i, g in enumerate(GENERATORS)}
IGNORE = -100  # generator unknown (e.g. Kaggle fakes): only the real/fake head learns from it

# Folders that hold real photos: ArtiFact sources + plain names. OpenFake reals are "real_<source>".
REAL_NAMES = {"real", "nature", "human",
              "afhq", "celebahq", "coco", "ffhq", "imagenet", "landscape", "lsun", "metfaces"}

# Community fine-tunes of Stable Diffusion / SDXL whose names don't say "sd" (OpenFake Civitai models)
SD_FAMILY = ("juggernaut", "realvis", "dreamshaper", "epicrealism", "epic_realism", "epicdream",
             "realistic_vision", "touchofrealism", "cyberrealistic", "pony", "illustrious", "animagine",
             "noobai", "_xl", "xl_")
# Flux-based models whose names don't say "flux": Chroma (from FLUX.1-schnell), Mystic (Freepik / HF Mystic,
# FLUX.1-dev base), the "Amateur Photography [Flux Dev]" LoRA.
FLUX_FAMILY = ("chroma", "mystic", "amateur_photography")


def generator_from_name(name: str):
    """Map a folder/model name such as 'SD15', 'BigGAN', 'flux.1-dev', 'real_pexels' to a class.
    Returns None for 'fake'/'ai'/'unknown' = AI image whose generator is unknown."""
    n = name.lower().replace("-", "_").replace(" ", "_")
    if n in {"fake", "ai", "unknown", "ai_generated"}:
        return None
    # exact names or the "real_" prefix only: fakes like "realistic_vision" must NOT match
    if n in REAL_NAMES or n.startswith("real_"):
        return "real"
    if "midjourney" in n or n == "mj":
        return "midjourney"
    if "dall" in n or "gpt_image" in n or "gpt_4o" in n or n.startswith(("openai", "4o_")):  # 4o_*: GPT-4o image
        return "openai"
    if n == "google" or re.search(r"imagen(?!et)", n) or "nano_banana" in n or "gemini" in n:  # not "...imagenet..."
        return "google"
    if "flux" in n or n.startswith(FLUX_FAMILY):
        return "flux"
    if ("stable" in n or n.startswith("sd") or "wukong" in n or "sdxl" in n or n.endswith("xl")
            or any(k in n for k in SD_FAMILY)):
        return "stable_diffusion"  # Wukong is a Stable Diffusion variant
    if "gan" in n:
        return "gan"
    return "other_diffusion"  # ADM, GLIDE, VQDM, Ideogram, Recraft, HiDream, Qwen-Image, video models, ...
