"""Generator classes and mapping of dataset folder names onto them."""

GENERATORS = ["real", "stable_diffusion", "midjourney", "dalle", "gan", "other_diffusion"]
GEN_TO_IDX = {g: i for i, g in enumerate(GENERATORS)}
IGNORE = -100  # generator unknown (e.g. Kaggle fakes): only the real/fake head learns from it

# ArtiFact folders that hold real photos
ARTIFACT_REAL = {"afhq", "celebahq", "coco", "ffhq", "imagenet", "landscape", "lsun", "metfaces"}


def generator_from_name(name: str):
    """Map a folder/source name such as 'SD15' or 'BigGAN' to a class.
    Returns None for 'fake'/'ai'/'unknown' = AI image whose generator is unknown."""
    n = name.lower().replace("-", "_").replace(" ", "_")
    if n in {"fake", "ai", "unknown", "ai_generated"}:
        return None
    if n in ARTIFACT_REAL or n in {"real", "nature", "human"}:
        return "real"
    if "midjourney" in n or n == "mj":
        return "midjourney"
    if "dall" in n:
        return "dalle"
    if "stable" in n or n.startswith("sd") or "wukong" in n or "sdxl" in n:
        return "stable_diffusion"  # Wukong is a Stable Diffusion variant
    if "gan" in n:
        return "gan"
    return "other_diffusion"  # ADM, GLIDE, VQDM, DDPM, latent diffusion, ...
