"""The trained weights as GitHub Release files: download them, or (maintainer) prepare them for upload.

python -m src.weights get             download the app's model into checkpoints/ (only files that are missing)
python -m src.weights get --if-none   the same, but do nothing when a model is already there (start_app uses it)
python -m src.weights pack            write the upload files into checkpoints/release/ and their list into weights.json

weights.json (in git) pins every file's size and SHA-256, so a changed or broken download is never loaded.
Packed weights are fp16: half the size, and the app computes in fp16 on a GPU anyway.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

MANIFEST = Path("weights.json")
RELEASE_DIR = Path("checkpoints/release")
TAG = "v1.0"
BASE_URL = f"https://github.com/GVKSVP/ai-image-detector/releases/download/{TAG}"
KEEP = ("backbone", "image_size", "mean", "std", "generators", "epoch")  # what load_detector needs besides the weights


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def asset_name(path: str) -> str:
    """Release files have no folders: checkpoints/v2/best.pt -> v2-best.pt."""
    return "-".join(PurePosixPath(path).parts[1:])


def _safe(path: str) -> Path:
    p = PurePosixPath(path)
    if p.is_absolute() or "\\" in path or ":" in path or ".." in p.parts or p.parts[:1] != ("checkpoints",):
        raise ValueError(f"weights.json: refusing the path {path!r}")
    return Path(path)


def _download(url, dest: Path, size: int, digest: str):
    """To <dest>.part, checked, then renamed: an interrupted or wrong download never looks finished."""
    if urllib.parse.urlparse(url).scheme != "https":
        raise ValueError(f"not an https address: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h, n = hashlib.sha256(), 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ai-image-detector"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                n += len(chunk)
                if n > size:
                    break
                h.update(chunk)
                f.write(chunk)
                if sys.stdout.isatty():
                    print(f"\r  {dest.as_posix()}: {n / 2**20:.0f} / {size / 2**20:.0f} MB", end="", flush=True)
        if sys.stdout.isatty():
            print()
        if n != size or h.hexdigest() != digest:
            raise ValueError(f"{url}: the file is not the expected one (size or SHA-256 differs)")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def get(manifest=MANIFEST) -> int:
    """Download what is missing; never overwrites a file. Returns how many files were downloaded."""
    spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
    files = [(f, _safe(f["path"])) for f in spec["files"]]
    todo = []
    for f, dest in files:
        if not dest.exists():
            todo.append((f, dest))
        elif dest.stat().st_size != f["size"] or sha256(dest) != f["sha256"]:
            print(f"kept your own {dest.as_posix()} (it differs from the released file)")
    if todo:
        print(f"downloading {len(todo)} files, {sum(f['size'] for f, _ in todo) / 2**20:.0f} MB, from {spec['base_url']}")
    for f, dest in todo:
        _download(f"{spec['base_url']}/{urllib.parse.quote(f['asset'])}", dest, f["size"], f["sha256"])
        print(f"ok {dest.as_posix()}")
    return len(todo)


def pack(out=RELEASE_DIR, manifest=MANIFEST, base_url=BASE_URL, spec_path=None, extra=()):
    """The app's ensemble (first in src.model.ENSEMBLES) as upload files: fp16 weights without training
    extras, its calibration and references, and the texts in `extra` (licenses)."""
    import torch

    from src.model import ENSEMBLES, ensemble_members
    spec_path = Path(spec_path or ENSEMBLES[0])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = []

    def add(path, write):
        path = Path(path).as_posix()
        asset = out / asset_name(path)
        write(asset)
        files.append({"path": path, "asset": asset.name, "size": asset.stat().st_size, "sha256": sha256(asset)})

    def weights(member):
        ck = torch.load(member, map_location="cpu", weights_only=False)
        small = {k: ck[k] for k in KEEP}
        small["val"] = {k: float(v) for k, v in ck["val"].items()}  # val AUC + epoch tie it to its calibration
        small["model"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["model"].items()}
        return lambda dest: torch.save(small, dest)

    add(spec_path, lambda d: shutil.copyfile(spec_path, d))
    for suffix in (".calib.json", ".refs.npz"):
        p = spec_path.with_suffix(suffix)
        if p.exists():
            add(p, lambda d, p=p: shutil.copyfile(p, d))
    for member in ensemble_members(spec_path):
        add(member, weights(member))
    for p in extra:
        add(f"checkpoints/{Path(p).name}", lambda d, p=p: shutil.copyfile(p, d))
    Path(manifest).write_text(json.dumps({"base_url": base_url, "files": files}, indent=2) + "\n",
                              encoding="utf-8", newline="\n")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["get", "pack"])
    ap.add_argument("--if-none", action="store_true", help="get: only when the app has no model at all")
    args = ap.parse_args()
    if args.command == "pack":
        files = pack(extra=sorted(Path("deploy/weights").glob("*.md")))
        print(f"{len(files)} files, {sum(f['size'] for f in files) / 2**20:.0f} MB in {RELEASE_DIR.as_posix()}/; "
              f"list in {MANIFEST}. Upload them all to the GitHub release {TAG}.")
        return
    if args.if_none:
        from src.model import default_checkpoint
        if Path(default_checkpoint()).exists():
            return
    try:
        if not get():
            print("nothing to download: every file is here")
    except (OSError, ValueError) as e:  # URLError / HTTPError are OSErrors
        sys.exit(f"Could not get the weights: {e}")


if __name__ == "__main__":
    main()
