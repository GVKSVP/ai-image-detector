"""Stage 4 data: single image files (not parquet shards) for the generators the app still misses most.

python -m src.download_extra                 # the three stage-4 sets
python -m src.download_extra mj7_felix       # just one
python -m src.download_extra real_pets real_vizwiz real_textvqa   # stage 5: real photos (see REAL_SETS below)
python -m src.download_extra real_phone      # stage 6: recent phone photos from Wikimedia Commons (see phones())

Stage-4 sets (all fake-only; written into data/raw/openfake/train/<folder>/ so the sampler balances them against
that source's real photos and MatchJpeg uses its JPEG qualities, the same rule as stage 3):
  mj7_felix     wafflefan/felix-midjourney-archive (CC0): the 800 images with model_version 7, cut out of
                its 44 WebDataset tar parts with HTTP range requests (an index of the tars is built once by
                reading only the 512-byte headers), checked against the archive's SHA-256. One creator's
                work, so its style is narrow.        -> folder midjourney-7
  flux2_fredy   FredyRivera-dev/Flux2-Image (Apache-2.0): 1024 px PNGs, 4 per prompt; one per prompt, up to
                FLUX2_FREDY_N (default 4000) prompts. The FLUX.2 variant is not stated by its author.
                                                     -> folder flux.2-unstated
  flux2_stock   agentlans/FLUX.2-klein-4B-stock-photos (CC0): ~5,290 photo-like JPEGs.
                                                     -> folder flux.2-klein-4b-stock

HOLDOUT_PCT (15) % of each set, chosen by a hash of the file name, goes to data/raw/weak_test/test/<folder>/
instead: test only, so the gain on these generators can be measured on images the model never trained on.
Resume: files already on disk with the right size are skipped. Bytes are written as stored (never re-encoded).
"""
import csv
import hashlib
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

RAW = Path("data/raw")
META = RAW / "_meta"
HOLDOUT_PCT = int(os.environ.get("HOLDOUT_PCT", "15"))
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
FELIX = "wafflefan/felix-midjourney-archive"
SESSION = requests.Session()


def held_out(name: str) -> bool:
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 100 < HOLDOUT_PCT


def dest(folder: str, fname: str) -> Path:
    if held_out(fname):
        return RAW / "weak_test" / "test" / folder / fname
    return RAW / "openfake" / "train" / folder / fname


def get(url: str, rng=None, tries=6) -> bytes:
    for t in range(tries):
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}, timeout=120)
            if r.status_code in (200, 206):
                return r.content
            err = RuntimeError(f"HTTP {r.status_code} for {url}")
        except requests.RequestException as e:
            err = e
        time.sleep(2 + 4 * t)
    raise err


def save(path: Path, data: bytes, size=None, sha256=None) -> bool:
    if size is not None and len(data) != size:
        print(f"[bad size] {path.name}: {len(data)} != {size}")
        return False
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        print(f"[bad sha256] {path.name}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def run_jobs(jobs, workers=8):
    """jobs: (path, size, fn) with fn() -> bytes or (bytes, sha256). Skips files already on disk."""
    todo = [j for j in jobs if not (j[0].exists() and (j[1] is None or j[0].stat().st_size == j[1]))]
    print(f"{len(jobs) - len(todo)} on disk, {len(todo)} to fetch")
    ok = bad = 0

    def one(j):
        path, size, fn = j
        out = fn()
        data, sha = out if isinstance(out, tuple) else (out, None)
        return save(path, data, size, sha)

    with ThreadPoolExecutor(workers) as ex:
        for i, good in enumerate(ex.map(one, todo), 1):
            ok += good
            bad += not good
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print(f"done: {ok} saved, {bad} failed")
    return bad


# ---------------- mj7_felix ----------------
def cdn(url: str) -> str:
    """The signed CDN address the Hub redirects to: range reads there are ~2x faster and not rate-limited."""
    r = SESSION.head(url, allow_redirects=False, timeout=60)
    return r.headers.get("location") or url


def _tar_headers(part: int):
    hub = HF.format(repo=FELIX, path=f"data/shard-{part:05d}.tar")
    url = [cdn(hub)]

    def read(a, b):  # a signed address expires: fetch a fresh one when reads start failing
        try:
            return get(url[0], (a, b), tries=2)
        except Exception:
            url[0] = cdn(hub)
            return get(url[0], (a, b))

    off, out = 0, []
    while True:
        h = read(off, off + 511)
        if len(h) < 512 or h[:1] == b"\0":
            print(f"  part {part}: {len(out)} members", flush=True)
            return out
        name = h[:100].split(b"\0")[0].decode()
        size = int(h[124:136].split(b"\0")[0].strip() or b"0", 8)
        if h[156:157] == b"L":  # GNU long name: the name is the data, the real header follows
            name = read(off + 512, off + 512 + size - 1).split(b"\0")[0].decode()
            off += 512 + (size + 511) // 512 * 512
            h = read(off, off + 511)
            size = int(h[124:136].split(b"\0")[0].strip() or b"0", 8)
        out.append((name, part, off + 512, size))
        off += 512 + (size + 511) // 512 * 512


def felix_index() -> list:
    """name, part, data offset, size of every tar member (built once, ~15 min of 512-byte requests)."""
    path = META / "felix_tar_index.csv"
    if not path.exists():
        rows = []
        with ThreadPoolExecutor(22) as ex:
            for r in ex.map(_tar_headers, range(44)):
                rows += r
                print(f"  indexed {len(rows)} members", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([("name", "part", "offset", "size")] + rows)
    with open(path, newline="") as f:
        return [(r["name"], int(r["part"]), int(r["offset"]), int(r["size"])) for r in csv.DictReader(f)]


def mj7_felix():
    import pandas as pd
    meta = META / "felix_metadata.parquet"
    if not meta.exists():
        save(meta, get(HF.format(repo=FELIX, path="metadata.parquet")))
    m = pd.read_parquet(meta)
    v7 = m[m.model_version.astype(str) == "7"]
    want = {r.image_id: r for r in v7.itertuples()}
    print(f"mj7_felix: {len(want)} Midjourney 7 images")
    jobs = []
    for name, part, off, size in felix_index():
        stem, ext = name.rsplit(".", 1)
        if stem in want and ext.lower() in ("png", "jpg", "jpeg", "webp"):
            r = want[stem]
            url = HF.format(repo=FELIX, path=f"data/shard-{part:05d}.tar")
            jobs.append((dest("midjourney-7", name), size,
                         lambda u=url, a=off, s=size, h=r.sha256: (get(cdn(u), (a, a + s - 1)), h)))
    print(f"found {len(jobs)} of {len(want)} in the tars")
    return run_jobs(jobs)


# ---------------- HF file sets ----------------
def siblings(repo: str):
    j = SESSION.get(f"https://huggingface.co/api/datasets/{repo}?blobs=true", timeout=120).json()
    return {s["rfilename"]: s for s in j["siblings"]}


def file_job(repo, folder, s):
    sha = (s.get("lfs") or {}).get("sha256")
    url = HF.format(repo=repo, path=s["rfilename"])
    return (dest(folder, Path(s["rfilename"]).name), s.get("size"), lambda: (get(url), sha))


def flux2_fredy():
    repo = "FredyRivera-dev/Flux2-Image"
    files = siblings(repo)
    by_name = {Path(p).name: s for p, s in files.items() if p.startswith("images_")}
    rows = list(csv.DictReader(io.StringIO(get(HF.format(repo=repo, path="data.csv")).decode("utf-8"))))
    rows = [r for r in rows if r.get("image_1") in by_name]
    rows.sort(key=lambda r: hashlib.md5(r["prompt"].encode()).hexdigest())  # a fixed, prompt-independent pick
    n = int(os.environ.get("FLUX2_FREDY_N", "4000"))
    print(f"flux2_fredy: {len(rows)} prompts, taking {min(n, len(rows))} (one image each)")
    return run_jobs([file_job(repo, "flux.2-unstated", by_name[r["image_1"]]) for r in rows[:n]])


def flux2_stock():
    repo = "agentlans/FLUX.2-klein-4B-stock-photos"
    files = [s for p, s in siblings(repo).items() if p.startswith("data/") and p.lower().endswith((".jpg", ".png", ".webp"))]
    print(f"flux2_stock: {len(files)} images")
    return run_jobs([file_job(repo, "flux.2-klein-4b-stock", s) for s in files])


# ---------------- stage 5: real photos (parquet shards) ----------------
# Against false alarms on real close-ups (DOCCI: centered pets, signs, single objects were called AI). Written
# into data/raw/openfake/train/real_<set>/ (balanced against that source's fakes, like its LAION / Pexels reals);
# HOLDOUT_PCT % go to data/raw/real_test/test/real_<set>/ (test only). Files are named by a hash of their bytes,
# so the same photo asked about in several rows is saved once. All are JPEG as stored (q ~94-96, like the reals
# already in training), never re-encoded.
REAL_SETS = {
    "real_pets": ("timm/oxford-iiit-pet", ("data/train-", "data/test-")),      # CC-BY-SA-4.0, pet close-ups
    "real_vizwiz": ("lmms-lab/VizWiz-VQA", ("data/val-", "data/test-")),      # CC-BY-4.0, phone photos of objects
    "real_textvqa": ("lmms-lab/textvqa", ("data/train-",)),                   # CC-BY, Open Images photos with text
}


def real_dest(folder: str, fname: str) -> Path:
    if held_out(fname):
        return RAW / "real_test" / "test" / folder / fname
    return RAW / "openfake" / "train" / folder / fname


def real_set(folder: str):
    import pyarrow.parquet as pq
    from PIL import Image

    from src.download_data import fast_download

    repo, prefixes = REAL_SETS[folder]
    sib = siblings(repo)
    files = sorted(p for p in sib if p.endswith(".parquet") and p.startswith(prefixes))
    print(f"{folder}: {len(files)} parquet files from {repo}")
    tmp = Path(os.environ.get("DOWNLOAD_TMP", "data/_tmp")) / "real_sets"
    saved = 0
    for fn in files:
        mark = META / "real_sets" / (repo.replace("/", "__") + "__" + Path(fn).name + ".done")
        if mark.exists():
            continue
        local = fast_download(repo, fn, tmp / Path(fn).name, (sib[fn].get("lfs") or {}).get("sha256"))
        n_new = n_rows = 0
        pf = pq.ParquetFile(local)
        for i in range(pf.num_row_groups):
            for d in pf.read_row_group(i, columns=["image"]).column("image").to_pylist():
                n_rows += 1
                b = d.get("bytes") if isinstance(d, dict) else d
                if not b:
                    continue
                try:
                    fmt = Image.open(io.BytesIO(b)).format
                except Exception:
                    continue
                ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(fmt)
                if not ext:
                    continue
                path = real_dest(folder, f"{folder}_{hashlib.sha1(b).hexdigest()[:16]}.{ext}")
                if not path.exists():
                    save(path, b)
                    n_new += 1
        del pf
        local.unlink()
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text("done")
        saved += n_new
        print(f"  {fn}: {n_rows} rows, {n_new} new images", flush=True)
    print(f"done: {saved} saved")
    return 0


# Stage 6: recent phone photos (computational photography: night modes, digital zoom, portrait blur), the real
# photos the app flags most after DOCCI (probe 2026-12-13: 6.2 % at sensitive vs 0.5 % for camera photos).
# Wikimedia Commons "Taken with <phone>" categories; free licenses only; many photographers (capped per
# category and overall). Commons asks clients to fetch its standard thumbnail sizes, not originals (originals
# gave HTTP 429), so each photo is its 1920-px thumbnail (Wikimedia's JPEG, q ~87), one request at a time.
# The held-out part is chosen by **uploader**, not by file, so real_test/test/real_phone measures photos by
# people the model never saw. Attribution (title, author, license) in data/raw/_meta/commons_phones.csv.
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_UA = "ai-image-detector-research/0.1 (non-commercial research script)"
PHONE_CATS = [
    *(f"Google Pixel {m}" for m in ("4a", "4a (5G)", "5", "5a", "6", "6 Pro", "6a", "7", "7 Pro", "7a", "8",
                                    "8 Pro", "8a", "9", "9 Pro", "9 Pro XL", "9a", "10", "10 Pro", "10 Pro XL")),
    *(f"Samsung Galaxy {m}" for m in ("S20 FE 5G", "S21 5G", "S21 Ultra 5G", "S21 FE 5G", "S22 5G",
                                      "S22 Ultra 5G", "S23", "S23 Ultra", "S24", "S24 Ultra", "S25 Ultra",
                                      "S26 Ultra", "A51", "A53 5G", "A54 5G", "A55 5G", "A57 5G")),
    *(f"iPhone {m}" for m in ("11 Pro Max", "12 Pro", "XS Max", "15 Pro Max (main camera)")),
    "Xiaomi Redmi K40", "Xiaomi Poco X3 Pro", "Xiaomi Mi A3", "Xiaomi Redmi 10A", "OnePlus Nord",
]
PHONES_N = int(os.environ.get("PHONES_N", "400"))          # photos per category
FREE_LICENSES = ("cc0", "cc by", "cc-by", "public domain", "pd")


def _commons(**params):
    """One Commons API call. Pauses after each answer and backs off on errors (HTTP 429 "too many requests":
    at least its retry-after, else 30 s doubling up to 10 min), so a 6-hour run stays within the rate limits."""
    params["format"] = "json"
    for t in range(10):
        try:
            r = COMMONS_SESSION.get(COMMONS_API, params=params, timeout=60)
            if r.status_code == 200:
                time.sleep(API_PAUSE)
                return r.json()
            wait = int(r.headers.get("retry-after", 0) or 0)
        except (requests.RequestException, ValueError):
            wait = 0
        time.sleep(max(wait, min(30 * 2 ** t, 600)))
    raise RuntimeError("Commons API failed")


API_PAUSE = 1.0                                   # seconds after each Commons API call


COMMONS_SESSION = requests.Session()
COMMONS_SESSION.headers["User-Agent"] = COMMONS_UA


def phone_pick(infos, per_cat, user_count, per_user_cat=15, per_user_all=60):
    """Choose up to per_cat (title, info) pairs: free-licensed JPEGs >= 2000 px (so the 1920-px thumbnail is a
    real downscale), in a fixed order (hash of the title), at most per_user_cat per uploader in this category and
    per_user_all overall (user_count is updated)."""
    out, here = [], {}
    for title in sorted(infos, key=lambda t: hashlib.md5(t.encode()).hexdigest()):
        ii = infos[title]
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "").lower()
        u = ii.get("user", "")
        if (ii.get("mime") != "image/jpeg" or not lic.startswith(FREE_LICENSES) or not ii.get("thumburl")
                or max(ii.get("width", 0), ii.get("height", 0)) < 2000
                or here.get(u, 0) >= per_user_cat or user_count.get(u, 0) >= per_user_all):
            continue
        here[u] = here.get(u, 0) + 1
        user_count[u] = user_count.get(u, 0) + 1
        out.append((title, ii))
        if len(out) >= per_cat:
            break
    return out


def phone_dest(title: str, user: str) -> Path:
    fname = f"real_phone_{hashlib.md5(title.encode()).hexdigest()[:16]}.jpg"
    if held_out("user:" + user):
        return RAW / "real_test" / "test" / "real_phone" / fname
    return RAW / "openfake" / "train" / "real_phone" / fname


def phones():
    meta_path = META / "commons_phones.csv"
    rows = {}
    if meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as f:
            rows = {r["title"]: r for r in csv.DictReader(f)}
    user_count = {}
    for r in rows.values():
        user_count[r["user"]] = user_count.get(r["user"], 0) + 1
    failed = 0
    for cat in PHONE_CATS:
        mark = META / "commons_phones" / (hashlib.md5(cat.encode()).hexdigest()[:12] + ".done")
        if mark.exists():
            continue
        try:
            n_ok, n_picked, n_titles = _phone_cat(cat, rows, user_count, meta_path)
        except (RuntimeError, requests.RequestException) as e:   # Commons down for a while: skip, a rerun retries
            print(f"{cat}: skipped ({e})", flush=True)
            failed += 1
            continue
        failed += n_picked - n_ok
        if n_ok == n_picked:                     # else a rerun tries the missing ones again
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text("done")
        print(f"{cat}: {n_titles} candidates, {n_ok} saved, {len(rows)} in all, "
              f"{len(user_count)} uploaders", flush=True)
    print(f"done: {len(rows)} photos, {failed} failed")
    return failed


def _phone_cat(cat, rows, user_count, meta_path):
    """One category: list it, pick, download; rows / user_count are updated. Returns (saved, picked, candidates)."""
    titles, cont = [], {}
    while len(titles) < 3000:
        d = _commons(action="query", list="categorymembers", cmtitle=f"Category:Taken with {cat}",
                     cmtype="file", cmlimit=500, **cont)
        titles += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            break
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}
    titles = [t for t in sorted(titles, key=lambda t: hashlib.md5(t.encode()).hexdigest()) if t not in rows]
    infos = {}
    for i in range(0, min(len(titles), PHONES_N * 4), 50):
        d = _commons(action="query", prop="imageinfo", titles="|".join(titles[i:i + 50]),
                     iiprop="url|size|mime|user|extmetadata", iiurlwidth=1920,
                     iiextmetadatafilter="LicenseShortName|Artist")
        for p in d.get("query", {}).get("pages", {}).values():
            if p.get("imageinfo"):
                infos[p["title"]] = p["imageinfo"][0]
    have = sum(r["category"] == cat for r in rows.values())
    picked = phone_pick(infos, max(PHONES_N - have, 0), user_count)
    n_ok = 0
    for title, ii in picked:
        path = phone_dest(title, ii.get("user", ""))
        if not path.exists():
            r = None
            for t in range(4):
                try:
                    r = COMMONS_SESSION.get(ii["thumburl"], timeout=120)
                except requests.RequestException:
                    r = None
                if r is not None and r.status_code == 200:
                    break
                wait = int(r.headers.get("retry-after", 0) or 0) if r is not None else 0
                time.sleep(max(wait, 10 * (t + 1)))
            if r is None or r.status_code != 200 or not save(path, r.content):
                continue
            time.sleep(1.0)                  # one request at a time, about one per second
        artist = ii.get("extmetadata", {}).get("Artist", {}).get("value", "")
        rows[title] = {"title": title, "user": ii.get("user", ""), "category": cat,
                       "license": ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", ""),
                       "artist": artist[:200], "url": ii.get("descriptionurl", ""), "path": path.as_posix()}
        n_ok += 1
    META.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["title", "user", "category", "license", "artist", "url", "path"])
        w.writeheader()
        w.writerows(rows.values())
    return n_ok, len(picked), len(titles)


SETS = {"mj7_felix": mj7_felix, "flux2_fredy": flux2_fredy, "flux2_stock": flux2_stock, "real_phone": phones,
        **{k: (lambda k=k: real_set(k)) for k in REAL_SETS}}

if __name__ == "__main__":
    names = sys.argv[1:] or ["mj7_felix", "flux2_fredy", "flux2_stock"]
    unknown = [n for n in names if n not in SETS]
    if unknown:
        sys.exit(f"unknown set(s) {unknown}; choose from {list(SETS)}")
    failed = sum(SETS[n]() for n in names)
    sys.exit(1 if failed else 0)
