# Deploying the detector

The model weights (`best.pt`, ~340 MB) are not in git and never go into an image. Supply them by
mounting a folder or by `MODEL_URL`. Weights are loaded with `torch.load(weights_only=False)`, so
only use a checkpoint you trained or trust. Put `best.calib.json` beside `best.pt` if you have one.
The default path is `/app/checkpoints/v2/best.pt`, i.e. `checkpoints/v2/best.pt` in the mounted folder,
which is where training saves the model (`checkpoints/best.pt` is the older stage-1 model). Set
`CHECKPOINT` to use another file.

## Optional files and settings
- **Whole-image scan + AI map** need a `best.calib.json` with a `"scan"` section (`python -m src.calibrate ... --scan`).
  `SCAN=auto` (default) scans when there is a GPU; on a CPU it takes ~1 s per image instead of ~0.15 s, so it is
  off unless you set `SCAN=on` (or a request asks `scan=true`).
- **Second expert:** if `best.calib.json` has an `"expert"` section with `"use": true`, mount its checkpoint at the
  path it names, relative to `/app` (normally `checkpoints/expert/best.pt`, i.e. inside the mounted folder).
  Without the file the API logs a warning and runs without it.
- **Teach-a-generator fingerprints:** `best.refs.npz` beside `best.pt` (stricter cutoffs), and one folder of
  example images per generator in `/app/data/custom_generators/<name>/` (compose mounts `./data/custom_generators`).
- **Corrections** (`POST /feedback`) are written to `/app/data/raw/feedback/train/`. Compose mounts
  `./data/raw/feedback` there, so they survive the container. On Linux the host folder must be writable by the
  container's user (uid 1001): `mkdir -p data/raw/feedback && sudo chown 1001 data/raw/feedback`. If it is not
  writable, `/feedback` answers 503 and everything else works.
- **C2PA verification:** the images download the C2PA trust list at build time (`python -m src.provenance
  update-trust`). If the build had no network, signatures are still checked, but no signer counts as trusted;
  run the command in the container or set `C2PA_TRUST_DIR` to a mounted folder with the two `.pem` files.
- `MODEL_URL` / `CALIB_URL` fetch only `best.pt` and `best.calib.json`; mount the folder for the other files,
  or fetch several with `MODEL_BASE_URL` + `MODEL_FILES` (next item).
- **No `checkpoints/` folder yet?** `python -m src.weights get` in the repo downloads the trained ensemble into it; then mount it.
- **Ensemble** (stage 2 + stage 6 + DINOv3 averaged, the default when running from the repo, see the main README): set
  `CHECKPOINT=/app/checkpoints/ensemble/v2v6dino.ens.json`. With a mounted `checkpoints/` folder that is all. Without
  one, upload the files to a model repo in the same layout as `checkpoints/` and set
  `MODEL_BASE_URL=https://huggingface.co/<user>/<model-repo>/resolve/main` and
  `MODEL_FILES="ensemble/v2v6dino.ens.json ensemble/v2v6dino.ens.calib.json ensemble/v2v6dino.ens.refs.npz v2/best.pt=<sha256> v6/best.pt=<sha256> dinov3/best.pt=<sha256>"`
  (paths relative to the folder, each optionally `=<sha256>`; saved under `/app/checkpoints/`, only if missing).
  The spec names its members as `checkpoints/v2/best.pt` etc., relative to `/app`, so that layout matters; the
  start script stops with the list of missing members otherwise. Same rules as `MODEL_URL`: https only,
  size limits, the token is never sent to another host. It runs all three models, so roughly three times the
  model time; the 2-model `ensemble/v2v3.ens.json` (without `dinov3/best.pt`) is lighter.

## Which interface
- **The website** (`web/index.html`, the main UI): served by the API itself at `/`. Use `MODE=api` and open the
  API's port, e.g. `-e MODE=api -p 8000:8000` → http://localhost:8000/. One process, one port.
- **The Streamlit UI** (older): `MODE=all` (default; Streamlit on `APP_PORT`, the API inside on 127.0.0.1) or
  `MODE=app` with a separate API.
- The API refuses POST requests whose `Origin` is another website (see the main README). Its own website is
  same-origin, so this needs nothing. Behind a proxy that rewrites the `Host` header, list the public address in
  `ALLOWED_ORIGINS` (e.g. `ALLOWED_ORIGINS=https://<user>-<space>.hf.space`) if the website shows 403 errors.

## Docker (CPU)
    docker build -t ai-image-detector .
    docker run -p 8501:8501 -v ./checkpoints:/app/checkpoints:ro \
        -e CHECKPOINT=/app/checkpoints/v2/best.pt ai-image-detector
Open http://localhost:8501 (Streamlit; API on 8000 inside). For the website instead: `-e MODE=api -p 8000:8000`
and open http://localhost:8000/.
No internet is needed at start: the model is built with `pretrained=False` and filled from your file.

Download instead of mounting (the folder must be writable, so no `:ro`):
    -e MODEL_URL=https://huggingface.co/<user>/<model-repo>/resolve/main/best.pt
    -e MODEL_SHA256=<hex digest>  -e CALIB_URL=<https url of best.calib.json>
    -e MODEL_TOKEN=<token>   (only for a private repo)
The URL must be https; size must be 10 MB to 2 GB.

## Docker GPU
    docker build -f Dockerfile.gpu -t ai-image-detector:gpu .
    docker run --gpus all -e DEVICE=cuda -p 8501:8501 -v ./checkpoints:/app/checkpoints:ro \
        -e CHECKPOINT=/app/checkpoints/v2/best.pt ai-image-detector:gpu
Needs the NVIDIA driver and Container Toolkit on the host.

## docker compose
    docker compose up --build        # http://localhost:8501, API http://localhost:8000/health
Reads `./checkpoints/v2/best.pt` (where training saves the model) read-only. Edit `CHECKPOINT` in the file for another name.

## Hugging Face Space (Docker SDK, one port)
You do all uploads yourself; nothing here uploads anything.
1. Create a **model repo** on Hugging Face and upload `best.pt` (and `best.calib.json`) there.
   Public is simplest. For a private repo add a Space secret `MODEL_TOKEN` (read token).
2. Create a Space, SDK **Docker**. Clone it, copy in `api app web src configs deploy requirements.txt
   Dockerfile .dockerignore`. Not `data`, `checkpoints`, `reports`.
3. The Space `README.md` must start with:

        ---
        title: AI Image Detector
        emoji: 🔍
        sdk: docker
        app_port: 7860
        license: cc-by-nc-4.0
        ---
        Research / non-commercial use only. Trained partly on datasets with non-commercial licenses
        (OpenFake, Tiny-GenImage). Results are probabilistic, not proof.
4. Add Space variables: `APP_PORT=7860`, `CHECKPOINT=/app/checkpoints/v2/best.pt`,
   `MODEL_URL=https://huggingface.co/<user>/<model-repo>/resolve/main/best.pt`.
   For the ensemble instead: `CHECKPOINT=/app/checkpoints/ensemble/v2v6dino.ens.json` plus `MODEL_BASE_URL` and
   `MODEL_FILES` as in "Optional files and settings".
   **The website:** also set `MODE=api` and `API_PORT=7860`: the Space then shows the website (API on the same port).
   Otherwise the default `MODE=all` runs the API on 127.0.0.1:8000 and Streamlit on 7860.
5. Commit and push to the Space yourself. Free CPU Spaces work but analysis takes a few seconds.

A public Space should state non-commercial / research use (OpenFake and Tiny-GenImage are NC licenses).
