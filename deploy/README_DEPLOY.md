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
- `MODEL_URL` / `CALIB_URL` fetch only `best.pt` and `best.calib.json`; mount the folder for the other files.

## Docker (CPU)
    docker build -t ai-image-detector .
    docker run -p 8501:8501 -v ./checkpoints:/app/checkpoints:ro \
        -e CHECKPOINT=/app/checkpoints/v2/best.pt ai-image-detector
Open http://localhost:8501 (API on 8000 inside; add `-p 8000:8000` and `-e MODE=api` for API only).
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
2. Create a Space, SDK **Docker**. Clone it, copy in `api app src configs deploy requirements.txt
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
   The default `MODE=all` runs the API on 127.0.0.1:8000 and Streamlit on 7860.
5. Commit and push to the Space yourself. Free CPU Spaces work but analysis takes a few seconds.

A public Space should state non-commercial / research use (OpenFake and Tiny-GenImage are NC licenses).
