# AI vs Real Image Detector

Give it an image and it tells you:

- **Real or AI-generated**, with the probability that it is AI-generated.
- **Which generator** probably made it (8 classes, table below).
- **Why**, in three ways: a **Grad-CAM** heatmap of the regions that drove the AI score, the image's **frequency (FFT) spectrum** (AI images often show grid or star patterns there), and a **metadata check** (camera EXIF, software tag, AI-tool hints in EXIF or PNG text, C2PA Content Credentials marker).

It is trained to keep working on images that were **JPEG-compressed, resized or blurred**, as happens on social media.

| Generator class | Covers |
|---|---|
| `real` | real photos |
| `stable_diffusion` | Stable Diffusion 1.x, 2.x, XL, 3.5, Wukong and community fine-tunes (Juggernaut, RealVis, Pony, ...) |
| `midjourney` | Midjourney |
| `openai` | DALL·E and GPT-Image |
| `gan` | GANs (e.g. BigGAN) |
| `other_diffusion` | everything else: ADM, GLIDE, VQDM, Ideogram, Recraft, HiDream, Qwen-Image, Seedream, Grok, video models, ... |
| `google` | Imagen and Nano Banana (Gemini) |
| `flux` | FLUX.1, FLUX1.1 Pro, FLUX.2 and fine-tunes |

**Stack:** Python 3.13 · PyTorch · timm (CLIP ViT-B/16) · OpenCV · pytorch-grad-cam · FastAPI · Streamlit

> **No trained weights are included.** A checkpoint is 343 MB, over GitHub's 100 MB file limit. The steps below download the data and train the model.

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

RTX 50-series GPUs need the CUDA 12.8 PyTorch build shown above. Developed on Windows 11 with Python 3.13, PyTorch 2.11 and an 8 GB RTX 5060 Laptop GPU. Run every command from the repository root.

## 2. Get the data

```bash
python -m src.download_data cifake genimage artifact kaggle                        # stage-1 data, 14 GB
python -m src.download_data openfake openfake_more openfake_test openfake_reddit   # added for stage 2, 175 GB
```

Without dataset names, `python -m src.download_data` downloads all of them (about 190 GB). Images are stored as downloaded, so they take about the same space on disk, plus about 6 GB of temporary space per shard being downloaded.

| Name | Hugging Face dataset | Part used | Download | Images | Labels | Used for |
|---|---|---|---|---|---|---|
| `cifake` | `dragonintelligence/CIFAKE-image-dataset` | all | 0.1 GB | 120k (32×32 px) | real vs Stable Diffusion 1.4 | train, test |
| `genimage` | `TheKernel01/Tiny-GenImage` | all | 8.4 GB | 35k | real + ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM, Wukong | train, val |
| `artifact` | `mvkvc/artifact-100k` (ArtiFact subset) | all | 1.3 GB | 100k | real / AI (generator unknown) | train, test |
| `kaggle` | `Ransaka/ai-vs-human-generated-dataset` | labelled train split | 4.6 GB | 80k | real / AI (generator unknown) | train |
| `openfake` | `ComplexDataLab/OpenFake` | `core/train`, 20 of 608 shards | 114 GB | ~80k | real (LAION, Pexels) + 70+ modern generators by name | train |
| `openfake_more` | `ComplexDataLab/OpenFake` | `core/train`, 8 more shards (no overlap with the 20) | 46 GB | ~30k | same as `openfake`, saved into its folder | train |
| `openfake_test` | `ComplexDataLab/OpenFake` | `core/test`, 2 of 13 shards | 10 GB | ~14k | **held-out generators** (none of them in train); real from DOCCI, ImageNet | test only |
| `openfake_reddit` | `ComplexDataLab/OpenFake` | `reddit/test`, 1 of 5 shards | 5 GB | ~7k | **in the wild** from Reddit: real / AI (generator unknown) | test only |
| `own_test` | your own images (below) | | | | | test only |

How the downloader works:
- Each image's bytes are saved exactly as stored, never re-encoded, so compression traces are kept. Files go to `data/raw/<name>/<split>/<folder>/<shard>_<n>.<ext>`, where `<folder>` is `real`, `real_<source>`, `fake` or the generator's name.
- **Resumable:** a finished parquet shard gets a marker in `data/raw/<name>/.done/`. After an interruption, rerun the same command and it carries on. A shard left half-done by a stopped process is extracted again under the same file names, so nothing is duplicated.
- Each shard is fetched with `DOWNLOAD_PARTS` (default 8) parallel connections and checked against its SHA-256 from the Hub. If that fails, the downloader falls back to a plain Hugging Face download. Shards are stored in `data/_tmp/` (change it with `DOWNLOAD_TMP`) and deleted after extraction.
- Several processes can fill the same dataset at once, because each one claims a shard before starting it. `--from-end` makes a second process start from the end of the list.
- OpenFake shards are picked evenly over the sorted shard list, which is deterministic. The shards are shuffled, so a subset is a fair mix of real photos and generators.
- Optional: set `HF_TOKEN` for higher Hugging Face rate limits.

**Licenses.** According to their Hugging Face dataset cards, OpenFake is **CC-BY-NC-4.0** and Tiny-GenImage is **CC-BY-NC-SA-4.0**. The CIFAKE, ArtiFact and Kaggle mirrors declare no license, so check their original sources. A model trained on this data inherits the **non-commercial** terms: use it for research and education only.

### Your own test set

The honest test is fresh images the model has never seen. Put them in `data/raw/own_test/<folder>/`. They are always test-only.

```
data/raw/own_test/
  real/         your own photos  (a real-photo folder must be named real or real_<anything>)
  dalle/        -> openai          gpt-image/  -> openai
  midjourney/                      sdxl/       -> stable_diffusion
  flux/                            imagen/     -> google
  fake/         AI images of unknown origin (scored as real vs AI only)
```

Folder names are mapped to classes by the rules in `src/labels.py`. An unrecognised name counts as `other_diffusion`, which is an AI class, so a folder called `phone_photos` would be labelled AI. Check `data/generator_mapping.csv` after building the manifest.

## 3. Train

Training runs in two stages. Stage 1 uses the four classic datasets. Stage 2 starts from the stage-1 model and adds OpenFake.

```bash
# Stage 1: CIFAKE, GenImage, ArtiFact, Kaggle (8 epochs)
python -m src.build_manifest configs/stage1.yaml    # -> data/manifest_stage1.csv
python -m src.train configs/stage1.yaml             # -> checkpoints/best.pt, checkpoints/last.pt

# Stage 2: all datasets including OpenFake (6 epochs), starting from the stage-1 model
python -m src.build_manifest                        # -> data/manifest.csv
python -m src.train configs/config.yaml --init-from checkpoints/best.pt   # -> checkpoints/v2/best.pt, checkpoints/v2/last.pt

# After an interruption: continue after the last finished epoch
python -m src.train configs/config.yaml --resume
```

- `build_manifest` scans the dataset folders listed in the config into one CSV (`path, binary, generator, source, split`). It prints counts per source and split, and writes a folder → class table, `generator_mapping.csv`, next to the CSV.
- `--init-from` starts a new run (fresh optimizer and learning-rate schedule) from a trained model. If that checkpoint has fewer generator classes, the generator head grows and the new classes start fresh. The first stage-1 model had 6 classes, with `dalle` where `openai` is now and no `google` or `flux`.
- `--resume` loads the config's `last_checkpoint`: model, optimizer, LR schedule and fp16 scaler, saved after every epoch. If that file is missing, it starts from the best checkpoint's weights, fast-forwards the LR schedule and warms up again for 200 steps.
- The best checkpoint is the one with the highest validation AUC + 0.5 × generator accuracy.
- Quick check of the whole pipeline: `python -m src.train configs/smoke.yaml` (one 60-step epoch → `checkpoints/smoke.pt`).

### Unattended stage 2

```bash
python -m src.pipeline
```

1. Waits while any `src.train` or `src.download_data` process is running.
2. Finishes the `openfake`, `openfake_more`, `openfake_test` and `openfake_reddit` downloads (up to 3 tries).
3. Rebuilds `data/manifest.csv` and checks the OpenFake labels against the folder names.
4. Trains stage 2: `--resume` if `checkpoints/v2/last.pt` exists, otherwise `--init-from checkpoints/best.pt`.
5. Evaluates the result into `reports/`.

Every step is resumable, so after a restart you just run it again. Logs: `reports/pipeline.log`, `reports/download_pipeline.log`, `reports/train_v2.log` (progress bar in `train_v2.err.log`) and `reports/eval_v2.log`.

## 4. Evaluate

```bash
python -m src.evaluate                                                          # configs/config.yaml and its checkpoint, checkpoints/v2/best.pt
python -m src.evaluate configs/config.yaml checkpoints/best.pt                  # another checkpoint
python -m src.evaluate configs/stage1.yaml checkpoints/best.pt reports/stage1   # 3rd argument: output folder (default reports/)
```

The evaluation uses every `test` row of the config's manifest: CIFAKE and ArtiFact test, OpenFake test and Reddit, and your `own_test`, with at most 5,000 images per source. Images are judged as they are, without MatchJpeg. Outputs:

| File | Contents |
|---|---|
| `robustness.csv` | accuracy, AUC and generator accuracy for each test source × condition: clean, JPEG q90 / q70 / q50, downscale ×0.5 / ×0.25 and back, blur radius 1.0, downscale ×0.5 + JPEG q70 |
| `per_generator.csv` | clean images: share flagged as AI for each source folder, i.e. each generator or real-photo source (want ~1 for AI, ~0 for real) |
| `generator_confusion.csv` | generator confusion matrix (rows = true class) on clean test images whose generator is known |

## 5. Run the app

In two terminals:

```bash
uvicorn api.main:app                  # API: http://127.0.0.1:8000  (interactive docs at /docs)
streamlit run app/streamlit_app.py    # UI:  http://localhost:8501
```

- **Which model:** the `CHECKPOINT` environment variable if it is set. Otherwise `train.checkpoint` from `configs/config.yaml` (`checkpoints/v2/best.pt`) if that file exists, otherwise `checkpoints/best.pt`. Class names come from the checkpoint.
- **UI → API:** the UI sends images to `API_URL` (default `http://127.0.0.1:8000`) and accepts JPG, PNG and WebP. Streamlit listens on all network interfaces by default; add `--server.address 127.0.0.1` to keep it on your machine.
- **API:** `GET /health` returns `{"ok": true, "device": "cuda"}`. `POST /analyze` takes the image in the multipart field `file` (max 25 MB). It returns `verdict`, `prob_ai`, `likely_generator` (null for real images), `generator_probs` and `metadata`, plus `gradcam_png` and `spectrum_png` as base64 PNGs. Errors: 413 for files over 25 MB, 400 if the file is not a readable image.
  ```bash
  curl -F "file=@photo.jpg" http://127.0.0.1:8000/analyze     # Windows PowerShell: curl.exe
  ```
- The model judges the central square of the image: the short side is resized to 224 px, then the center is cropped. The Grad-CAM heatmap is drawn over that same square. The spectrum is computed on a 512 × 512 crop from the center of the image at its own resolution, because resizing would hide the fine periodic traces generators leave. Metadata is only a hint, because it is easy to strip or fake.
- **Speed** (RTX 5060 Laptop GPU, fp16): the model itself takes 10–15 ms. A whole `/analyze` call (decoding once, model, Grad-CAM, spectrum, PNG encoding) takes 0.15–0.4 s for typical images and about 0.5–1 s for a 50-megapixel photo. The API runs one warm-up pass when it starts, so the first request is as fast as the rest. It uses under 2 GB of GPU memory.

## How it works

- **Model:** CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai` from timm), fine-tuned end to end, with two linear heads: real vs AI (one logit) and generator (softmax over the classes).
- **Training:** AdamW (learning rate 1e-5 for the backbone and 1e-3 for the heads, weight decay 0.05), a 500-step warm-up followed by cosine decay, fp16 mixed precision, gradient clipping at 1.0. Loss = BCE (real vs AI) + 0.5 × cross-entropy (generator, label smoothing 0.05). Batch 32, with 4,000 sampled steps per epoch. Training fits in an 8 GB GPU (about 4 GB used). A stage-1 epoch takes about 15 min on an RTX 5060 Laptop GPU.

### Data-quality measures

- **No file-format shortcut (`MatchJpeg`).** In GenImage every real photo is a JPEG and every AI image is a PNG. In OpenFake most real photos are JPEG and most AI images are PNG or WebP. A model could learn "JPEG traces = real" instead of what AI images look like. So during training, PNG, WebP and BMP images from those sources are JPEG-compressed at a quality drawn from the same source's real photos, estimated from their quantization tables. Training draws a random quality per sample; validation uses a fixed one per file. The switch is `train.match_png_jpeg`.
- **Robustness augmentation.** With probability 0.7 (`train.robust_aug_prob`), a training image gets 1–3 of: JPEG at quality 30–95, downscaling to 25–90 % and back, Gaussian blur with radius 0.1–1.5. Then it gets a random resized crop to 224 px and a horizontal flip.
- **Balanced sampling.** Each source gets a fixed share of the batches (`data.source_weights`): CIFAKE 0.3 because its images are 32×32 px, OpenFake 2.0 for its modern generators, and 1.0 for the rest. Within each source, real and AI images are balanced.
- **Fast decoding of huge photos.** JPEGs whose short side is at least 2048 px are decoded at 1/2 to 1/8 scale with JPEG DCT scaling, which keeps the short side at 1024 px or more. OpenFake's Pexels photos reach 50 MP. Training, evaluation and the app share this decoder (`open_rgb` in `src/data.py`), so they all see the same pixels.
- **Labels.** AI images whose generator is unknown (ArtiFact, Kaggle) train only the real-vs-AI head. Sources without a validation split get a fixed 5 % of their training images, chosen by a hash of the file path.

## Windows notes

- `src/download_data.py` sets `HF_HUB_DISABLE_XET=1`. The hf-xet downloader crashed on Windows with OS error 1450 ("insufficient system resources") and then hung, so plain HTTP is used instead.
- If a stuck download keeps a file locked in `data/_tmp`, use another temp folder: `$env:DOWNLOAD_TMP = "data/_tmp2"`.
- Start long jobs with `Start-Process` so they keep running after you close the terminal or IDE:
  ```powershell
  New-Item -ItemType Directory -Force reports | Out-Null
  $env:PYTHONUNBUFFERED = "1"; $env:TQDM_MININTERVAL = "30"   # unbuffered logs, progress bar every 30 s
  Start-Process .venv\Scripts\python.exe -ArgumentList "-u", "-m", "src.pipeline" -WorkingDirectory $PWD `
    -WindowStyle Hidden -RedirectStandardOutput reports\pipeline.out.log -RedirectStandardError reports\pipeline.err.log
  ```
  The same works for `-m src.train ...` and `-m src.download_data ...`. To stop a job, end its `python.exe` in Task Manager. To continue, rerun the pipeline or the download, or rerun training with `--resume`.
- Antivirus can lock a freshly written checkpoint for a moment. Saving retries for up to a minute. If the file stays locked, the new checkpoint is kept as `<name>.pt.tmp` and training continues.
- `src/pipeline.py`, and the check in `src/download_data.py` for shards claimed by a stopped process, use Windows tools (PowerShell, `tasklist`).

## Results

Results will be added after the stage-2 evaluation.

## Project layout

```
configs/config.yaml     stage 2: all datasets, 8 classes -> checkpoints/v2/
configs/stage1.yaml     stage 1: CIFAKE, GenImage, ArtiFact, Kaggle -> checkpoints/best.pt
configs/smoke.yaml      one short epoch to check the pipeline
src/download_data.py    download the datasets from Hugging Face and extract the images (resumable)
src/labels.py           generator classes and folder-name -> class rules
src/build_manifest.py   scan data/raw/ into one CSV manifest
src/data.py             dataset, image decoding (open_rgb), balanced sampler
src/augment.py          robustness corruptions, MatchJpeg, test conditions
src/model.py            CLIP ViT backbone + two heads, checkpoint loading
src/train.py            training (--init-from, --resume)
src/evaluate.py         robustness, per-generator and confusion reports
src/pipeline.py         unattended stage 2: downloads -> manifest -> training -> evaluation
src/predictor.py        inference, Grad-CAM, FFT spectrum, metadata check
api/main.py             FastAPI backend
app/streamlit_app.py    Streamlit UI
```

`data/`, `checkpoints/` and `reports/` are created locally and are not tracked by git.
