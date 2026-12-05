# AI vs Real Image Detector

Detects AI-generated images, guesses **which generator** made them (Stable Diffusion, Midjourney, DALL·E, GAN, other diffusion), and is trained to **survive JPEG compression, resizing and blur**. It explains its answer with a Grad-CAM heatmap, a frequency spectrum and a metadata (EXIF / C2PA) check.

**Stack:** Python · PyTorch · timm (CLIP ViT-B/16) · OpenCV · pytorch-grad-cam · FastAPI · Streamlit

## 1. Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 2. Download the datasets (~14 GB, one command)
```bash
python -m src.download_data
```
It downloads from Hugging Face and writes the original image bytes (no re-encoding) to `data/raw/<dataset>/<split>/<real|fake|generator>/`. It resumes if interrupted.

| Dataset | Hugging Face source | Images | Labels |
|---|---|---|---|
| CIFAKE | `dragonintelligence/CIFAKE-image-dataset` | 120k | real/fake (fakes = SD 1.4) |
| GenImage (Tiny) | `TheKernel01/Tiny-GenImage` | 35k | real/fake + generator (ADM, BigGAN, GLIDE, Midjourney, SD1.4, SD1.5, VQDM, Wukong) |
| ArtiFact (subset) | `mvkvc/artifact-100k` | 100k | real/fake |
| Kaggle "AI vs Human generated" | `Ransaka/ai-vs-human-generated-dataset` | 80k | real/fake |
| **Your own test set** | add by hand: `data/raw/own_test/{real,midjourney,dalle,stable_diffusion,...}/` | any | **test only** |

DALL·E has no training images in these datasets. Put fresh DALL·E images (plus Midjourney, SDXL, Flux and real phone photos) in your own test set to measure how well the model handles generators it never saw in training.

## 3. Train
```bash
python -m src.build_manifest   # scans everything into data/manifest.csv
python -m src.train            # saves checkpoints/best.pt
python -m src.evaluate         # robustness table -> reports/robustness.csv
```
Quick pipeline check (1 short epoch): `python -m src.train configs/smoke.yaml`

## 4. Run the app
```bash
uvicorn api.main:app            # terminal 1
streamlit run app/streamlit_app.py   # terminal 2
```

## Project layout
- `src/download_data.py`: downloads and extracts all four datasets
- `src/labels.py`: generator classes and folder-name mapping
- `src/build_manifest.py`: merges all datasets into one CSV
- `src/augment.py`: JPEG, resize and blur corruptions for training, plus fixed test conditions
- `src/model.py`: backbone with two heads (real/fake and generator)
- `src/train.py`: balanced sampling, mixed-precision training, best-checkpoint saving
- `src/evaluate.py`: robustness report and generator confusion matrix
- `src/predictor.py`: inference, Grad-CAM, FFT spectrum, metadata check
- `api/main.py`, `app/streamlit_app.py`: backend and UI
