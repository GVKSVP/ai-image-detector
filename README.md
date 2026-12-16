# AI vs Real Image Detector

Give it an image and it tells you:

- **Real or AI-generated**, with the probability that it is AI-generated.
- **Which generator** probably made it (8 classes, table below).
- **Where:** a **whole-image scan** looks at the center, its mirror image and a 3 × 3 grid of tiles, and the **AI map** colors each part of the picture from green (real) to red (AI), so an edited or pasted-in region stands out.
- **Why**, in several ways: a **Grad-CAM** heatmap of the regions that drove the AI score, the image's **frequency (FFT) spectrum** (AI images often show grid or star patterns there), a **metadata check** (camera EXIF, XMP / IPTC digital source type, generation parameters in PNG text, C2PA Content Credentials), and a **survival test** (is the verdict the same after JPEG 50, resizing and blur?).
- **How sure:** confidence is calibrated, scores in the unreliable middle range give **"Uncertain"**, and an AI image that matches no known generator family is called **"unknown"** generator instead of a forced guess. A strong AI declaration in the file's own metadata (C2PA / IPTC) overrides the pixels; camera EXIF never does. **C2PA Content Credentials are verified cryptographically** against the official C2PA trust list, so credentials copied onto another image are caught instead of believed. Three **alert levels** (cautious / balanced / sensitive) trade false alarms against missed AI images, with the rates measured for each.
- **Videos too:** frames spread over the clip are scored like images, combined into one verdict, and shown as an AI score over time; a video's own C2PA Content Credentials (Sora, Veo, ...) are verified the same way.
- **Learns from you:** teach it a **new generator from ~20 example images** without retraining (fingerprints), and send **corrections** ("this verdict is wrong") that the next training run learns from.

It is trained to keep working on images that were **JPEG- or WebP-compressed, resized, blurred, sharpened or noisy**, as happens on social media.

| Generator class | Covers |
|---|---|
| `real` | real photos |
| `stable_diffusion` | Stable Diffusion 1.x, 2.x, XL, 3.5, Wukong and community fine-tunes (Juggernaut, RealVis, Pony, ...) |
| `midjourney` | Midjourney |
| `openai` | DALL·E and GPT-Image |
| `gan` | GANs (e.g. BigGAN) |
| `other_diffusion` | everything else: ADM, GLIDE, VQDM, Ideogram, Recraft, HiDream, Qwen-Image, Seedream, Grok, video models, ... |
| `google` | Imagen and Nano Banana (Gemini) |
| `flux` | FLUX.1, FLUX1.1 Pro, FLUX.2 and fine-tunes, plus Flux-based models such as Chroma and Mystic |

**Stack:** Python 3.13 · PyTorch · timm (CLIP ViT-B/16) · OpenCV · pytorch-grad-cam · FastAPI · Streamlit

> **Just want to use it?** Do the setup (section 1), run `python -m src.weights get` to download the trained model (about 500 MB), then start the app (section 5). Sections 2 to 4 are only for training your own.

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

RTX 50-series GPUs need the CUDA 12.8 PyTorch build shown above. Developed on Windows 11 with Python 3.13, PyTorch 2.11 and an 8 GB RTX 5060 Laptop GPU. Run every command from the repository root.

### Get the trained model

```bash
python -m src.weights get
```

It downloads the app's model (stage 2 + stage 6 + DINOv3, with its calibration) from this repository's [GitHub release](https://github.com/GVKSVP/ai-image-detector/releases) into `checkpoints/`. Every file is checked against the size and SHA-256 in `weights.json`, and files you already have are never overwritten. `start_app.bat` does this by itself when there is no model yet.

**The weights are for research and education only, not for commercial use**, because some of the training data is (see "Licenses" in section 2). The DINOv3 member is distributed under Meta's [DINOv3 License](deploy/weights/DINOv3-LICENSE.md).

To prepare the upload files for a new release, run `python -m src.weights pack`. It writes them to `checkpoints/release/` as fp16 (half the size) and lists them in `weights.json`.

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
- **Resumable:** a finished parquet shard gets a marker in `data/raw/<name>/.done/`. After an interruption, rerun the same command and it carries on. A shard left half-done by a stopped process is extracted again under the same file names, so nothing is duplicated. Before each shard, the downloader checks that the disk has room for the shard plus its extracted images plus 10 GB. If not, it stops with a clear message instead of failing halfway through.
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

**Quick check of any folder** (no manifest needed), with the app's model:

```bash
python -m src.check_folder data/raw/own_test          # any folder; subfolders are included
```

It judges every JPEG / PNG / WebP image at the 3 alert levels and prints one line per image, the share called AI / Uncertain per subfolder, and the mistakes. Labels come from the folder names: `real` or `real_*` = real photos; `ai`, `fake`, `generated` or a class name (`midjourney`, `openai`, `flux`, ...) = AI images; anything else is listed without a label. So `own_test/real/phone/` and `own_test/ai/chatgpt/` work. One row per image goes to `<folder>/check_results.csv`. Options: a checkpoint after the folder, `--scan true|false`, `--out file.csv`.

## 3. Train

Training runs in two stages. Stage 1 uses the four classic datasets. Stage 2 starts from the stage-1 model and adds OpenFake.

```bash
# Stage 1: CIFAKE, GenImage, ArtiFact, Kaggle (8 epochs)
python -m src.build_manifest configs/stage1.yaml    # -> data/manifest_stage1.csv
python -m src.train configs/stage1.yaml             # -> checkpoints/best.pt, checkpoints/last.pt

# Stage 2: all datasets including OpenFake (8 epochs), starting from the stage-1 model
python -m src.build_manifest                        # -> data/manifest.csv
python -m src.train configs/config.yaml --init-from checkpoints/best.pt   # -> checkpoints/v2/best.pt, checkpoints/v2/last.pt

# After an interruption: continue after the last finished epoch
python -m src.train configs/config.yaml --resume
```

- `build_manifest` scans the dataset folders listed in the config into one CSV (`path, binary, generator, source, split`). It prints counts per source and split, and writes a folder → class table, `generator_mapping.csv`, next to the CSV.
- It also removes **exact duplicate files** (identical bytes, within or across datasets). The copy kept is the one in test, else val, else train, so no training image is also a test image; if copies disagree on real vs AI, all are dropped. On the data here it dropped 1,554 copies (1,336 of them CIFAKE) and found no copies with conflicting labels. Folders named `tiny-random-*` (random-weight test models in OpenFake that output pure noise) are skipped.
- `--init-from` starts a new run (fresh optimizer and learning-rate schedule) from a trained model. If that checkpoint has fewer generator classes, the generator head grows and the new classes start fresh. The first stage-1 model had 6 classes, with `dalle` where `openai` is now and no `google` or `flux`.
- `--resume` loads the config's `last_checkpoint`: model, optimizer, LR schedule and fp16 scaler, saved after every epoch. If that file is missing, it starts from the best checkpoint's weights, fast-forwards the LR schedule and warms up again for 200 steps.
- The best checkpoint is the one with the highest validation AUC + 0.5 × generator accuracy.
- Quick check of the whole pipeline: `python -m src.train configs/smoke.yaml` (one 60-step epoch → `checkpoints/smoke.pt`).

### Stage 3 and the ensemble

Stage 3 (`configs/stage3.yaml`, `python -m src.pipeline stage3`) fine-tunes the stage-2 model for 5 epochs with more data for the weakest generators (Rapidata Recraft / Ideogram / FLUX.2 / Midjourney sets, CommunityForensics' commercial generators, 6 more OpenFake shards) and a screenshot step in the training corruptions. It fixed screenshots, but it also flags about twice as many real test photos at the same alert level. Averaging the two models fixes that:

```bash
# checkpoints/ensemble/v2v3.ens.json: {"members": ["checkpoints/v2/best.pt", "checkpoints/v3/best.pt"]}
python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v3.ens.json          # -> v2v3.ens.calib.json
python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v3.ens.json --scan
python -m src.evaluate configs/stage3.yaml checkpoints/ensemble/v2v3.ens.json reports/ens
```

A `<name>.ens.json` file lists checkpoints with the same classes and input size; it loads like a checkpoint everywhere (calibration, evaluation, the app, `src.video eval`). The binary and generator logits are the members' mean; the first member supplies the Grad-CAM layer and the fingerprint features. Members may use a different input normalization: each gets the image normalized as it was trained. Every image runs through every member, so the model step takes about as many times longer as there are members.

**Third member: DINOv3.** `configs/dinov3.yaml` fine-tunes `vit_base_patch16_dinov3.lvd1689m` (same size and speed as the CLIP backbone, but pretrained without text, so its mistakes differ) on the stage-3 data for 8 epochs. Alone it is about as good as the stage-2 model; in the ensemble `checkpoints/ensemble/v2v3dino.ens.json` (`{"members": ["checkpoints/v2/best.pt", "checkpoints/v3/best.pt", "checkpoints/dinov3/best.pt"]}`) it lowers false alarms at every alert level and raises AUC on every test condition (Results).

```bash
python -m src.train configs/dinov3.yaml          # -> checkpoints/dinov3/best.pt (~3 h on an RTX 5060 Laptop)
python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v3dino.ens.json
python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v3dino.ens.json --scan
```

### Stage 4: more Midjourney 7 and FLUX.2 (tried, not adopted)

Stage 4 (`configs/stage4.yaml`) fine-tunes the stage-3 model for 3 epochs with extra images of the generators the app missed most: 800 Midjourney 7 images (`wafflefan/felix-midjourney-archive`, CC0) and about 9,000 FLUX.2 images (`FredyRivera-dev/Flux2-Image`, Apache-2.0; `agentlans/FLUX.2-klein-4B-stock-photos`, CC0). `python -m src.download_extra mj7_felix flux2_fredy flux2_stock` fetches them into the OpenFake source (so they are balanced against its real photos) and keeps 15 % of each set apart in `data/raw/weak_test/` as a test-only set. For Midjourney 7 it reads only the needed images out of the archive's 50 GB of tar files (an index of the tar headers, then range requests, each image checked against its SHA-256). `data.folder_weights` in the config samples chosen folders more often inside their source without changing the real/fake balance.

Result, as the third member set v2 + v4 + DINOv3 against the app's v2 + v3 + DINOv3 (same tests):

- held-out images of the new sets: AI caught at the balanced level 60.4 % → 75.7 %;
- but on OpenFake test's own Midjourney 7 and FLUX.2-klein-9b images, unchanged (75 % → 75 %, 80 % → 81 %): the model learned these particular sources (one Midjourney creator, the same FLUX.2 sets), not the generators in general;
- real test photos flagged 0.93 % → 0.78 %; AUC on OpenFake test +0.0015, on Reddit −0.002 (all 12 conditions);
- real videos: AUC 0.972 → 0.971, AI clips caught with ≤ 2 % of real clips flagged 81 % → 78 %.

So the app keeps v2 + v3 + DINOv3. Lesson: new data for a generator helps only if it is varied (many creators and prompts); one archive is not enough.

### Stage 5: real photos with text and phone snapshots (tried, not adopted)

The app's worst false alarms are real close-ups: on DOCCI (recent phone photos, test only) it calls 3.15 % AI at the balanced level, mostly centered single subjects, signs and big text. Stage 5 (`configs/stage5.yaml`) fine-tunes the stage-3 model for 3 epochs with about 35,000 extra real photos: pets (`timm/oxford-iiit-pet`, CC-BY-SA-4.0), phone photos of single objects (`lmms-lab/VizWiz-VQA`, CC-BY-4.0) and photos containing text (`lmms-lab/textvqa`, Open Images, CC-BY). `python -m src.download_extra real_pets real_vizwiz real_textvqa` writes them into the OpenFake source as reals and keeps 15 % apart in `data/raw/real_test/` (test only). They are drawn twice as often as the other reals (`folder_weights`).

Result, v2 + v5 + DINOv3 against the app's v2 + v3 + DINOv3 (same tests; real photos called AI at the balanced level):

| Real photos | App | With stage 5 |
|---|---|---|
| held-out new photos with text (TextVQA) | 1.28 % | 0.49 % |
| held-out phone snapshots (VizWiz) | 1.38 % | 0.05 % |
| DOCCI (independent) | 3.15 % | 2.89 % |
| ImageNet (independent) | 0.17 % | 0.23 % |
| Reddit (independent) | 0.77 % | 0.97 % |

Mixed test (OpenFake test + Reddit): real photos flagged 0.93 % → 0.93 %, AI caught 69.5 % → 70.7 %; robustness AUC within 0.005 in all 48 cells; real videos AUC 0.972 → 0.974. So the new photos of the same kind were learned, but the independent false alarms did not drop (DOCCI −6 photos of 2,285; ImageNet and Reddit +3 each). The rule set before the run asked for DOCCI clearly lower with ImageNet and Reddit not worse, so the app keeps v2 + v3 + DINOv3. As in stage 4: data from one or two sources teaches those sources; DOCCI's style (2048 × 1536 phone photos at JPEG 75) is not covered by them.

### Stage 6: recent phone photos from many photographers (adopted: the app's model)

Before downloading anything, a probe checked which real photos the app flags: household photos from dedicated cameras (Dollar Street) 0 %, the same photos resized and saved like DOCCI's 0 %, real photos with blurred patches (like DOCCI's privacy blur) about the same as without; **recent phone photos from Wikimedia Commons 1.5 % at balanced and 6.2 % at sensitive**, the closest to DOCCI (3.15 % / 10.4 %). The most-flagged ones show phone processing: digital-zoom crops, portrait-mode blur.

`python -m src.download_extra real_phone` fetches free-licensed (CC0 / CC-BY / CC-BY-SA / public domain) JPEG photos from 46 Commons categories "Taken with <phone>" (Pixel 4a–10, Galaxy S20–S26 and A series, iPhone 11–15 Pro, Xiaomi, OnePlus): originals of at least 2000 px, Wikimedia's standard 1920 px version, at most 15 photos per uploader per category and 60 overall, one request at a time. Whole uploaders are held out (15 % of them, into `data/raw/real_test/test/real_phone/`), so the phone test is people the model never saw. Authors and licenses go to `data/raw/_meta/commons_phones.csv`. A category that fails (Commons API error) is skipped and retried on the next run. This run saved 3,777 photos from 720 uploaders (3,275 train, 506 held out); the API stopped it before the iPhone 12 Pro / XS Max / 15 Pro Max, Xiaomi and OnePlus Nord categories, so the set leans Pixel and Galaxy. `configs/stage6.yaml` fine-tunes the stage-3 model for 3 epochs with these photos drawn 4× as often as the other reals.

Result, v2 + v6 + DINOv3 against the previous app v2 + v3 + DINOv3 (rules set before the run; real photos called AI at the balanced level):

| Real photos | Before | Stage 6 |
|---|---|---|
| **DOCCI (independent, never trained on)** | 3.15 % (72 of 2,285) | **1.84 % (42)** |
| ImageNet (independent) | 0.17 % | 0.25 % |
| Reddit (independent) | 0.77 % | 0.84 % |
| held-out phone photos (other uploaders) | 1.19 % | 0.40 % |

DOCCI at the cautious level 1.40 % → 0.70 %, at sensitive 10.4 % → 6.4 %. Mixed test (OpenFake test + Reddit): real photos flagged 0.93 % → 0.50 %, AI caught 69.5 % → 70.1 %, AUC 0.973 → 0.978. Robustness (48 source × condition cells): none more than 0.005 AUC worse (worst Reddit resize ×0.25, −0.002); OpenFake test +0.005 on average, screenshots and photos of a screen included. Real videos: AUC 0.972 → 0.976, AI clips caught with ≤ 2 % / ≤ 5 % of real clips flagged 81.2 / 88.5 % → 82.7 / 88.8 %. So the app switched to `checkpoints/ensemble/v2v6dino.ens.json`. Unlike stages 4 and 5, the gain carried over to a source that was never trained on: varied photos from many photographers and phones, not one archive.

```bash
python -m src.download_extra real_phone           # PHONES_N photos per category (default 150), ~6 h
python -m src.build_manifest configs/stage6.yaml
python -m src.train configs/stage6.yaml --init-from checkpoints/v3/best.pt
python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v6dino.ens.json
python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v6dino.ens.json --scan
```

### Stage 7: the rest of the phone photos (tried, not adopted)

A second download pass, with a downloader that now waits out Wikimedia's rate limits (HTTP 429), added the missing models: iPhone XS Max / 15 Pro Max, Galaxy S24 Ultra, Redmi K40 / 10A, Mi A3 and OnePlus Nord (4,136 phone photos in all; iPhone 12 Pro and Poco X3 Pro still could not be fetched). `configs/stage7.yaml` is stage 6 with this larger set, again fine-tuned from the stage-3 model.

Result, v2 + v7 + DINOv3 against the app (v2 + v6 + DINOv3), balanced level, rules set before the run:

| | App (stage 6) | Stage 7 |
|---|---|---|
| Mixed test: real photos flagged / AI caught | 0.50 % / 70.1 % | 0.36 % / 70.2 % |
| DOCCI real photos flagged | 1.84 % (42) | 1.88 % (43) |
| ImageNet | 0.25 % | 0.15 % |
| Reddit reals | 0.84 % | 0.56 % |
| held-out photos of the newly added phones | 0 of 11 | 0 of 11 |

The rule required DOCCI not to get worse and a clear reason to switch (fewer DOCCI false alarms, or fewer on the new phones); DOCCI was one photo worse and the new phones were already at 0, so the app stays on stage 6. The lower ImageNet / Reddit numbers are a few photos each and were not part of the rule. Lesson: more photos of the same kind (Commons phone photos) no longer move DOCCI.

### Check: AI images posted by many people (Wikimedia Commons)

Before planning another round on AI images "in the wild" (Reddit fakes are caught 63.6 % of the time at balanced), the app was run on 213 AI-tagged files from Commons' "AI-generated images by software" and "including prompts" categories (at most 4 per uploader, ≤ 1920 px, never trained on). Rule set before the run: below 75 % caught at balanced → train on them.

| Files (labelled by eye, without seeing the verdicts) | n | AI / Uncertain / Real at balanced |
|---|---|---|
| clearly made by an image generator | 132 | **84.8 %** / 7.6 % / 7.6 % (sensitive: 91.7 % AI) |
| unclear (logos, posters, old photos possibly AI-restored) | 44 | 56.8 % / 11.4 % / 31.8 % |
| not generator pixels (charts from AI-written code, screenshots of AI tools, diagrams, AI-colorized postcards) | 37 | 35.1 % / 10.8 % / 54.1 % |
| all files | 213 | 70.4 % / 8.9 % / 20.7 % |

So generated images are caught above the line (lower end of the 95 % range ≈ 79 %), and no new training round was started. Two honest notes: "AI-generated" on Commons also covers content an AI only helped to make (code-drawn charts, AI-restored photos); the detector looks for generator pixels, so it mostly calls those real. And the labels are one person's judgment.

### Unattended stage 2

```bash
python -m src.pipeline
```

1. Exits at once if another pipeline is running, because two would both train. Otherwise it waits while any `src.train`, `src.download_data`, `src.build_manifest`, `src.evaluate` or `src.calibrate` process is running. If the process list can't be read, it counts as "still running".
2. Finishes the `openfake`, `openfake_more`, `openfake_test` and `openfake_reddit` downloads (up to 3 tries). If they still can't finish, for example because there is no network or no disk space, it logs a warning and trains on the data that is on disk.
3. Rebuilds `data/manifest.csv` and checks the OpenFake labels against the folder names (`real_*` or `real` = real photos).
4. Trains stage 2: `--resume` if `checkpoints/v2/last.pt` exists, otherwise `--init-from checkpoints/best.pt`. After a crash it tries again up to 3 times, each time resuming from the last finished epoch.
5. Evaluates the result into `reports/` (one retry).
6. Calibrates the confidence of the final model (next section) and reports how the calibration holds on the test sets. A failure here is only a warning: the app also works without calibration.

Every step is resumable, so after a restart you just run it again. Logs: `reports/pipeline.log`, `reports/download_pipeline.log`, `reports/train_v2.log` (progress bar in `train_v2.err.log`), `reports/eval_v2.log` and `reports/calibrate_v2.log`.

## 4. Evaluate

```bash
python -m src.evaluate                                                          # configs/config.yaml and its checkpoint, checkpoints/v2/best.pt
python -m src.evaluate configs/config.yaml checkpoints/best.pt                  # another checkpoint
python -m src.evaluate configs/stage1.yaml checkpoints/best.pt reports/stage1   # 3rd argument: output folder (default reports/)
```

The evaluation uses every `test` row of the config's manifest: CIFAKE and ArtiFact test, OpenFake test and Reddit, and your `own_test`, with at most 5,000 images per source. Images are judged as they are, without MatchJpeg. Outputs:

| File | Contents |
|---|---|
| `robustness.csv` | accuracy, AUC, generator accuracy and balanced generator accuracy for each test source × condition: clean, JPEG q90 / q70 / q50, WebP q75, downscale ×0.5 / ×0.25 and back, blur radius 1.0, downscale ×0.5 + JPEG q70 |
| | and the sharing conditions: `screenshot` (phone screenshot, image 1080 px wide in a plain app frame, lossless), `screenshot_600+jpeg_80` (desktop screenshot at 600 px sent through a chat app), `rephoto` (phone photo of the image on a screen: slight skew, screen grid, tone, noise, JPEG) |
| `per_generator.csv` | clean images: share flagged as AI for each source folder, i.e. each generator or real-photo source (want ~1 for AI, ~0 for real) |
| `generator_confusion.csv` | generator confusion matrix (rows = true class) on clean test images whose generator is known |

Options: `--per-source N` (default 5000), `--workers N` (DataLoader workers, default 4), `--only a,b` (only these conditions, merged into the folder's existing `robustness.csv`).

**Screenshots were a blind spot of the stage-2 model** (`reports/sharing_v2/`, center crop, 1,000 images per source; share of AI images caught at 0.5):

| Test source | Clean | Phone screenshot | 600 px screenshot + JPEG 80 | Photo of the screen (acc / AUC) |
|---|---|---|---|---|
| OpenFake Reddit | 72% | 64% | 45% | 0.759 / 0.924 (clean 0.757 / 0.953) |
| OpenFake test | 80% | 74% | 73% | 0.853 / 0.948 (clean 0.867 / 0.962) |
| CIFAKE | 96% | 62% | 49% | 0.936 / 0.980 (clean 0.964 / 0.994) |

Real photos were not flagged more often (Reddit: 5.3% clean, 2.7% and 0.9% after the screenshots); the model misses AI images, because it had never seen an image resampled to a display size inside app UI. Stage 3 trains with a randomized screenshot step (below); the test conditions keep fixed settings.

### Calibrate the confidence

A raw network score of 0.93 doesn't mean "right 93% of the time". `src/calibrate.py` fixes that and decides when the honest answer is "Uncertain" or "unknown generator":

```bash
python -m src.calibrate configs/config.yaml checkpoints/v2/best.pt              # fit on val -> checkpoints/v2/best.calib.json (~2 min on a GPU)
python -m src.calibrate configs/config.yaml checkpoints/v2/best.pt --split test --sources openfake_test,openfake_reddit   # report only
python -m src.calibrate configs/config.yaml checkpoints/v2/best.pt --refit      # refit from the cached scores, no model needed
```

- It scores up to 2,000 val images per source as the app sees them (no MatchJpeg). Half of them get a fixed JPEG / WebP / resize / blur corruption, because uploads are often recompressed.
- **Temperature scaling** for both heads (`p = sigmoid(logit / T)`), fitted by minimum log-loss. It reports log-loss, Brier score, ECE and a reliability table, before and after, per source.
- **"Uncertain" band** around 0.5: the widest band that holds at most 6% of val images while accuracy inside it stays below 80%, i.e. where the model is close to a coin flip.
- **"Unknown generator"** cutoff: if the best AI family (renormalized over the 7 AI classes) is below a cutoff that keeps 95% of correct attributions, the generator is reported as unknown instead of a wrong family name.
- The JSON stores the checkpoint's epoch and val AUC. The app uses it only for that exact checkpoint.
- `--scan` does the same for the whole-image scan (below) and stores it in the same JSON under `"scan"`. Averaging 11 views makes the scores less extreme, so the scan needs its own temperatures and band. Run the plain fit first.
- **Alert levels** (`"modes"`): the same calibrated score with other cut-offs, each set by the share of val's real photos it may flag as AI. Pick one per request with `mode=`.

  | Level | Says "AI-generated" from | "Uncertain" between | Real photos flagged AI (val / test) | AI images caught (val / test) |
  |---|---|---|---|---|
  | `cautious` (few false alarms) | 0.85 | 0.32 – 0.85 | 0.26% / 0.36% | 79% / 56% |
  | `balanced` (default) | 0.68 | 0.32 – 0.68 | 1.1% / 1.2% | 87% / 66% |
  | `sensitive` (catches more) | 0.33 | 0.18 – 0.33 | 5.0% / 3.9% | 93% / 78% |

- **In-the-wild check** (`--wild`, report only, never changes the JSON): every val image gets a repeatable "found on the internet" history (`augment.wild_share`: platform downsize, sometimes a screenshot, JPEG / WebP, a third shared on again). On all 10,028 OpenFake val images with the app's 3-model ensemble, the levels flag fewer real photos than on the standard val (cautious 0.15 %, balanced 0.49 %, sensitive 1.69 %; their val targets are 0.26 / 0.93 / 5.0 %), AUC 0.993, so the cut-offs need no change for re-shared images. Its reals are LAION / Pexels photos like the training reals, so new kinds of photos (DOCCI) remain the real weak spot.

  ```bash
  python -m src.calibrate configs/stage3.yaml checkpoints/ensemble/v2v3dino.ens.json --scan --wild --sources openfake --per-source 10028
  ```

  Whole-image scan, stage-2 model. Test = OpenFake test (unseen generators) + Reddit, 5,000 images; the cut-offs were fitted on val only. Cautious suits accusing or publishing; sensitive suits screening, where a human checks what it flags. Cautious is never below balanced's cut-off and sensitive never above it.

### Whole-image scan and AI map

The model was trained on crops covering 40–100% of the image, but a single center crop ignores the edges. The scan scores 11 views in one batch (the center crop, its mirror image and a 3 × 3 grid of overlapping square tiles, each about 45% of the image area) and averages their logits. Measured on the stage-2 model, calibrated on val only:

| | center crop | whole-image scan |
|---|---|---|
| val AUC (10,000 images, half corrupted) | 0.979 | **0.984** |
| test AUC: OpenFake test · Reddit | 0.967 · 0.945 | **0.972 · 0.961** |
| real photos flagged as AI: OpenFake test · Reddit | 4.3% · 5.1% | **2.7% · 2.3%** |
| AI caught when 3% of reals are flagged: OpenFake test · Reddit · ArtiFact | 0.767 · 0.669 · 0.895 | **0.821 · 0.691 · 0.910** |

It is a little more cautious at the default threshold: on Reddit, accuracy at 0.5 goes from 0.751 to 0.732, because it flags fewer of both reals and fakes. The 9 tile scores are returned as `scan.tiles` and drawn as the AI map. It needs a `"scan"` section in the calibration. By default it runs when the API has a GPU; on a CPU it takes about 1 s per image instead of 0.15 s, so there it is off unless the environment variable `SCAN=on` is set or a request asks `scan=true`. `scan=false` always uses the center crop only.

### Teach it a new generator (fingerprints)

Put 10–50 images of one generator in `data/custom_generators/<name>/` and call `POST /generators/reload` (or restart the API). Each image becomes a fingerprint: the 768-number description of it that both heads read. An upload matches when its fingerprint is close enough to that generator's average. The cutoff is the stricter of two rules: it keeps 90% of the examples themselves (each left out in turn), and at most 1% of reference images (real photos + known generators, `python -m src.fingerprints build-refs`) may pass it. A match names the generator and turns an "Uncertain" verdict into "AI-generated". It never overrules "Real"; then it is only reported as a hint.

Simulated with 20 examples of a generator the model never saw, tested on 200 other images of it (stage-2 model): FLUX.2-klein caught 65% → 74%, Midjourney 7 47% → 55%, Z-Image-Turbo 84% → 87%; others unchanged. The generator is named correctly for 10% (Veo 3) to 88% (Illustrious) of its images. About 1% of real photos are called AI, the same as without fingerprints.

### Corrections

The UI has "Is this verdict wrong? Tell the model" under each result, and the API has `POST /feedback` (fields `file`, `label` = `real` or `ai`, optional `generator`). The image is saved under `data/raw/feedback/train/<real | class | fake>/` (the same image relabeled replaces its old copy). `src/build_manifest.py` picks the folder up as the source `feedback`, so the next training run learns from it.

### Content Credentials (C2PA) verification

Many generators now sign their images with C2PA Content Credentials (OpenAI, Google, Microsoft, Adobe). When `c2pa-python` is installed, `src/provenance.py` checks the signature with the official library against the C2PA conformance trust list:

```bash
python -m src.provenance update-trust        # downloads the trust list into data/c2pa_trust/ (env C2PA_TRUST_DIR)
python -m src.provenance check photo.png     # what the metadata check says about a file
```

Verification is offline (no certificate-revocation or remote-manifest fetch), so an upload never causes a network request. It takes ~7 ms and only runs on files that carry C2PA. The result is `metadata.c2pa.verification.status`:

| Status | Meaning | Effect on the verdict |
|---|---|---|
| `trusted` | signature valid, signer on the C2PA trust list, pixels unchanged since signing | an AI declaration makes it "AI-generated" (`basis` `verified-c2pa+pixels`); a camera-capture declaration can turn "Uncertain" into "Real", but never overrules pixels that say AI (a photo of a screen is also a real capture) |
| `valid` | signature valid and pixels unchanged, signer not on the list | an AI declaration is strong evidence (as before) |
| `unverifiable` | e.g. the certificate expired and there is no trusted timestamp | same, with the reason shown |
| `tampered` | the pixels or the claims changed after signing, or the credentials were copied from another file | its claims are only a hint: the pixels decide |

On a sample of our data (224 signed files from 7 generator folders): 27 `trusted` (Google, and OpenAI's current certificates; 26 declare AI, one is a signed edit whose original step isn't included), 7 `valid` (Microsoft), 187 `unverifiable` (mostly OpenAI's older, expired certificates from before the official list), 3 `tampered`. Copying the credentials of a signed OpenAI image onto a real photo gives `tampered` (the pixel hash doesn't match) and the photo stays "Real"; before verification it would have been called AI-generated with 99%. 0 of 1,000 real photos got an AI signal.

### Second expert (noise model)

`src/expert.py` trains a second, different kind of model: fixed high-pass (SRM-style) filters plus a ResNet-18 that reads 256 × 256 crops at the image's **native resolution**. The main model sees a 224 px resized view, where the finest generator traces are lost. The two are combined by a logistic regression fitted on val; it is switched on only if it beats the main model alone there.

```bash
python -m src.expert train configs/config.yaml                     # -> checkpoints/expert/best.pt
python -m src.expert fuse configs/config.yaml checkpoints/v2/best.pt  # needs the --scan calibration; writes "expert" into the calib JSON
python -m src.expert fuse configs/config.yaml checkpoints/v2/best.pt --split test --sources openfake_test,openfake_reddit
```

`--wild` fits on the standard val plus the in-the-wild val (above) and switches the expert on only if it gains ≥ 0.002 AUC on the wild part and loses nothing on the standard part. For the 3-model ensemble it gains +0.0013 on standard val and −0.0001 on the wild part, so it stays **off**: re-sharing wipes out the fine noise it reads (expert alone, AUC on OpenFake val: 0.903 on the standard sample, 0.866 with the wild histories).

## 5. Run the app

In two terminals:

**Easiest (Windows): double-click `start_app.bat`.** It starts the model server in its window and opens the website at http://127.0.0.1:8000/ when the models are loaded (15–30 s). Close the window to stop. Elsewhere: `python -m uvicorn api.main:app` and open http://127.0.0.1:8000/.

The **website** (`web/index.html`, served by the API itself at `/`, no internet needed), styled as a small forensics lab (dark or light theme):
- Drop, choose or paste (Ctrl+V) images and videos, several at once; each gets a verdict with an animated confidence ring and the likely generator family. The history on the left keeps every file and counts this session's AI / Real / Uncertain verdicts; click a count to show only those files.
- **Every alert level at once:** the image's score drawn against the Cautious, Balanced and Sensitive cut-offs (each row colored Real / Uncertain / AI), with the verdict each level gives; click a row to switch levels. The whole-image scan switch re-checks the image.
- **Compare slider:** drag a line across the photo to see the AI map under it (each scanned region tinted green to red); a **magnifying loupe** (3×) for fine detail; tabs for the original (hover to see the 9 regions' scores), the Grad-CAM heatmap and the frequency spectrum.
- **Region by region:** the 9 scanned regions as a small grid with a note on whether they agree (when they disagree, part of the image may be edited); click a square to show that region on the photo.
- The survival test (does the call stay the same after JPEG, resizing, blur?), the reasons, metadata and the Content Credentials (C2PA) check, "Is this verdict wrong?" (saves a correction), **Copy summary** and **Download report** (JSON, without the images).
- Videos: the player and the AI score of every checked frame over time, with a playhead that follows the video; click a point to jump there.
- Keyboard: `1` `2` `3` alert level, `↑` `↓` history, `O` `M` `H` `F` tabs, `C` compare, `L` loupe, `S` scan, `T` theme, `U` upload, `?` all keys. It follows the system's reduced-motion setting.

**Browser extension** (`extension/`, Chrome / Edge / Brave): right-click any image on any web page → **Check if AI-generated**. The extension downloads the image itself and sends it to the detector on your computer; a card on the page shows the verdict, confidence, likely generator and the main reasons, and the toolbar button shows the last result, whether the detector is running, the alert level and the detector address.
- Install: open `chrome://extensions` (Edge: `edge://extensions`), switch on **Developer mode**, click **Load unpacked** and choose the `extension` folder.
- The detector must be running (`start_app.bat`). Images go only to the address set in the popup (default `http://127.0.0.1:8000`).
- It asks for access to all sites because it has to download images from whatever page you right-click on; it reads nothing else.

The server accepts POST requests only from its own pages, browser extensions, scripts without an `Origin` header (curl, Python) and origins listed in `ALLOWED_ORIGINS` (comma-separated). Why: otherwise any website open in the same browser could send requests to the detector on 127.0.0.1.

Other ways to run it:
```bash
python -m uvicorn api.main:app                  # API + website: http://127.0.0.1:8000  (API docs at /docs)
python -m streamlit run app/streamlit_app.py    # the older Streamlit UI: http://localhost:8501 (needs the API running)
```
`python -m ...` also works when `uvicorn` / `streamlit` were installed outside the virtual environment (no `uvicorn.exe` in `.venv\Scripts`).

- **Which model:** the `CHECKPOINT` environment variable if it is set. Otherwise the first of these ensembles whose spec and member checkpoints all exist (section 3): `checkpoints/ensemble/v2v6dino.ens.json` (stage 2 + stage 6 + DINOv3), then `checkpoints/ensemble/v2v3dino.ens.json` (stage 2 + stage 3 + DINOv3), then `checkpoints/ensemble/v2v3.ens.json` (stage 2 + stage 3); else `train.checkpoint` from `configs/config.yaml` (`checkpoints/v2/best.pt`) if that file exists, otherwise `checkpoints/best.pt`. Class names come from the checkpoint.
- **UI → API:** the UI sends images to `API_URL` (default `http://127.0.0.1:8000`) and accepts JPG, PNG and WebP images and MP4, MOV, WebM, AVI and MKV videos. Streamlit listens on all network interfaces by default; add `--server.address 127.0.0.1` to keep it on your machine.
- **API:**
  - `GET /health` returns `{"ok": true, "device": ..., "model": {"checkpoint", "epoch", "calibrated", "scan_available", "scan_default", "expert"}}`. A 503 from `/feedback` means the server's feedback folder is not writable.
  - `POST /analyze` takes the image in the multipart field `file` (max 25 MB). It returns `verdict` (`AI-generated`, `Real` or `Uncertain`), `prob_ai` (calibrated), `prob_ai_raw`, `prob_ai_final` (after metadata), `pixel_verdict`, `likely_generator` (null for real images, `unknown` when no known family fits), `generator_probs`, `basis` (`pixels`, `metadata+pixels` or `verified-c2pa+pixels`), `reasons` (plain-English lines), `metadata`, `image` (format, size, JPEG quality), `model`, `timings_ms` and `cached`; `scan` (`tiles`: P(AI) of the 9 tiles, row by row) when the whole-image scan ran; `custom_generator` when you taught it generators; `cutoffs` (each alert level's `threshold` and `uncertain_band`, which apply to `prob_ai`) and `verdict_by_mode` (the verdict at each level, metadata included), from the same model pass.
  - Options: `explain=true` (default) adds `gradcam_<fmt>` and `spectrum_<fmt>` (base64) and `stability` (P(AI) after each corruption, the survival test); `explain=false` is the fast path. `image_format=png` (default) or `jpeg` (much faster and smaller). With the scan, `explain=true` also adds the AI map `ai_map_<fmt>`. `scan=true` or `false` (default: the server's `SCAN` setting; `auto` = on with a GPU, off on a CPU). `mode=cautious`, `balanced` (default) or `sensitive`: the alert level (section 4); the result's `mode` is the level used (balanced if the calibration has none).
  - `POST /analyze/batch` takes up to 16 files in the field `files` and scores them in one model pass (no explanation images); `scan` and `mode` as above.
  - `POST /analyze/video` takes a video in the field `file` (max 200 MB; MP4 / MOV / WebM / AVI / MKV, whatever OpenCV's bundled FFmpeg decodes). Options `n_frames` (2–64, default 16), `scan`, `mode`. It returns the same verdict fields as `/analyze` plus `video` (frames, fps, duration, size, codec) and `frames` (`time_s`, `prob_ai`, `verdict` per sampled frame). See "Videos" below.
  - `GET /generators` lists the generators taught by example, `POST /generators/reload` re-reads `data/custom_generators/`, `POST /feedback` saves a correction (sections above).
  - Repeated uploads are answered from a small cache (SHA-256 of the bytes). Errors: 413 for files over 25 MB, 400 if the file is not a readable image.
  ```bash
  curl -F "file=@photo.jpg" http://127.0.0.1:8000/analyze     # Windows PowerShell: curl.exe
  ```
- Without the scan, the model judges the central square of the image: the short side is resized to 224 px, then the center is cropped. The Grad-CAM heatmap is always drawn over that central square. The spectrum is computed on a 512 × 512 crop from the center of the image at its own resolution, because resizing would hide the fine periodic traces generators leave. Metadata is only a hint, because it is easy to strip or fake.
- **Speed** (RTX 5060 Laptop GPU, fp16, measured with the final model): a verdict takes 16–67 ms inside the predictor (15–85 ms through the API), or 25–83 ms with the whole-image scan. With explanations and the survival test (`image_format=jpeg`) it takes 25–130 ms, or 115–240 ms with the scan and the AI map. Decoding a large photo is a big part of it (28–40 ms for a 1024 px PNG or a 20 MP JPEG). Verdict and Grad-CAM come from one model pass. These numbers are for the stage-2 model alone. The default 3-model ensemble runs all three, so the model step on the scan's 11 views takes 61 ms instead of 18: a verdict with the scan takes 68–131 ms (API without the scan: 43–112 ms), and 262–367 ms with explanations and the AI map (2-model ensemble: 47–118 and 194–339 ms). Most of that is the model on 44 views (the image and its 3 survival-test copies, 11 views each); the copies are prepared while the GPU scores the image itself. The website and the Streamlit UI ask for the verdict first and show it at once, then fetch the explanations. `python -m src.benchmark` measures each step. The API runs one warm-up pass when it starts, so the first request is as fast as the rest. It uses under 2 GB of GPU memory.

### Videos

`n_frames` frames are taken evenly from the clip (skipping the first and last 2 %, where fades and title cards sit), downscaled to at most 1,280 px, and scored in one batch with the image model. The video's score is the mean of the frames' calibrated logits, so the image cut-offs and alert levels apply unchanged. Two extra rules:

- If most frames look real but at least 2 frames (and at least 10 % of them) look AI-generated on their own, the verdict is **Uncertain**, with the times of those frames: the clip may be partly generated or edited. One frame alone is within the false-alarm rate.
- When the frame scores spread widely, a reason line says where the score is highest.

The video's own C2PA Content Credentials are checked as for images (`provenance.inspect_video`); no other video metadata is read.

**Tested on real video** (`python -m src.video eval <folder> <checkpoint>`: every clip in `<folder>/<real|ai>/<group>/` at the 3 alert levels, per-group rates and AUC, one CSV row per clip). 260 AI clips from 9 generators (Rapidata's text-to-video preference set: Sora, Veo 2, Veo 3, Runway Gen-3 Alpha, Pika, Pika 2.2, Luma Ray2, Hunyuan, Wan 2.1) and 160 real clips (Kinetics YouTube clips, Pexels stock footage), 16 frames each, never used for training. Stage-2 model, balanced level: Sora, Runway 100 % called AI (both also carry signed Content Credentials), Pika 90 %, Veo 2 90 %, Wan 2.1 75 %, Hunyuan 60 %, Veo 3 57 %, Ray2 55 %; real clips called AI 1–2 %. From the pixels alone (no metadata), AUC 0.948 (stage 3: 0.956, but 4–5 % of real clips called AI). 2-model ensemble: AUC 0.960, Veo 3 68 %, Ray2 60 %, Hunyuan 65 %, real clips 2–3 %. **Stage 2 + 3 + DINOv3: AUC 0.972**; Sora, Runway, Pika 100 %, Pika 2.2 90 %, Veo 2 90 %, Wan 2.1 75 %, Ray2 70 %, Hunyuan 65 %, Veo 3 64 % called AI; **real clips 0–1 %**. With at most 2 % of real clips flagged it catches 81 % of the AI clips (stage 2: 77 %, stage 3: 60 %, 2-model: 73 %); with at most 5 %, 88 % (83, 84, 87 %). **The app's model (stage 2 + 6 + DINOv3): AUC 0.976**, 82.7 % / 88.8 % caught at ≤ 2 % / ≤ 5 % of real clips flagged; real clips called AI 0–1 %, Veo 3 64 %, Ray2 70 %, Hunyuan 65 %. Caveat: the AI and real clips come from different sources, so they also differ in resolution and length. The model was trained on still images only, and 1 s of generated footage inside a real clip (a synthetic test) shows as a bump but not an AI verdict at 16 frames. Speed: ~1 s for 16 frames of 960 × 540 on the GPU (decoding ~0.2–0.4 s).

**Docker / Hugging Face Space:** see [deploy/README_DEPLOY.md](deploy/README_DEPLOY.md) (CPU and GPU images, `docker compose up --build`, one-port Space). Weights are never inside the image.

## Results

**The app's model: stage 2 + stage 6 + DINOv3, averaged** (stage 6 = stage 3 fine-tuned on recent phone photos, section 3) (whole-image scan, balanced alert level, each model with its own calibration fitted on val; test = 2,000 OpenFake test + 2,000 Reddit images, never trained on):

| Model | Real photos flagged as AI | AI images caught | Test AUC (OpenFake test · Reddit) |
|---|---|---|---|
| stage 2 | 1.21 % | 65.5 % | 0.972 · 0.961 |
| stage 3 | 2.50 % | 72.4 % | 0.974 · 0.954 |
| DINOv3 alone | 1.36 % | 69.4 % | 0.973 · 0.957 |
| stage 2 + 3 | 1.21 % | 68.9 % | 0.976 · 0.962 |
| stage 2 + 3 + DINOv3 | 0.93 % | 69.5 % | 0.980 · 0.967 |
| **stage 2 + 6 + DINOv3** | **0.50 %** | **70.1 %** | **0.987 · 0.967** |

Stage 2 + 6 + DINOv3: cautious flags 0.07 % of real photos and catches 60.1 %, sensitive 2.78 % and 83.3 %; DOCCI real photos 1.84 % at balanced (stage 2 + 3 + DINOv3: 3.15 %). Mean robustness AUC (5,000 per source, 12 conditions): Reddit 0.940, OpenFake test 0.987; screenshots 600 px + JPEG 80: CIFAKE 0.994, ArtiFact 0.974, Reddit 0.894 (card `reports/ens6/model_card.md`). Earlier ensembles, other alert levels (stage 2 + 3 + DINOv3 vs 2-model): cautious flags 0.21 % of real photos (0.57 %) and catches 60.3 % (59.2 %); sensitive 3.99 % (5.28 %) and 83.0 % (82.0 %). On Reddit the balanced level flags 0.77 % of real photos (2-model: 1.54 %).

On the robustness tests (5,000 images per source, 12 conditions incl. screenshots and photos of a screen) the 3-model AUC is higher than or equal to the 2-model one in all 48 source × condition cases; mean AUC on Reddit 0.941 (2-model 0.927, stage 2 0.921, stage 3 0.917) and on OpenFake test 0.983 (0.978). Screenshots, 600 px + JPEG 80 (AUC, stage 2 → 2-model → 3-model): CIFAKE 0.957 → 0.992 → 0.993, ArtiFact 0.933 → 0.964 → 0.973, Reddit 0.835 → 0.876 → 0.894. Benchmark cards: `reports/ens3/model_card.md` (3-model), `reports/ens/model_card.md` (2-model), `reports/v3/model_card.md` (stage 3).

### Stage-2 model (5,000 images per test set)

| Test set | Accuracy / AUC |
|---|---|
| OpenFake test: generators **never seen in training** (FLUX.2, GPT-Image-1.5/2, Midjourney 7, Sora 2, Veo 3, Nano Banana Pro...) | **0.889 / 0.971** (stage 1: 0.634 / 0.809) |
| same, after JPEG 50 / resize ×0.25 | 0.906 / 0.980 · 0.883 / 0.959 |
| OpenFake Reddit (in the wild) | 0.746 / 0.946 (70% of fakes flagged at 0.5) |
| ArtiFact · CIFAKE | 0.920 / 0.970 · 0.963 / 0.994 |

- Real photos wrongly flagged as AI: ImageNet 1.0%, DOCCI 9.8% (stage 1: 25%).
- Unseen generators flagged as AI: GPT-Image-1.5 95%, Sora 2 97%, Z-Image-Turbo 84%, Nano Banana Pro 83%, FLUX.2-klein 67%, Midjourney 7 57%; weakest: Ideogram 2.0 44%, Recraft v3 33%.
- Calibration: binary temperature 1.73 (the raw model is overconfident); expected calibration error on val 0.033 → 0.007.
- `python -m src.report reports --calib checkpoints/v2/best.calib.json` writes the full benchmark card (per generator, per corruption, calibration, confusion).

## How it works

- **Model:** CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai` from timm), fine-tuned end to end, with two linear heads: real vs AI (one logit) and generator (softmax over the classes).
- **Training:** AdamW (learning rate 1e-5 for the backbone and 1e-3 for the heads, weight decay 0.05), a 500-step warm-up followed by cosine decay, fp16 mixed precision, gradient clipping at 1.0. Loss = BCE (real vs AI) + 0.5 × cross-entropy (generator, label smoothing 0.05). Batch 32, with 4,000 sampled steps per epoch. Training fits in an 8 GB GPU (about 4 GB used). A stage-1 epoch takes about 15 min on an RTX 5060 Laptop GPU.
- **Stage-2 recipe additions** (all optional config keys, off unless set, so `configs/stage1.yaml` behaves as before):
  - `model.drop_path: 0.1`: stochastic depth, which randomly skips residual blocks while training as regularization.
  - `train.ema_decay: 0.999`: keeps an exponential moving average of the weights. Every epoch, the raw and EMA weights are validated in one pass, and the better one can become `best.pt` (the checkpoint records which).
  - `train.no_decay_norm_bias: true`: no weight decay on biases, norm layers, the position embedding and the class token.
  - `train.gen_class_balance: 0.5`: the generator loss weighs each class by (1 / its share of the sampled batches)^0.5, capped at 10×, so rare generators such as Imagen or DALL·E count more.
- **Model selection:** each epoch scores real/fake AUC + 0.5 × balanced generator accuracy (the mean recall over classes) on the validation set, at most 5,000 images per source. The log also prints accuracy and AUC per source.

### Data-quality measures

- **No file-format shortcut (`MatchJpeg`).** In GenImage every real photo is a JPEG and every AI image is a PNG. In OpenFake most real photos are JPEG and most AI images are PNG or WebP. A model could learn "JPEG traces = real" instead of what AI images look like. So during training, PNG, WebP and BMP images from those sources are JPEG-compressed at a quality drawn from the same source's real photos, estimated from their quantization tables. Training draws a random quality per sample; validation uses a fixed one per file. The switch is `train.match_png_jpeg`.
- **Robustness augmentation.** With probability 0.7 (`train.robust_aug_prob`), a training image is degraded the way sharing and re-saving do it, in two steps:
  1. Any of these, in random order: downscaling to 25–90 % and back (chance 0.6), Gaussian blur with radius 0.1–1.5 (0.4), Gaussian noise with σ 1–5 (0.2), unsharp-mask sharpening (0.15), and since stage 3 a screenshot (0.12: resampled to 360–1400 px wide, inside a light or dark app frame 60 % of the time).
  2. Usually (0.85; 0.5 after a screenshot; always if step 1 chose nothing) a lossy re-save: JPEG at quality 30–95 (75 %) or WebP at quality 40–95 (25 %).

  Then the image gets a random resized crop to 224 px and a horizontal flip. The augmentation code is in `src/augment.py`.
- **Balanced sampling.** Each source gets a fixed share of the batches (`data.source_weights`): CIFAKE 0.3 because its images are 32×32 px, OpenFake 2.0 for its modern generators, and 1.0 for the rest. Within each source, real and AI images are balanced.
- **Fast decoding of huge photos.** JPEGs whose short side is at least 2048 px are decoded at 1/2 to 1/8 scale with JPEG DCT scaling, which keeps both sides at 512 px or more. OpenFake's Pexels photos reach 50 MP, and a 45 MP photo decodes in about 0.15 s. It also narrows the size gap between huge camera photos and the ~1024 px AI images. The stage-1 model was trained with a 1024 px floor.
- **Unreadable files** (corrupt, or a format PIL can't open) are replaced by the next readable image together with that image's labels, and a warning is printed. A blank image never enters training with the wrong label. Training, evaluation and the app share this decoder (`open_rgb` in `src/data.py`), so they all see the same pixels.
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
- `src/pipeline.py` and the check in `src/download_data.py` for shards claimed by a stopped process use PowerShell and `tasklist` on Windows, and `ps` and `os.kill(pid, 0)` elsewhere.

## Project layout

```
configs/config.yaml     stage 2: all datasets, 8 classes -> checkpoints/v2/
configs/stage1.yaml     stage 1: CIFAKE, GenImage, ArtiFact, Kaggle -> checkpoints/best.pt
configs/stage3.yaml     stage 3: more data for the weakest generators, fine-tuned from stage 2 -> checkpoints/v3/
configs/smoke.yaml      one short epoch to check the pipeline
src/download_data.py    download the datasets from Hugging Face and extract the images (resumable)
src/download_extra.py   stage-4 extra Midjourney 7 / FLUX.2 images (held-out weak_test) stage-5 real photos and stage-6 Commons phone photos (held-out real_test)
src/labels.py           generator classes and folder-name -> class rules
src/build_manifest.py   scan data/raw/ into one CSV manifest
src/data.py             dataset, image decoding (open_rgb), balanced sampler
src/augment.py          robustness corruptions, MatchJpeg, test conditions
src/model.py            CLIP ViT backbone + two heads, checkpoint loading
src/train.py            training (--init-from, --resume)
src/evaluate.py         robustness, per-generator and confusion reports
src/pipeline.py         unattended stages (python -m src.pipeline stage2|stage3): downloads -> manifest -> training -> evaluation -> calibration -> benchmark card
src/calibrate.py        confidence calibration: temperatures, "Uncertain" band, "unknown generator" cutoff
src/predictor.py        inference, Grad-CAM, FFT spectrum, survival test, calibrated verdict + provenance
src/benchmark.py        latency of each step
src/provenance.py       file metadata: EXIF, XMP / IPTC source type, PNG generation parameters, C2PA verification
src/fingerprints.py     teach a new generator from example images (fingerprint bank)
src/video.py            video: frame sampling, combining frame scores
src/weights.py          download the trained model from the GitHub release; pack a new one (file list: weights.json)
src/check_folder.py     check every image in a folder and summarize (python -m src.check_folder <folder>)
src/expert.py           second expert: native-resolution noise model and its combination with the main model
api/main.py             FastAPI backend (also serves the website at /)
web/index.html          the website: one self-contained page (HTML, CSS, JavaScript)
extension/              browser extension: right-click an image -> verdict from the local detector
start_app.bat / .ps1    one-click start on Windows: model server + website
app/streamlit_app.py    Streamlit UI (older)
```

`data/`, `checkpoints/` and `reports/` are created locally and are not tracked by git.
