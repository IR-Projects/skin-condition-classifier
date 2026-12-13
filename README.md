# Skin Condition Classifier

[![CI](https://github.com/IR-Projects/skin-condition-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/IR-Projects/skin-condition-classifier/actions/workflows/ci.yml)

An 8-class skin condition image classifier built with transfer learning in PyTorch, wrapped in an MLOps pipeline: versioned data (DVC), tracked and reproducible experiments (MLflow on DagsHub), a containerised FastAPI service, CI on every push, and Prometheus metrics. Built for the MLOps course.

> **Disclaimer:** This is an educational project. It is **not a medical device** and must not be used for diagnosis or treatment decisions. Always consult a qualified doctor about skin concerns.

**Classes (alphabetical, this order is fixed everywhere):** `acne`, `bcc`, `eczema`, `melanoma`, `nail_psoriasis`, `nevus`, `seborrheic_keratosis`, `vitiligo`

## Contents

[Status](#status) · [Results](#results) · [How it fits together](#how-it-fits-together) · [Quick start](#quick-start) · [Data](#data) · [Training](#training) · [Reproducibility](#reproducibility) · [Evaluation](#evaluation) · [API](#api) · [Docker and monitoring](#docker-and-monitoring) · [Experiment tracking](#experiment-tracking-mlflow--dagshub) · [CI](#continuous-integration) · [Project structure](#project-structure) · [Limitations](#limitations) · [Roadmap](#roadmap) · [Team](#team)

## Status

**Done**

- Data pipeline v2: **17,216 curated images from 9 sources** in two photo domains (dermoscopy and clinical photos), near-duplicate removal, a group-aware **60 / 10 / 30** train/val/test split stratified by class and domain, DVC versioning
- Clinical photos added (PAD-UFES-20 and a Fitzpatrick17k subset) to close the gap between dermoscopy training data and ordinary phone photos
- Training for EfficientNet-B0 and ResNet50 (3 seeds each): seeded, environment logged, tracked in MLflow on DagsHub
- Evaluation: per-class, per-source and per-domain metrics with confidence intervals, confusion matrix, confidence-threshold sweep
- **Final model: ensemble of 3 ResNet50 seeds with an "uncertain" answer below confidence 0.59.** Test split evaluated once (see [Results](#results))
- Dockerfile, docker-compose and CI (lint, tests, Docker build)
- API serves the 3-checkpoint ensemble, answers "uncertain" below 0.59, fixes phone-photo rotation (EXIF) and exposes `/metrics` counters (see [API](#api))

**Open:** the items in the [Roadmap](#roadmap).

## Results

All final numbers are on the **test split (5,161 images, 30% of the data)**. The model, the ensemble and the threshold were chosen on the validation split first. The test split was then evaluated once. Numbers come from the MLflow runs on DagsHub and from `scripts/ensemble_threshold.py`.

### Final model: 3-seed ResNet50 ensemble

| Test split (5,161 images) | Accuracy | Macro-F1 | Melanoma recall | Melanoma precision | ECE |
|---|---|---|---|---|---|
| ResNet50 seed 42 | 0.885 | 0.894 | 0.719 | | 0.055 |
| ResNet50 seed 1 | 0.869 | 0.878 | 0.671 | | 0.029 |
| ResNet50 seed 2 | 0.887 | 0.895 | 0.741 | | 0.043 |
| **Ensemble (mean of 3 softmax outputs)** | **0.897** | **0.905** | **0.741** | 0.733 | **0.006** |

ECE is the expected calibration error (lower means the confidence can be trusted more).

### "Uncertain" answer (reject option)

When the ensemble's top probability is below **0.59** the answer is "uncertain, see a doctor" instead of a class. The threshold was chosen on validation as the lowest value that gives at least 0.95 macro precision on the answered images.

| Test split | Ensemble | With threshold 0.59 |
|---|---|---|
| Images answered | 100% | 91.6% |
| Accuracy on answered images | 0.897 | 0.935 |
| Wrong answers | 530 | **309** (-42%) |
| Melanoma precision | 0.733 | 0.793 |
| Melanoma recall, uncertain counted as missed | 0.741 | 0.646 |
| Melanoma found **or referred** (uncertain) | | 0.865 |

Per class on test, before and after the threshold (false positives = images wrongly given this label):

| Class | Support | Recall | False positives before | after | Precision before | after | Sent to "uncertain" |
|---|---|---|---|---|---|---|---|
| acne | 395 | 0.980 | 1 | 0 | 0.997 | 1.000 | 0.5% |
| bcc | 816 | 0.925 | 110 | 73 | 0.873 | 0.907 | 8.5% |
| eczema | 566 | 0.965 | 2 | 1 | 0.996 | 0.998 | 2.7% |
| melanoma | 526 | 0.741 | 142 | 89 | 0.733 | 0.793 | 21.9% |
| nail_psoriasis | 619 | 0.979 | 1 | 1 | 0.998 | 0.998 | 1.5% |
| nevus | 806 | 0.844 | 130 | 74 | 0.840 | 0.895 | 13.2% |
| seborrheic_keratosis | 842 | 0.805 | 108 | 50 | 0.863 | 0.924 | 14.0% |
| vitiligo | 591 | 0.997 | 36 | 21 | 0.942 | 0.966 | 0.2% |

The recall column is without the threshold. With it, recall counts only confident correct answers, and the "uncertain" share is shown in the last column.

Per photo type (test, with threshold):

| Domain | Images | Answered | Accuracy on answered |
|---|---|---|---|
| clinical photos | 2,687 | 96.6% | 0.974 |
| dermoscopy | 2,474 | 86.1% | 0.887 |

Most of the remaining errors are melanoma / nevus / seborrheic keratosis confusions in dermoscopy images.

### Why ResNet50 and not EfficientNet-B0

Validation split, same data and settings, 3 seeds each:

| Backbone | Seeds (macro-F1) | Mean macro-F1 | Mean accuracy | Mean melanoma recall |
|---|---|---|---|---|
| ResNet50 | 0.9165, 0.9100, 0.9165 | **0.914** | 0.906 | 0.824 |
| EfficientNet-B0 | 0.9069, 0.9027, 0.8975 | 0.902 | 0.895 | 0.775 |
| ResNet50, 3-seed ensemble | | **0.9275** | 0.920 | 0.858 |

Every ResNet50 seed beat every EfficientNet-B0 seed on validation. ResNet50 is about twice as slow per epoch (about 130 s vs 65 s on a Kaggle GPU) and its checkpoint is about 90 MB, so the 3-model ensemble is about 270 MB and needs three forward passes per image.

### What adding clinical photos changed

The first model was trained almost only on dermoscopy images for melanoma, nevus, bcc and seborrheic keratosis, and sent ordinary lesion photos to "eczema". After adding clinical photos, comparing the old and new EfficientNet-B0 (seed 42) on the same test split:

| | Old (dermoscopy only) | New |
|---|---|---|
| Accuracy on PAD-UFES-20 photos | 0.330 | 0.818 |
| Accuracy on Fitzpatrick17k photos | 0.289 | 0.885 |
| Clinical melanoma correct (of 40) | 2 | 25 |
| Images wrongly called eczema | 225 | 3 |

Only PAD-UFES-20 and Fitzpatrick17k images are a fair comparison: the old model had been trained on many of the dermoscopy images in the new test split, so its overall scores there are inflated.

### How to read these numbers

- The model, the ensemble and the threshold were chosen on validation, so validation scores are optimistic (ensemble macro-F1 0.9275 on val vs 0.9045 on test). Test numbers are the ones to quote.
- The threshold reached its target on validation (macro precision 0.95) but not on test (0.935). It was not re-tuned after seeing test.
- Clinical melanoma is a small class in the test split (40 images, 74 nevus, 71 seborrheic keratosis), so per-domain recall has wide confidence intervals. `per_domain.csv` reports 95% Wilson intervals.
- "Melanoma found or referred" is only meaningful if the application really tells the user to see a doctor when it answers "uncertain".
- 10-crop test-time augmentation is implemented but was not used for the final numbers.
- Full curves and per-class recall for every run are in [MLflow on DagsHub](https://dagshub.com/iremkalinsazlioglu/skin-condition-mlflow.mlflow).

## How it fits together

```
 raw datasets ──► manifest ──► dedupe ──► patient-aware split ──► data/splits/*.csv  (git)
                                                  │
                                                  ▼
                              pack_dataset.py: resize to 256 px, one zip ──► DVC ──► Hugging Face bucket
                                                  │
                                                  ▼
                       Kaggle / local GPU: entrypoint/train.py  ──►  MLflow (DagsHub): params, metrics, tags
                                                  │
                                                  ▼
                              checkpoint  ──►  entrypoint/evaluate.py  (metrics, confusion matrix, plots)
                                                  │
                                                  ▼
                       FastAPI (api/)  ──►  Docker / docker-compose  ──►  /health  /predict  /metrics
                                                  ▲
                              GitHub Actions: ruff + pytest + docker build
```

## Quick start

Requires **Python 3.12**.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements-dev.txt   # everything: training, evaluation, tests, DVC
ruff check .
pytest
```

`requirements-prod.txt` is the slim set used by the Docker image (API only, CPU PyTorch).

### Run the API with the trained models

The checkpoints are not stored in git. They are tracked with DVC (`models.dvc`) and pulled into `models/`:

```bash
git pull
dvc pull models.dvc          # or: python -m dvc pull models.dvc   (needs the Hugging Face keys, see "Getting the data")
```

This gives three files in `models/`: `resnet50_seed42.pt`, `resnet50_seed1.pt`, `resnet50_seed2.pt` (about 90 MB each). Then point `MODEL_PATHS` at them (comma-separated):

```powershell
# PowerShell
$env:MODEL_PATHS="models/resnet50_seed42.pt,models/resnet50_seed1.pt,models/resnet50_seed2.pt"
uvicorn api.main:app --reload
```

```bash
# bash
MODEL_PATHS=models/resnet50_seed42.pt,models/resnet50_seed1.pt,models/resnet50_seed2.pt uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs`. If no model path is set, the API starts in **dummy mode and returns random probabilities** (this keeps CI offline). `GET /health` shows which one is running: `"mode": "dummy"` means no real model was loaded. If a path is set but a file is missing, the app refuses to start instead of silently serving random answers.

## Data

Datasets are not stored in git. Only small `.dvc` pointer files and the split CSVs are committed.

**17,216 curated images from 9 sources, in two domains:** 8,250 dermoscopy images (ISIC, HAM10000) and 8,966 clinical photos (everything else).

| Source | Images | Classes | Domain | Licence / use |
|---|---|---|---|---|
| ISIC Archive | 4,928 | bcc, melanoma, nevus, seborrheic keratosis | dermoscopy | not verified, check before redistributing |
| HAM10000 | 3,322 | bcc, melanoma, nevus, seborrheic keratosis | dermoscopy | not verified, check before redistributing |
| PAD-UFES-20 | 1,373 | bcc, melanoma, nevus, seborrheic keratosis | clinical (phone photos) | CC BY 4.0 |
| Fitzpatrick17k (Atlas Dermatológico images only) | 340 | bcc, melanoma | clinical | CC BY-NC-SA 3.0 (non-commercial) |
| SkinDiseaseClassification | 4,659 | acne, nail psoriasis, vitiligo | clinical | not verified |
| DermNet (eczema folder only) | 1,435 | eczema | clinical | not verified |
| SkinDisNet | 466 | eczema | clinical | not verified |
| ACNE04 | 390 | acne | clinical | academic / non-commercial use |
| SkinDiseaseBD | 303 | vitiligo | clinical | not verified |

**Not used for training:** the DDI dataset (academic use, data use agreement required) was planned for a skin-tone fairness check that has not been done. Fitzpatrick17k metadata (`fitzpatrick17k.csv`) is kept for skin-tone analysis.

> Several datasets restrict use to academic or non-commercial research (ACNE04, Fitzpatrick17k, DDI). This project is for a course, not for distribution. Check each licence before redistributing images or models trained on them.

**Fitzpatrick17k:** the original download links for most images (894 of 1,234 targeted) now return HTTP 404, so only the 340 images hosted by Atlas Dermatológico could be downloaded.

### Classes and where they come from

| Class | Train | Val | Test | Total | Sources (images) |
|---|---|---|---|---|---|
| acne | 791 | 132 | 395 | 1,318 | ACNE04 390, SkinDiseaseClassification 928 |
| bcc | 1,630 | 273 | 816 | 2,719 | ISIC 1,104, HAM10000 514, PAD-UFES-20 844, Fitzpatrick17k 257 |
| eczema | 1,146 | 189 | 566 | 1,901 | DermNet 1,435, SkinDisNet 466 |
| melanoma | 1,052 | 176 | 526 | 1,754 | HAM10000 1,107, ISIC 512, Fitzpatrick17k 83, PAD-UFES-20 52 |
| nail_psoriasis | 1,239 | 207 | 619 | 2,065 | SkinDiseaseClassification 2,065 |
| nevus | 1,609 | 268 | 806 | 2,683 | ISIC 1,836, HAM10000 604, PAD-UFES-20 243 |
| seborrheic_keratosis | 1,683 | 282 | 842 | 2,807 | ISIC 1,476, HAM10000 1,097, PAD-UFES-20 234 |
| vitiligo | 1,181 | 197 | 591 | 1,969 | SkinDiseaseClassification 1,666, SkinDiseaseBD 303 |
| **Total** | **10,331** | **1,724** | **5,161** | **17,216** | |

The split is 60.0% / 10.0% / 30.0%, as required by the course.

### Photo domain per class

Clinical photos are scarce exactly where the risk is highest:

| Class | Clinical photos | Dermoscopy | Clinical share |
|---|---|---|---|
| melanoma | 135 | 1,619 | 7.7% |
| nevus | 243 | 2,440 | 9.1% |
| seborrheic_keratosis | 234 | 2,573 | 8.3% |
| bcc | 1,101 | 1,618 | 40.5% |
| acne, eczema, nail_psoriasis, vitiligo | all | none | 100% |

Clinical images per split: melanoma 81 / 14 / 40, nevus 145 / 24 / 74, seborrheic keratosis 139 / 24 / 71 (train / val / test).

### Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Collect | `download_datasets.py`, `isic_remaining.py`; PAD-UFES-20 downloaded manually, then `scripts/prepare_pad_ufes.py`; `scripts/download_fitzpatrick_clinical.py`; other sources manually | raw images in `data/raw/` |
| 2. Manifest, dedupe, cluster vitiligo | `src/data/build_manifest.py`, `src/data/dedupe.py`, `src/data/cluster_vitiligo.py` | `data/manifest_deduped.csv` (15,503 curated images before the clinical sources were added) |
| 3. Add clinical data and split | `scripts/add_clinical.py` | `data/splits_v2/{train,val,test}.csv`, `data/manifest_v2.csv`, `data/splits_v2/clinical_report.txt` |
| 4. Pack | `scripts/make_split_manifest.py`, `scripts/pack_dataset.py`, `scripts/make_packed_splits.py` | `data/processed/skin_256_v2.zip` and `data/splits_packed_v2/*.csv` |

`scripts/add_clinical.py` merges PAD-UFES-20 and the Fitzpatrick17k subset with the curated manifest, removes near-duplicates again (perceptual hash, Hamming distance <= 2, images with conflicting labels dropped) and **re-splits everything** so that old and new images are mixed consistently. `src/data/split.py` uses the same 60/10/30 ratios and class-and-domain stratification.

**Split:** stratified by class **and** photo domain, grouped so that no group is split across train/val/test. A group is a patient where the source provides patient IDs (SkinDisNet, PAD-UFES-20), a lesion for HAM10000, a visual cluster for vitiligo, and otherwise a single image. ISIC and HAM10000 share image IDs, so an ISIC image is put in the same group as its HAM10000 copy. `add_clinical.py` checks that file paths are unique and that no group appears in more than one split.

**Packed data:** training uses a single 256 px archive instead of tens of thousands of full-size files. Images are resized with the shorter side at 256 px and never upscaled, and phone-rotation (EXIF) metadata is applied.

### Getting the data

```bash
pip install -r requirements-dev.txt          # includes dvc[s3]
```

Add the Hugging Face S3 credentials to `~/.aws/credentials`:

```ini
[hf]
aws_access_key_id = <your HFAK key>
aws_secret_access_key = <your secret>
```

and `~/.aws/config`:

```ini
[profile hf]
region = us-east-1
endpoint_url = https://s3.hf.co/Raniabo
s3 =
    addressing_style = path
```

then point DVC at the bucket (local config, not committed):

```bash
dvc remote modify --local hf endpointurl https://s3.hf.co/Raniabo
dvc remote modify --local hf region us-east-1
dvc remote modify --local hf profile hf
```

Pull the packed training archive and unzip it:

```bash
dvc pull data/processed/skin_256_v2.zip.dvc
unzip -q data/processed/skin_256_v2.zip -d data/packed_v2   # add /packed_v2 to data/.gitignore
```

Only run a bare `dvc pull` if you need to rebuild the dataset from the raw images, because it downloads the full raw folder (about 18 GB).

## Training

```bash
# final recipe, on the packed 256 px images (v2 data)
python -m entrypoint.train --backbone resnet50 --clinical-oversample 1 --seed 42 \
    --run-name resnet50-clinical-os1-seed42 \
    --data-dir data/splits_packed_v2 --image-root data/packed_v2

# EfficientNet-B0 ablation: same settings, different backbone
python -m entrypoint.train --backbone efficientnet_b0 --seed 42 \
    --data-dir data/splits_packed_v2 --image-root data/packed_v2
```

Options: `--backbone` (`efficientnet_b0` or `resnet50`), `--epochs` (15), `--batch-size` (32), `--lr` (1e-4), `--seed` (42), `--num-workers` (2), `--checkpoint-dir` (`checkpoints`), `--run-name` (MLflow run name), `--clinical-oversample` (1 = off; N draws clinical photos of classes that also have dermoscopy images N times more often), `--tiebreak-eps` (0.005).

| Setting | Value |
|---|---|
| Backbone | ResNet50 (`IMAGENET1K_V2`), final model; EfficientNet-B0 (`IMAGENET1K_V1`) as the comparison |
| Input | 224 x 224, ImageNet mean/std normalisation |
| Loss | Cross-entropy with class weights computed from effective sample counts in the training split |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4, cosine schedule |
| Augmentation (train only) | resize 256, random-resized crop (scale 0.8-1.0), flips, rotation +-20 degrees, light colour jitter. Vitiligo uses a tighter crop (scale 0.5-1.0). |
| Evaluation transform | resize 256, centre crop 224 |
| Checkpoint rule | best validation macro-F1; epochs within 0.005 of the best count as tied and the one with the lowest validation loss is saved. Saved as a dict with `state_dict`, `classes`, `backbone`, `img_size`, and uploaded to MLflow as an artifact |
| Final models | 3 seeds (42, 1, 2) of ResNet50, clinical oversampling off |

Colour jitter is deliberately light because colour carries diagnostic information (for example melanoma variegation).

### Training on Kaggle

The models were trained on a Kaggle GPU (about 65 s per epoch for EfficientNet-B0 and about 130 s for ResNet50 on the packed data). In the notebook:

1. Add the Hugging Face and DagsHub credentials as Kaggle Secrets and enable Internet.
2. Write the AWS credentials/config files from the secrets, then clone this repo and `pip install "dvc[s3]" mlflow scikit-learn`. Torch and torchvision are already installed on Kaggle.
3. `dvc pull data/processed/skin_256_v2.zip.dvc`, then unzip to `/tmp/skin_v2`.
4. Set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` from the secrets.
5. Run `python -m entrypoint.train --data-dir data/splits_packed_v2 --image-root /tmp/skin_v2 --checkpoint-dir /kaggle/working/ckpt --run-name <unique name>`.

Files in `/kaggle/working` disappear when the Kaggle session is reset. The best checkpoint is also stored as an MLflow artifact, so it can be downloaded from the run page on DagsHub. Never print or commit tokens.

## Reproducibility

- **Seeds:** Python, NumPy, PyTorch and CUDA are seeded from `--seed`, and cuDNN runs in deterministic mode.
- **Environment is recorded:** every run logs the `git_commit`, `torch` version and `gpu` as MLflow tags, and the full `pip freeze` as an artifact.
- **Data is versioned:** the exact training archive is identified by the hash in `data/processed/skin_256_v2.zip.dvc`, and the splits are committed.
- **Fixed class order:** `src/classes.py` holds the single class list, and the checkpoint stores it. Evaluation refuses a checkpoint whose class order differs.
- **Observed:** re-running the baseline on Kaggle reproduced the same per-epoch validation metrics.

Exact numbers can still differ across GPU types or library versions, which is why the environment is logged with each run.

## Evaluation

```bash
# sanity check on validation: should match the checkpoint's best val macro-F1
python -m entrypoint.evaluate --checkpoint models/resnet50_seed42.pt --split val \
    --data-dir data/splits_packed_v2 --image-root data/packed_v2 --out-dir reports/val_seed42

# final numbers, once per final model
python -m entrypoint.evaluate --checkpoint models/resnet50_seed42.pt --split test \
    --data-dir data/splits_packed_v2 --image-root data/packed_v2 --out-dir reports/test_seed42 --log-mlflow
```

The default split is `val` on purpose: use `test` only for final numbers and never to choose hyper-parameters or checkpoints. Add `--tencrop` for 10-crop test-time augmentation (not used for the final numbers).

Files written to `--out-dir` (default `reports/<split>`):

| File | Contents |
|---|---|
| `metrics.json` | accuracy, macro-F1, balanced accuracy, melanoma recall and precision, false-positive rate, calibration error (ECE), accuracy per domain |
| `per_class.csv` | precision, recall, F1, support, false positives, false-positive rate per class |
| `confusion_matrix.csv` / `.png` | counts and row-normalised matrix (rows = true class, columns = predicted class) |
| `per_source.csv` | recall per (source dataset, class), to spot dataset shortcuts |
| `per_domain.csv` | recall per (dermoscopy or clinical photo, class) with 95% Wilson intervals |
| `threshold_sweep.csv` / `.png` | coverage, accuracy and precision if low-confidence predictions are rejected |
| `predictions.csv` | one row per image with the prediction, confidence and all probabilities |

`--log-mlflow` also uploads these as an evaluation run named `eval-<split>-<checkpoint name>`.

### Ensemble and "uncertain" threshold

`scripts/ensemble_threshold.py` works from the `predictions.csv` files above, so it needs no GPU. It keeps validation and test apart:

```bash
# 1) validation: compare single model vs ensemble, choose the threshold, write chosen.json
python scripts/ensemble_threshold.py val --target-precision 0.95 --out-dir reports/ensemble_val \
    --preds reports/val_seed42/predictions.csv reports/val_seed1/predictions.csv reports/val_seed2/predictions.csv

# 2) test: apply chosen.json once, change nothing
python scripts/ensemble_threshold.py test --config reports/ensemble_val/chosen.json --out-dir reports/ensemble_test \
    --preds reports/test_seed42/predictions.csv reports/test_seed1/predictions.csv reports/test_seed2/predictions.csv
```

The test run reports metrics with and without the threshold, per-class false positives before and after, a confusion matrix with an extra "uncertain" column, and accuracy per domain. The chosen setting (`mode: ensemble`, `threshold: 0.59`) is stored in `docs/chosen.json`.

## API

```bash
curl -X POST http://localhost:8000/predict -F "file=@lesion.jpg"
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | status, `mode` (`real` or `dummy`), the model summary, the list of loaded checkpoint files and the "uncertain" threshold |
| `POST` | `/predict` | Upload one JPEG or PNG (max 10 MB, HEIC is not supported, convert it to JPG); returns the answer and all probabilities |
| `GET` | `/metrics` | Prometheus-format metrics |
| `GET` | `/docs` | Interactive OpenAPI docs |

**The final model is the 3-seed ResNet50 ensemble.** The API loads the three checkpoints, runs the same preprocessing for each, takes the softmax of every model and averages the three probability vectors. If the highest averaged probability is below the threshold (default **0.59**, chosen on the validation split), the answer is `"uncertain"` instead of a class.

Response from `/predict` (illustrative values, an uncertain answer):

```json
{
  "prediction": "uncertain",
  "confidence": 0.50,
  "probabilities": { "acne": 0.00, "bcc": 0.04, "eczema": 0.00, "melanoma": 0.50,
                     "nail_psoriasis": 0.00, "nevus": 0.35, "seborrheic_keratosis": 0.10, "vitiligo": 0.01 },
  "message": "Not confident enough, please see a doctor",
  "model": "resnet50 ensemble (3 models)",
  "models": ["resnet50_seed42.pt", "resnet50_seed1.pt", "resnet50_seed2.pt"],
  "mode": "real",
  "inference_ms": 230.0,
  "disclaimer": "This is not a medical diagnosis. Consult a doctor."
}
```

When the model is confident, `prediction` is the class name and `message` is `null`. The `probabilities` and `confidence` are always returned, so the most likely class can still be seen for an "uncertain" answer.

| Environment variable | Default | Meaning |
|---|---|---|
| `MODEL_PATHS` | unset (dummy mode) | comma-separated checkpoint files; `MODEL_PATH` (a single file) still works |
| `UNCERTAIN_THRESHOLD` | `0.59` | below this averaged top probability the answer is "uncertain" |
| `MAX_UPLOAD_MB` | `10` | maximum upload size |

Wrong file types, files over the size limit and corrupted images return HTTP 400. Phone-photo rotation (EXIF) is applied before the transform, and preprocessing is otherwise the same as in evaluation (resize 256, centre crop 224, ImageNet normalisation). On a CPU in Docker one prediction takes about 250 ms (about 230 ms of it is the three models).

`/metrics` includes `predict_requests_total`, `predict_latency_seconds`, `predictions_total` (top-1 class per request, also for "uncertain" answers), `uncertain_predictions_total` and `prediction_confidence`.

## Docker and monitoring

The image is CPU-only and does not contain the models. Pull them with DVC (see above), then mount `./models` and pass the paths:

```bash
make docker-build      # docker build -t skin-api .
make docker-run        # mounts ./models read-only and sets MODEL_PATHS to the three ResNet50 files
```

or with Compose (adds a health check and restart policy; `UNCERTAIN_THRESHOLD` is set in `docker-compose.yml`):

```bash
docker compose up --build      # or: make compose-up / make compose-down
```

Then open `http://localhost:8000/docs`. As with a local run, check `/health`: `"mode": "dummy"` would mean no model was loaded.

`/metrics` exposes the application counters listed in the API section plus the standard Prometheus process and runtime metrics. A Prometheus/Grafana stack is not part of this repository yet.

`make help` lists all shortcuts (`lint`, `test`, `run`, `docker-build`, `docker-run`, `compose-up`, `compose-down`).

## Experiment tracking (MLflow + DagsHub)

Shared tracking server: `https://dagshub.com/iremkalinsazlioglu/skin-condition-mlflow.mlflow`

Setup (once per person):

1. Create a free DagsHub account and ask the repo owner for collaborator access.
2. In DagsHub: **Settings → Tokens → Generate New Token**. Copy it immediately.
3. Set these environment variables (PowerShell):

```powershell
$env:MLFLOW_TRACKING_URI="https://dagshub.com/iremkalinsazlioglu/skin-condition-mlflow.mlflow"
$env:MLFLOW_TRACKING_USERNAME="<your DagsHub username>"
$env:MLFLOW_TRACKING_PASSWORD="<your token>"
```

**Never commit tokens or put them in code.** Without these variables, tracking falls back to a local `mlflow.db`, and the run will not be visible to the team.

Conventions:

- **Experiment:** `skin-condition-classifier`; **run names** like `efficientnet_b0-seed42`, `resnet50-seed42`
- **Metrics, every epoch:** `train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_macro_f1`, and `recall_<class>` for each class
- **Params:** `backbone`, `epochs`, `batch_size`, `lr`, `optimizer`, `scheduler`, `class_weighted`, `pretrained`, `seed`, `num_classes`
- **Tags:** `git_commit`, `torch`, `gpu`
- **Artifacts:** `pip_freeze.txt`, the best checkpoint, and evaluation reports

Smoke test the connection: `python -m scripts.log_dummy_run` (delete the `dummy-run` afterwards).

## Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) runs on pushes and pull requests to `main`:

1. `ruff check .`
2. `pytest` (API, class list, data splits, model builder; offline, no pretrained downloads)
3. `docker build` of the API image, only if the first two pass

Run the same checks locally before every push: `ruff check .`, then `pytest`.

## Project structure

```
skin-condition-classifier/
├── .github/workflows/ci.yml       # ruff, pytest, docker build
├── .dvc/                          # DVC remote config (Hugging Face bucket)
├── api/
│   ├── main.py                    # FastAPI: /health, /predict (uncertain answer), /metrics
│   └── model_loader.py            # loads the checkpoints, averages them (dummy fallback for CI)
├── configs/config.yaml            # early defaults, not read by the code (see train.py arguments)
├── data/
│   ├── raw.dvc                    # full raw images (DVC pointer)
│   ├── processed/skin_256_v2.zip.dvc  # packed 256 px training archive (DVC pointer)
│   ├── splits_v2/                 # train/val/test CSVs (60/10/30) and clinical_report.txt
│   └── splits_packed_v2/          # same splits, paths inside the packed archive
├── docs/                          # result tables kept in git (before/after, chosen threshold)
├── entrypoint/
│   ├── train.py                   # train one backbone, log to MLflow
│   └── evaluate.py                # metrics, confusion matrix, per-source, per-domain, threshold sweep
├── scripts/
│   ├── add_clinical.py            # merge clinical photos, dedupe, 60/10/30 split
│   ├── prepare_pad_ufes.py        # PAD-UFES-20 metadata to a clean CSV
│   ├── download_fitzpatrick_clinical.py
│   ├── pack_dataset.py            # resize + zip images
│   ├── make_split_manifest.py     # merge splits into one manifest for packing
│   ├── make_packed_splits.py      # write split CSVs for the packed archive
│   ├── ensemble_threshold.py      # seed ensemble + "uncertain" threshold (val chooses, test applies)
│   └── log_dummy_run.py           # MLflow connection test
├── src/
│   ├── classes.py                 # the 8 class names, fixed order
│   ├── model.py                   # build_model(backbone, num_classes, pretrained)
│   ├── tracking.py                # init_tracking() for MLflow
│   └── data/                      # build_manifest, dedupe, cluster_vitiligo, split, dataset, transforms
├── tests/                         # pytest suite
├── notebooks/                     # exploratory data analysis (not linted)
├── download_datasets.py           # data download helpers
├── isic_remaining.py
├── fitzpatrick17k.csv             # skin-tone metadata, for fairness analysis
├── Dockerfile  docker-compose.yml  Makefile
├── requirements-prod.txt          # API / Docker
├── requirements-dev.txt           # training, evaluation, tests, DVC
├── ruff.toml  pytest.ini
└── status.md                      # working notes
```

## Limitations

- **Not a medical device.** No regulatory clearance or clinical validation. "Uncertain" means "ask a doctor", not "healthy".
- **The photo-type gap is reduced, not closed.** Clinical photos make up only 7.7% of melanoma, 9.1% of nevus and 8.3% of seborrheic keratosis images; the rest are dermoscopy. The test split has just 40 clinical melanoma, 74 nevus and 71 seborrheic keratosis images, so accuracy on phone photos of these classes has wide confidence intervals (see `per_domain.csv`). More clinical photos of these classes would help most.
- **Melanoma is still the weakest class.** Test recall is 0.741. With the "uncertain" option 21.9% of melanomas are referred and about 13.5% are still confidently labelled as something else. Most errors are melanoma / nevus / seborrheic keratosis confusions in dermoscopy images.
- **Residual leakage risk.** Several sources (ACNE04, DermNet eczema, SkinDiseaseBD, SkinDiseaseClassification, ISIC) do not expose patient or lesion identifiers, so photos of the same lesion or person may still land in different splits. Vitiligo was clustered by visual similarity to reduce this. PAD-UFES-20 images are grouped by patient.
- **DermNet watermark.** A visible watermark on some eczema images is a possible shortcut.
- **Dataset bias.** Age, geography and skin-tone distribution follow the source datasets. A skin-tone fairness analysis (DDI) was planned and has not been done.
- **Selection on validation.** The checkpoint, ensemble and threshold were chosen on the validation split, so validation scores are optimistic (macro-F1 0.9275 on validation, 0.9045 on test). The threshold reached its precision target on validation but not on test (0.935 vs 0.95).
- **Old-vs-new comparison.** The first model had been trained on many images that are in the new test split, so only PAD-UFES-20 and Fitzpatrick17k images give a fair before/after comparison.
- **Licences.** Some sources are restricted to non-commercial or academic use (ACNE04, Fitzpatrick17k, DDI) and the licences of several others were not verified. Check them before redistributing data or models.
- **Hyper-parameters were set by hand.** There was no automated search.

## Roadmap

- [x] Data pipeline, group-aware splits, DVC
- [x] Clinical photos added; 60/10/30 split stratified by class and domain
- [x] EfficientNet-B0 and ResNet50 trained with 3 seeds each, tracked in MLflow
- [x] Evaluation script with per-source and per-domain metrics
- [x] Seed ensemble, "uncertain" threshold chosen on validation, test evaluated once
- [x] API with real model loading, Docker, docker-compose, CI, `/metrics`
- [x] API loads the 3-checkpoint ensemble and returns "uncertain" below 0.59
- [ ] More clinical photos of melanoma, nevus and seborrheic keratosis
- [ ] Hyper-parameter search with Optuna (nested MLflow runs)
- [ ] MLflow Model Registry; API loads the champion model from the registry
- [ ] DDI skin-tone fairness analysis
- [ ] Grad-CAM visualisations
- [ ] Error-driven retraining: review misclassified uploads, add the corrected ones to the training data
- [ ] Monitoring dashboard (Prometheus/Grafana)

## Team

- **Rania Benounane**: data and model
- **İrem Kalınsazlıoğlu**: MLOps and infrastructure