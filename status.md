# Project status — Dec 13, 2026 (final week; due Monday Dec 14)

## Done
- Data v2: 17,216 curated images, 9 sources, two domains (dermoscopy 8,250 / clinical photos 8,966)
- Clinical photos added (PAD-UFES-20 1,373, Fitzpatrick17k Atlas subset 340) to fix the dermoscopy-vs-phone-photo gap
- Split: **60 / 10 / 30** (10,331 / 1,724 / 5,161), grouped by patient/lesion/cluster, stratified by class and domain
- Trained EfficientNet-B0 and ResNet50, 3 seeds each, all tracked in MLflow (DagsHub); checkpoints stored as MLflow artifacts
- Final model: **ensemble of 3 ResNet50 seeds** (val macro-F1 0.9275, test macro-F1 0.9045, test accuracy 0.897, ECE 0.006)
- **"Uncertain" threshold 0.59** (chosen on val): test wrong answers 530 -> 309 (-42%), 91.6% of images answered, accuracy on answered 0.935
- Test split evaluated once; confusion matrix with an "uncertain" column, per-class and per-domain tables saved
- CI, Docker, FastAPI serving the ensemble with an "uncertain" answer (threshold 0.59), `/metrics`

## Open (as of Dec 13)
- [x] API serves the 3-checkpoint ensemble with the "uncertain" answer, EXIF fix and `/metrics` counters (İrem; CI green, about 250 ms per prediction on CPU in Docker)
- [x] Models in DVC (`models.dvc`; `dvc pull models.dvc` gives `resnet50_seed{42,1,2}.pt`)
- [ ] End-to-end test through the real API with a clinical melanoma photo and a few dermoscopy images
- [ ] Monday presentation (Dec 14): confusion matrix, recall per class, false positives before/after, honest limits

## Locked decisions
- Final backbone ResNet50 (all 3 seeds beat all 3 EfficientNet-B0 seeds on validation); selection rule: mean validation macro-F1
- Checkpoint per run: best validation macro-F1, ties within 0.005 broken by lowest validation loss
- Ensemble and threshold chosen on validation, applied once to test (`docs/chosen.json`: mode ensemble, threshold 0.59). **Do not change after seeing test numbers.**
- 10-crop TTA not used for the final numbers
- Class order is fixed alphabetically in `src/classes.py`

## Known limitations
- Clinical photos are only ~8% of melanoma / nevus / seborrheic keratosis images; the test split has 40 clinical melanoma images, so per-domain recall has wide intervals
- Melanoma test recall 0.741 (0.646 strict after the threshold, 0.865 if "uncertain" counts as referred to a doctor)
- Threshold reached its precision target on validation (0.95) but not on test (0.935)
- DermNet watermark on eczema images; some sources have no patient IDs (residual leakage risk)
- DDI fairness check, Grad-CAM, Optuna and the model registry were not done
- Fitzpatrick17k: only 340 of the targeted 1,234 images could be downloaded (dead links)
- Licences: ACNE04, Fitzpatrick17k and DDI are academic / non-commercial; several others not verified