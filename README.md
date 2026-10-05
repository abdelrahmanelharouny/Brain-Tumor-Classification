# Brain Tumor MRI Classification

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-1976D2?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-3DA639?style=flat-square)
![Reproducible](https://img.shields.io/badge/Seeds-42%20fixed-8A2BE2?style=flat-square)

> **SVM · Neural Network · XGBoost** under a rigorous, leak-free evaluation protocol —
> with exact McNemar tests, Friedman statistics, paired bootstrap CIs, duplicate-leakage
> audits, and a ResNet50 baseline for context.

Binary classification of **5,000 Kaggle MRI scans** (3,000 tumor / 2,000 healthy), rebuilt
from the ground up to publication-grade standards: the original notebook's task and model
families are kept, but every methodological weakness — single split, no significance
testing, uninformative HSV features, hidden duplicate leakage — is replaced with a
defensible, measurable fix.

**Headline result:** the tuned RBF-SVM reaches **0.980 accuracy / 0.998 ROC-AUC** on a
held-out test set of 1,000 images — statistically indistinguishable from a frozen
ResNet50 transfer-learning baseline (0.978 / 0.996) at a fraction of the training cost.

---

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Key Results](#key-results)
- [Why This Project Is Different](#why-this-project-is-different)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Statistical Significance](#statistical-significance)
- [Feature Ablations](#feature-ablations)
- [Explainability](#explainability)
- [Classical vs Deep Learning](#classical-vs-deep-learning)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results Artifacts](#results-artifacts)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## Pipeline Overview

| Stage | What happens | Guardrail |
|---|---|---|
| **1 · Data loading** | 5,000 MRI images indexed; filename source-pattern tags recorded | Source-vs-label confounder check |
| **2 · Data audit** | dHash near-duplicate grouping (union-find), color & size sanity | 37.9% of images in duplicate groups quantified |
| **3 · Preprocessing** | Grayscale → 128×128 (INTER_AREA) → per-image standardization → optional CLAHE | Toggleable, cache-keyed |
| **4 · Feature extraction** | Intensity (74) + GLCM (24) + LBP (10) + HOG (324) = **432 dims**, disk-cached | ~9 min for the full corpus, once |
| **5 · Split & protocol** | Stratified 80/20 holdout touched **once**; repeated 5×3 CV inside training | Shared folds across all models |
| **6 · Model zoo** | LR, linear/RBF SVM, RandomForest, XGBoost, compact NN — leak-free pipelines | Scaler/PCA refit inside every fold |
| **7 · Statistical testing** | Exact McNemar (pairwise), Friedman + Wilcoxon post-hoc, bootstrap CIs | Evidence, not vibes |
| **8 · Explainability** | Permutation importance, SHAP, misclassified-image gallery | Full artifact export |

<p align="center">
  <img src="assets/diagram_pipeline.png" alt="Pipeline architecture" width="820">
</p>

---

## Key Results

| Model | Test accuracy | Sensitivity | Specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **SVM RBF (tuned)** | **0.980** | 0.987 | **0.970** | **0.998** | 0.998* |
| **XGBoost (tuned)** | 0.979 | **0.990** | 0.963 | 0.996 | — |
| **XGBoost** | 0.978 | 0.985 | 0.968 | 0.996 | **0.998** |
| **ResNet50 baseline** | 0.978 | 0.983 | 0.970 | 0.996 | — |
| RandomForest | 0.972 | 0.983 | 0.955 | 0.995 | 0.997 |
| SVM RBF | 0.975 | 0.982 | 0.965 | 0.995 | 0.996 |
| NN compact (64-32) | 0.966 | 0.973 | 0.955 | 0.993 | — |
| LogisticRegression | 0.943 | 0.953 | 0.928 | 0.976 | 0.981 |
| SVM linear | 0.886 | 0.907 | 0.855 | 0.949 | 0.962 |

\* best available reported value per model/config from `results/`.

**21 / 1,000** test errors for the final model — all exported to a full-resolution
[misclassified-image gallery](#explainability).

---

## Why This Project Is Different

Most Kaggle-style notebooks stop at a single train/test split and a number. This rebuild
was driven by a 12-point technical review of the original pipeline, and every fix is
**measured**, not asserted:

| # | Original issue | Fix implemented |
|---|---|---|
| 1 | Single split, single seed, no uncertainty | Repeated stratified 5-fold CV (×3) + single held-out test set |
| 2 | No significance testing | Exact **McNemar** + **Friedman** + paired **bootstrap CIs** |
| 3 | HSV histogram on grayscale MRI (99.2% dead dimensions) | Grayscale intensity stats, multi-scale GLCM, LBP, HOG — all ablatable |
| 4 | No preprocessing | Fixed resize, per-image standardization, toggleable CLAHE |
| 5 | Possible near-duplicate leakage | dHash duplicate audit + split-overlap quantification (32.4% of test) |
| 6 | Narrow metrics | Accuracy, balanced acc, sensitivity, specificity, F1, MCC, kappa, ROC-AUC, PR-AUC |
| 7 | Fixed 0.5 threshold | Isotonic calibration + Youden operating point on CV predictions |
| 8 | Overparameterized NN (1024 units on 23 inputs) | Compact 64-32 head: dropout + L2 + class weights + real early stopping |
| 9 | XGBoost untuned | Randomized search over 7 hyperparameters (40 iters, CV-scored) |
| 10 | No explainability | Permutation importance + SHAP + error gallery |
| 11 | No DL reference | Flag-guarded ResNet50 transfer-learning baseline |
| 12 | No reproducibility | Pinned versions, fixed seeds, machine-readable exports, FAST_MODE |

---

## Dataset

- **Source:** Kaggle — `murtozalikhon/brain-tumor-multimodal-image-ct-and-mri` (MRI subset)
- **Size:** 5,000 images — 3,000 tumor / 2,000 healthy (60/40 prevalence retained)
- **Median resolution:** 512 × 512 · modality sanity flags: 17 / 5,000

<p align="center">
  <img src="assets/fig_sample_grid.png" alt="Sample grid" width="820">
</p>

**Duplicate audit (the leak nobody reports):**

- 614 near-duplicate groups (dHash, Hamming ≤ 6) covering **1,896 / 5,000 images (37.9%)**
- **324 test images (32.4%)** share a near-duplicate with the training partition —
  the *maximum* accuracy inflation the image-level split can induce, reported alongside
  every headline number. A grouped-split harness is included for conservative re-runs.

---

## Methodology

**Leak-free by construction.** Every scaler, PCA, and calibration lives *inside* the
scikit-learn `Pipeline`, refit per CV fold. All model selection, tuning, and threshold
choice happen inside the 4,000-image training partition; the 1,000-image test set is
touched exactly once per final model.

**Protocol:** `RepeatedStratifiedKFold(n_splits=5, n_repeats=3)` with a **shared** CV
object across all models (required for the Friedman test) · 2,000-resample paired
bootstrap CIs · seeds fixed at 42 for `random`, `numpy`, and `tensorflow`.

**Feature blocks (all ablatable):**

| Block | Dims | Content |
|---|---:|---|
| intensity | 74 | 64-bin histogram + stats + percentiles |
| glcm | 24 | contrast/homogeneity/energy/correlation × distances {1,2,4} × 4 angles, mean+std |
| lbp | 10 | uniform LBP histogram (P=8, R=1) |
| hog | 324 | 9 orientations, 16×16 cells, L2-Hys |
| legacy | 516 | exact original HSV+GLCM representation, kept for controlled comparison |

---

## Results

### Repeated CV (training partition, identical folds)

| Model | CV accuracy | CV ROC-AUC | Fit time |
|---|---:|---:|---:|
| XGBoost | 0.9757 ± 0.0033 | 0.9965 ± 0.0020 | 78.6 s |
| RandomForest | 0.9725 ± 0.0036 | 0.9954 ± 0.0019 | 77.5 s |
| SVM RBF | 0.9723 ± 0.0057 | 0.9951 ± 0.0020 | 16.1 s |
| LogisticRegression | 0.9444 ± 0.0083 | 0.9803 ± 0.0051 | 4.2 s |
| SVM linear | 0.9033 ± 0.0078 | 0.9601 ± 0.0055 | 155.3 s |

<p align="center">
  <img src="assets/fig_roc_pr.png" alt="ROC and PR curves" width="820">
</p>

---

## Statistical Significance

**Exact McNemar (test set, threshold 0.5)** — the paired test on discordant pairs:

| Comparison | A right / B wrong | B right / A wrong | p-value |
|---|---:|---:|---:|
| SVM_rbf vs XGBoost | 7 | 10 | **0.629** |
| SVM_rbf vs RandomForest | 10 | 7 | **0.629** |
| RandomForest vs XGBoost | 2 | 8 | **0.109** |
| SVM_linear vs XGBoost | 5 | 97 | 3.5e-23 |
| LogisticRegression vs XGBoost | 7 | 42 | 3.6e-07 |

> The top three models are **statistically inseparable** — the "best model" is a cluster,
> and rankings inside it are noise. Friedman confirms heterogeneity overall
> (χ² = 54.52, p = 4.1e-11); post-hoc Wilcoxon (Bonferroni) mirrors the picture.

**Paired bootstrap 95% CIs (2,000 resamples):**

<p align="center">
  <img src="assets/chart_bootstrap_ci.png" alt="Bootstrap CIs" width="760">
</p>

---

## Feature Ablations

RandomForest on identical folds — what actually drives performance:

| Feature set | Dims | CV ROC-AUC | Test AUC |
|---|---:|---:|---:|
| **full_stack (upgraded)** | 432 | **0.996 ± 0.002** | 0.996 |
| legacy (HSV + 1-offset GLCM) | 516 | 0.995 ± 0.001 | 0.997 |
| texture_all (GLCM+LBP+HOG) | 358 | 0.994 ± 0.001 | 0.991 |
| hog_only | 324 | 0.990 ± 0.003 | 0.988 |
| intensity_only | 74 | 0.988 ± 0.003 | 0.994 |
| glcm_only | 24 | 0.985 ± 0.003 | 0.987 |
| lbp_only | 10 | 0.962 ± 0.007 | 0.965 |

<p align="center">
  <img src="assets/fig_ablation.png" alt="Ablation" width="700">
</p>

The upgraded stack wins CV AUC with **84 fewer dimensions** than the legacy block —
and every dimension has a stated physical meaning.

---

## Explainability

- **Permutation importance** — near-zero per-block drops = inter-block *redundancy*
  (blocks overlap; the model absorbs shuffles). Reported as the redundancy finding it is.
- **SHAP** (TreeExplainer on tuned XGBoost) — per-patient feature attribution.
- **Error gallery** — all 21 test failures rendered at full resolution with true label,
  predicted probability, and source family: the fastest route to a clinical conversation.

<p align="center">
  <img src="assets/fig_error_gallery.png" alt="Error gallery" width="820">
</p>

**Calibration + thresholds:** isotonic calibration (3-fold internal CV) with Youden
operating points priced on CV predictions — e.g. RBF-SVM at threshold 0.720 trades
1 pt of sensitivity for +2 pt specificity (0.968 → 0.980). The trade is made explicit,
never hidden behind a fixed 0.5.

<p align="center">
  <img src="assets/fig_calibration.png" alt="Calibration" width="440">
</p>

---

## Classical vs Deep Learning

| | Classical stack (this repo) | Frozen ResNet50 baseline |
|---|---|---|
| Best test accuracy | **0.980** | 0.978 |
| Best test ROC-AUC | **0.998** | 0.996 |
| Training cost | seconds–minutes on CPU | ~2.5 min on T4 GPU |
| Explainability | SHAP + named features | Grad-CAM (roadmap P4) |
| Retraining loop | sub-minute | GPU session |

Within the McNemar inseparability band, learned representations add **nothing measurable
on this split** — so the classical stack is the rational default, with deep learning
promoted only if external validation says otherwise.

---

## Project Structure

```text
.
├── brain-tumor-mri-classification.ipynb   # the entire pipeline (single notebook)
├── results/                               # auto-generated artifacts (CSV/JSON/PNG)
│   ├── environment.json                   # pinned versions + CONFIG snapshot
│   ├── dataset_index.csv                  # per-image index w/ source + dup tags
│   ├── data_audit.json / split_audit.json
│   ├── cv_model_comparison.csv
│   ├── test_metrics_threshold050.csv
│   ├── mcnemar_tests.csv / wilcoxon_posthoc.csv / bootstrap_cis.csv
│   ├── calibration_thresholds.csv
│   ├── ablation_feature_blocks.csv
│   ├── per_source_performance.csv
│   ├── cnn_baseline_metrics.csv
│   ├── results_summary.json
│   └── fig_*.png                          # all diagnostic figures
├── feature_cache/                         # cached feature matrices (.npz)
└── README.md
```

---

## Installation

```bash
# Python 3.10+ (reference run: 3.13.15 on Kaggle)
pip install kagglehub numpy pandas scikit-learn xgboost tensorflow \
            opencv-python scikit-image scipy matplotlib
```

The dataset is pulled automatically via `kagglehub` on first run; or point
`CONFIG["DATA_DIR"]` at a local copy of the MRI folder.

## Usage

Open the notebook and **Run All**. Execution order matters; sections are numbered.

| Run mode | Setting | Cost |
|---|---|---|
| Full-quality (reference) | `FAST_MODE = False` | < 1 h CPU (+ GPU if `RUN_CNN`) |
| Smoke run | `FAST_MODE = True` | ~3 min |
| Include ResNet50 baseline | `RUN_CNN = True` | ~15–30 min on GPU |

Everything lands in `results/` — tables, figures, and the consolidated
`results_summary.json`.

## Configuration

All knobs live in one dictionary (Section 1 of the notebook):

```python
CONFIG = {
    "KAGGLE_DATASET": "murtozalikhon/brain-tumor-multimodal-image-ct-and-mri",
    "IMG_SIZE": 128,            # fixed resize for feature extraction
    "APPLY_CLAHE": True,        # toggleable preprocessing stage
    "RANDOM_STATE": 42,         # seeds random / numpy / tensorflow
    "TEST_SIZE": 0.20,          # held-out fraction (touched once per final model)
    "N_CV_FOLDS": 5,            # folds per repetition
    "N_CV_REPEATS": 3,          # 15 fold-scores per model
    "N_BOOTSTRAP": 2000,        # paired bootstrap resamples
    "NEAR_DUP_THRESHOLD": 6,    # dHash Hamming distance for duplicate grouping
    "FAST_MODE": False,         # smoke run (same methodology, coarser uncertainty)
    "RUN_CNN": True,            # Section 9 ResNet50 baseline (GPU)
    "RESULTS_DIR": "results",
    "CACHE_DIR": "feature_cache",
}
```

## Results Artifacts

Every table and figure is generated mechanically from the exports in `results/` —
the manuscript writes itself. Start with `results_summary.json` for the headline
package (best CV model, test metrics, bootstrap CIs, ablation, leakage bound).

## Limitations

- **No patient identifiers** → patient-level generalization cannot be estimated;
  the duplicate audit bounds but cannot remove this threat.
- **Source–label confounding** → per-source metrics are undefined in this collection;
  an external validation set is the clean remedy.
- **Thresholds priced, not prescribed** → the Youden point is a statistical convention;
  a prospective operating point needs clinical cost input.
- **Single dataset, single prevalence** → precision shifts with deployment prevalence;
  PR curves and calibration are the prevalence-robust views.

## Roadmap

| Phase | Theme | Gate to advance |
|---|---|---|
| **P0–P1 (done)** | Leak-free protocol + attribution + calibration | Numbers frozen as pre-registered baseline |
| **P2** | External validation (patient-disjoint, multi-source) | AUC drop vs in-distribution understood |
| **P3** | Deep route done right (fine-tuned encoders, patient-level CV) | Beats classical beyond the CI band externally |
| **P4** | Grad-CAM overlays, ONNX + FastAPI serving, drift monitoring | Prospective operating point clinically approved |

## License

Released under the [MIT License](LICENSE). The dataset is governed by its Kaggle
collection terms — cite the original dataset authors for any derivative work.
