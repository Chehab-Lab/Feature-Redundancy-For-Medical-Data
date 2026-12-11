# How Many Dimensions Does a Medical Foundation-Model Embedding Need?

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Datasets on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-chehablab-yellow.svg)](https://huggingface.co/chehablab)

Official code for **Diffuse Signal and High Redundancy Across Eight Imaging Tasks**: an analysis of how the task signal is spread over the dimensions of frozen medical foundation-model embeddings, and **PC-SNR**, a training-free score that predicts how well frozen features will perform on a new task.

## Authors

- **Ahmad Mustapha**
- **Ali Chehab**

## Abstract

Frozen foundation-model (FM) embeddings are the default input to lightweight classifiers in medical imaging, yet it is unclear how the task signal is spread over their dimensions. We study five frozen encoders (DINOv3, ViT, BiomedCLIP, RAD-DINO, CLIP) on eight medical datasets covering ultrasound, MRI, radiography, OCT, endoscopy, dermatology, cytology and histopathology, with an XGBoost probe under repeated patient-level cross-validation.

Across all 40 encoder–dataset pairs, the discriminative signal is **diffuse** (almost every dimension beats a label-permutation baseline, and no small set of dimensions holds most of it) and the embeddings are **highly redundant** (90% of the variance lies in 7–24% of the dimensions, and 100 random dimensions cost only about 3 AUC points). XGBoost gain is the best feature selector at every budget, while a label-free PCA-loading ranking is no better than random. Building on these findings, **PC-SNR** sums the squared above-chance class separability of the principal components. Without training a classifier, it ranks encoders within a dataset on par with LogME and, unlike existing transferability estimators, is also comparable across tasks (Spearman ρ = 0.95 with validation AUC over all 40 pairs).

## Why PC-SNR?

- **Training-free**: computed directly on frozen features, with no classifier, no hyperparameter search and no cross-validation.
- **Comparable across tasks**: predicts not only which encoder to use, but also how well frozen features will perform on a new dataset.
- **Chance-corrected**: each component's separability is measured above a shuffled-label baseline, so noise does not inflate the score.
- **Fast**: one PCA and a few label permutations per encoder–dataset pair.

## Setup

```bash
pip install -r requirements.txt
```

All eight datasets are hosted on Hugging Face under [`chehablab`](https://huggingface.co/chehablab) and are downloaded on first use. Encoders and datasets are listed in [`config.json`](config.json). Three optional environment variables choose where downloads and caches go:

| Variable | Default | Content |
|---|---|---|
| `FRFMD_DATASETS_CACHE` | `datasets` | Hugging Face datasets |
| `FRFMD_MODELS_CACHE` | Hugging Face default | Encoder weights |
| `FRFMD_FEATURES_CACHE` | `feature_cache` | Extracted embeddings, one file per encoder, dataset, layer and seed |

Features are extracted once per encoder and dataset and reused by every analysis. A GPU is recommended for feature extraction and XGBoost; everything else runs on CPU.

## Usage

### Computing PC-SNR

```python
from transferability import pc_snr_score

# X: (n_images, n_features) frozen embeddings, y: class labels
score = pc_snr_score(X, y, variance=0.95, squared=True, aggregate="sum")
```

### Running the Analyses

Every analysis takes an encoder and a dataset id from `config.json`, loads the cached features, and saves one JSON file per run to `results_dir`, named `<analysis>__<encoder>__<dataset>__layer<l>__seed<s>.json`.

```python
import json
from transferability import transferability_analysis
from feature_analysis import xgb_score_analysis

config = json.load(open("config.json"))
encoders = [e["id"] for e in config["encoder"] if e["active"]]
datasets = [d["id"] for d in config["dataset"] if d["active"]]

for encoder_id in encoders:
    for dataset_id in datasets:
        # Ground truth: XGBoost validation AUC over 20 patient-level splits
        xgb_score_analysis(encoder_id, dataset_id, results_dir="results")
        # LogME, H-score, GBC, TransRate, NLEEP and the PC-SNR variants
        transferability_analysis(encoder_id, dataset_id, results_dir="results")
```

| Function | File | What it measures |
|---|---|---|
| `snr_analysis` | `feature_analysis.py` | Per-dimension SNR and its shuffled-label baseline |
| `pooled_snr_analysis` | `feature_analysis.py` | The same on patient-averaged features |
| `pca_score_analysis` / `pc_snr_analysis` | `feature_analysis.py` | Components for 90% variance, and their SNR |
| `xgb_score_analysis` | `feature_analysis.py` | XGBoost AUC and per-dimension gain |
| `xgb_pca_vs_snr_analysis` | `feature_analysis.py` | XGBoost on top PCA components vs. top-SNR dimensions |
| `feature_reduction` | `feature_reduction.py` | ΔAUC when keeping the top *k* dimensions by gain, SNR, PCA loading or at random |
| `transferability_analysis` | `transferability.py` | Training-free estimators and PC-SNR (80/90/95% variance, squared or not, sum or mean) |
| `probe_analysis` | `probe.py` | Linear probe with the regularisation tuned by nested cross-validation |

All supervised analyses use the same 20 splits (5 folds × 4 repeats), grouped by patient so that no patient appears in both training and validation. Results are reused when they already exist, so interrupted runs resume where they stopped.

## Encoders and Datasets

| Encoder | Hugging Face id |
|---|---|
| ViT-B/16 (ImageNet-21k) | `google/vit-base-patch16-224-in21k` |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` |
| DINOv3 ViT-B/16 | `facebook/dinov3-vitb16-pretrain-lvd1689m` |
| RAD-DINO | `microsoft/rad-dino` |
| BiomedCLIP | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |

| Dataset | Modality | Classes |
|---|---|---|
| NIHChestXR | X-ray | 15 |
| JCBTD | MRI T1c | 3 |
| PAD-UFES-20 | Clinical skin photography | 6 |
| OCT2017 | Retinal OCT | 4 |
| BUS-BRA | Breast ultrasound | 2 |
| SICAPv2 | H&E histopathology | 4 |
| C-NMC-2019 | Blood-cell microscopy | 2 |
| LIMUC | Colonoscopy | 4 |

## Project Structure

- `config.json`: encoders and datasets of the study
- `dataset.py`: loads each dataset from Hugging Face, with its labels and patient IDs
- `encoders.py`: loads the encoders and extracts the `[CLS]` embedding of any layer
- `metrics.py`: per-feature SNR, standardised PCA and PCA-loading scores
- `training.py`: patient-level repeated cross-validation splits and the XGBoost model
- `feature_analysis.py`: feature caching and the per-dimension analyses
- `feature_reduction.py`: top-*k* feature selection experiments
- `transferability.py`: LogME, H-score, GBC, TransRate, NLEEP and PC-SNR
- `probe.py`: cross-validated linear probe with hyperparameter tuning

## Acknowledgments

We thank the Maroun Semaan Faculty of Engineering and Architecture (MSFEA) at the American University of Beirut (AUB) for supporting this work.

---

2026 Chehab Lab.
