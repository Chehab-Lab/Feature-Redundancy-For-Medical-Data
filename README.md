# Separability Meets Redundancy: An Exploration of Frozen Vision Embeddings Across Medical Imaging Datasets

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Datasets on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-chehablab-yellow.svg)](https://huggingface.co/chehablab)

Official code for **Separability Meets Redundancy: An Exploration of Frozen Vision Embeddings Across Medical Imaging Datasets**: an analysis of how class-relevant information is spread over the dimensions of frozen vision embeddings in medical imaging, and **PC-SNR**, a training-free score that jointly captures separability and redundancy to predict downstream AUC.

## Authors

- **Ahmad Mustapha**<sup>1</sup> (amm90@mail.aub.edu)
- **Jana Salman**<sup>1</sup> (jas55@mail.aub.edu)
- **Zeina El Zein**<sup>1</sup> (zme28@mail.aub.edu)
- **Ali Chehab**<sup>2</sup> (chehab@aub.edu.lb)

<sup>1</sup> Chehab Lab, Beirut, Lebanon<br>
<sup>2</sup> Electrical and Computer Engineering Department, American University of Beirut, Beirut, Lebanon

## Abstract

Frozen embeddings from pretrained vision encoders are widely used for medical image classification, yet the distribution of class-relevant information across embedding dimensions remains poorly understood. We investigate the interplay between separability and redundancy in embeddings extracted by five vision encoders across eight medical imaging datasets, using patient-level cross-validation. Our results show that class-relevant information is broadly distributed rather than concentrated in a small subset of dimensions: randomly selected subsets containing just 13% of the dimensions retain 92% of the chance-adjusted AUC at the median. Moreover, as class-relevant signal becomes more distributed across dimensions, the performance gap between deliberate feature selection and random selection decreases. Building on these observations, we propose PC-SNR, a training-free score computed over principal components that jointly captures separability and redundancy and strongly correlates with downstream AUC (Spearman's ρ = 0.95 overall and 0.81 within datasets). Our findings highlight the importance of jointly assessing separability and redundancy when analysing, compressing, and selecting frozen embeddings for medical imaging.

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

| Dataset | Source | Modality | Classes | Per class |
|---|---|---|---:|---:|
| NIH ChestX-ray14 | Wang et al., 2017 | Chest X-ray | 11 | 800 |
| JCBTD | Cheng et al., 2015 | Brain MRI (T1c) | 3 | 700 |
| PAD-UFES-20 | Pacheco et al., 2020 | Skin photography | 5 | 150 |
| OCT2017 | Kermany et al., 2018 | Retinal OCT | 4 | 3,000 |
| BUS-BRA | Gómez-Flores et al., 2024 | Breast ultrasound | 2 | 600 |
| SICAPv2 | Silva-Rodríguez et al., 2020 | H&E histopathology | 4 | 948 |
| C-NMC 2019 | Mourya et al., 2019 | Blood-cell microscopy | 2 | 4,037 |
| LIMUC | Polat et al., 2023 | Colonoscopy | 4 | 865 |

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
