---
dataset_info:
  features:
  - name: patch_id
    dtype: string
  - name: image
    dtype: image
  - name: tissue
    dtype: string
  - name: label
    dtype: int32
  splits:
  - name: train
    num_examples: 100000
  - name: test
    num_examples: 7180
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: test
    path: data/test-*
license: cc-by-4.0
task_categories:
- image-classification
language:
- en
tags:
- histopathology
- pathology
- colorectal
- cancer
- h&e
- tissue
- medical
- classification
pretty_name: NCT-CRC-HE-100K
size_categories:
- 100K<n<1M
---
# NCT-CRC-HE-100K — H&E Histology Patches of Human Colorectal Cancer and Healthy Tissue

This dataset is derived from **NCT-CRC-HE-100K** and **CRC-VAL-HE-7K** (Kather et al.), two collections of hematoxylin & eosin (H&E) stained tissue patches from colorectal cancer patients, originally hosted on **Zenodo**. The original patches were manually extracted from whole-slide images and labelled with one of nine tissue classes.
Here, we converted the original TIF patches to PNG and packaged the two collections as the `train` and `test` splits.
The dataset is designed for tissue-type classification in colorectal histopathology.


## 📦 Dataset Structure

The dataset has two splits, with each row corresponding to a single 224 × 224 tissue patch:

| Split | Source | Patches | Origin |
|---|---|---|---|
| `train` | NCT-CRC-HE-100K | 100,000 | 86 H&E slides (NCT biobank and UMM pathology archive) |
| `test` | CRC-VAL-HE-7K | 7,180 | 50 colorectal adenocarcinoma patients, no overlap with `train` |

| Field | Description |
|---|---|
| `patch_id` | Original patch filename without extension (e.g., `ADI-AAAFLCLY`, `TUM-TCGA-ACCKVFLM`) |
| `image` | RGB H&E tissue patch (224 × 224 pixels, 0.5 µm/px) |
| `tissue` | Tissue class code: `ADI`, `BACK`, `DEB`, `LYM`, `MUC`, `MUS`, `NORM`, `STR`, `TUM` |
| `label` | Integer tissue class: `0`–`8` (see Feature Descriptions) |

**Class Distribution:**

| Tissue | `label` | `train` | `test` |
|---|---|---|---|
| ADI | 0 | 10,407 | 1,338 |
| BACK | 1 | 10,566 | 847 |
| DEB | 2 | 11,512 | 339 |
| LYM | 3 | 11,557 | 634 |
| MUC | 4 | 8,896 | 1,035 |
| MUS | 5 | 13,536 | 592 |
| NORM | 6 | 8,763 | 741 |
| STR | 7 | 10,446 | 421 |
| TUM | 8 | 14,317 | 1,233 |
| **Total** | | **100,000** | **7,180** |


## ⚙️ Preprocessing

- `NCT-CRC-HE-100K.zip` and `CRC-VAL-HE-7K.zip` were downloaded from Zenodo record 1214456
- The color-normalized release was used (Macenko's method, as provided by the authors); the `NCT-CRC-HE-100K-NONORM` variant was not used
- TIF patches were converted to RGB PNG at their native 224 × 224 resolution; no resizing, cropping or further normalization
- Tissue class was taken from each patch's parent folder name
- All patches were preserved


## 🚀 Usage

```python
from datasets import load_dataset
import matplotlib.pyplot as plt

ds = load_dataset("chehablab/NCT-CRC-HE-100K")
train, test = ds["train"], ds["test"]

# One example patch per tissue class
classes = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
labels = train["label"]
fig, axes = plt.subplots(1, len(classes), figsize=(18, 2.6))
for ax, label in zip(axes, range(len(classes))):
    sample = train[labels.index(label)]
    ax.imshow(sample["image"])
    ax.set_title(classes[label])
    ax.axis("off")
plt.tight_layout()
plt.show()

# Filter by tissue type
tumor_patches = test.filter(lambda x: x["tissue"] == "TUM")
print(f"Tumor patches in test: {len(tumor_patches)}")
```

---

## 🏷️ Feature Descriptions

### Tissue Classes
Nine tissue classes covering colorectal cancer and its surrounding tissue:

- **ADI** (`label=0`): Adipose tissue
- **BACK** (`label=1`): Background (no tissue)
- **DEB** (`label=2`): Debris
- **LYM** (`label=3`): Lymphocytes
- **MUC** (`label=4`): Mucus
- **MUS** (`label=5`): Smooth muscle
- **NORM** (`label=6`): Normal colon mucosa
- **STR** (`label=7`): Cancer-associated stroma
- **TUM** (`label=8`): Colorectal adenocarcinoma epithelium

### Image Specifications

- **Modality**: Brightfield microscopy of H&E-stained formalin-fixed paraffin-embedded (FFPE) tissue
- **Patch size**: 224 × 224 pixels
- **Resolution**: 0.5 µm per pixel (112 × 112 µm per patch)
- **Color**: RGB, Macenko color-normalized by the original authors

### Data Sources

- **`train`**: National Center for Tumor Diseases (NCT) biobank and University Medical Center Mannheim (UMM) pathology archive, Germany
- **`test`**: An independent set of 50 colorectal adenocarcinoma patients (`TCGA` in the patch IDs); patients do not overlap with `train`

---

## 🧪 Use Cases

- Multi-class tissue classification in colorectal histopathology
- Tumor vs. non-tumor tissue detection
- Evaluation on an independent, patient-disjoint test set
- Representation learning and feature extraction for histopathology
- Self-supervised pretraining on H&E patches
- Building tissue maps of whole-slide images by patch-wise classification
- Stain normalization and domain-shift studies


## ⚠️ Important Notes

- **No patient or slide IDs**: The original release does not say which slide a `train` patch came from. Patches from the same slide are therefore correlated, and a random split of `train` into train/validation will overestimate performance. Use the `test` split for a patient-disjoint evaluation.
- **Class distribution shift**: Class proportions differ between `train` and `test` (e.g., DEB is 11.5% of `train` but 4.7% of `test`).
- **Color normalization**: `train` patches are Macenko-normalized. Check the Zenodo record for the normalization of `CRC-VAL-HE-7K` before relying on color statistics across splits.
- **Patch-level labels**: Labels describe the dominant tissue in each patch, assigned from manually delineated regions; patches can contain small amounts of other tissue types.


## 📚 Citation

This dataset is derived from data originally published on **Zenodo** under a **CC BY 4.0** license. If you use this dataset, please acknowledge [Chehab Lab](https://chehablab.com) and cite the original dataset:

```bibtex
@misc{Kather2018NCTCRCHE100K,
  author    = {Kather, Jakob Nikolas and Halama, Niels and Marx, Alexander},
  title     = {100,000 histological images of human colorectal cancer and healthy tissue [dataset]},
  year      = {2018},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.1214456}
}
```

Additionally, cite the research paper that introduced this dataset:

```bibtex
@article{Kather2019Predicting,
  author  = {Kather, Jakob Nikolas and Krisam, Johannes and Charoentong, Pornpimol and Luedde, Tom and Herpel, Esther and Weis, Cleo-Aron and Gaiser, Timo and Marx, Alexander and Valous, Nektarios A. and Ferber, Dyke and Jansen, Lina and Reyes-Aldasoro, Constantino Carlos and Z{\"o}rnig, Inka and J{\"a}ger, Dirk and Brenner, Hermann and Chang-Claude, Jenny and Hoffmeister, Michael and Halama, Niels},
  title   = {Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study},
  journal = {PLOS Medicine},
  volume  = {16},
  number  = {1},
  pages   = {e1002730},
  year    = {2019},
  doi     = {10.1371/journal.pmed.1002730}
}
```

## ✉️ Original Authors

**Jakob Nikolas Kather, Niels Halama, Alexander Marx**  
National Center for Tumor Diseases (NCT), Heidelberg, and University Medical Center Mannheim, Heidelberg University, Germany

**Zenodo**: https://zenodo.org/records/1214456 (original files, including the non-normalized `NCT-CRC-HE-100K-NONORM`)


## 📜 License

This dataset is released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license, consistent with the original NCT-CRC-HE-100K and CRC-VAL-HE-7K datasets.

You may copy, modify, distribute, and use the data **for any purpose (commercial or non-commercial)**, **provided that appropriate credit is given** to Kather et al., Zenodo, and the original paper.

[![CC BY 4.0](https://licensebuttons.net/l/by/4.0/88x31.png)](https://creativecommons.org/licenses/by/4.0/)

**Chehab Lab @ 2026**
