from datasets import load_dataset
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import os

def sample_per_class(labels, n_per_class=800, seed=0):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    kept = []
    for value in np.unique(labels):
        class_indices = np.where(labels == value)[0]
        if len(class_indices) < n_per_class:
            continue
        kept.append(rng.choice(class_indices, size=n_per_class, replace=False))
    if not kept:
        raise Exception(f"No label has at least {n_per_class} images.")
    return np.sort(np.concatenate(kept))


class NIHChestXR(Dataset):

    def __init__(self, transform, seed=0, n_per_class=800):
        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/NIHChestXR", split="train", cache_dir= cache_dir)

        # Labels of the X-rays with exactly one label
        all_labels = data["labels"]
        single = np.array([i for i, l in enumerate(all_labels) if len(l) == 1])
        labels = np.array([all_labels[i][0] for i in single])

        # 800 random X-rays of every label with at least 800
        keep = sample_per_class(labels, n_per_class, seed)
        self.indices = single[keep]
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, and the patient of each X-ray
        names = ["No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
                 "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
                 "Edema", "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia"]
        values = np.unique(labels[keep])
        self.labels = np.searchsorted(values, labels[keep])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])
        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class JCBTD(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "/datasets")
        data = load_dataset("chehablab/JCBTD", split="train", cache_dir=cache_dir)

        # All slices, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, no patient information
        names = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = None

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class NCTCRCHE100K(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/NCT-CRC-HE-100K", split="train", cache_dir=cache_dir)

        # All patches, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, no patient or slide information
        names = ["Adipose", "Background", "Debris", "Lymphocytes", "Mucus",
                 "Smooth Muscle", "Normal Mucosa", "Stroma", "Tumor"]
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = None

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class PBC(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/PBC", split="train", cache_dir=cache_dir)

        # All cells, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, no patient information
        names = ["Basophil", "Eosinophil", "Erythroblast", "Immature Granulocyte",
                 "Lymphocyte", "Monocyte", "Neutrophil", "Platelet"]
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = None

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class HyperKvasir(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/HyperKvasirDataset", split="train", cache_dir=cache_dir)

        # All endoscopy images, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, names from the finding column, no patient information
        names = dict(zip(labels.tolist(), data["finding"]))
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = None

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class PADUFES20(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/PAD-UFES-20", split="train", cache_dir=cache_dir)

        # All lesion photos, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, and the patient of each photo
        names = ["Actinic Keratosis", "Basal Cell Carcinoma", "Melanoma",
                 "Nevus", "Squamous Cell Carcinoma", "Seborrheic Keratosis"]
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class OCT2017(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        # The Hub "train" split holds both original splits (see the split column); all images are used
        data = load_dataset("chehablab/OCT2017", split="train", cache_dir=cache_dir)

        # All B-scans, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, and the patient of each B-scan
        names = ["CNV", "DME", "Drusen", "Normal"]
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class FetalPlanesDB(Dataset):

    def __init__(self, transform, seed=0):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        # The Hub "train" split holds both original splits (see the split column); all images are used
        data = load_dataset("chehablab/FETAL_PLANES_DB", split="train", cache_dir=cache_dir)

        # All ultrasound images, no per-class sampling
        labels = np.array(data["label"])
        self.indices = np.arange(len(labels))

        # Labels 0 ... n_classes - 1, names from the plane column, and the patient of each image
        names = dict(zip(labels.tolist(), data["plane"]))
        values = np.unique(labels)
        self.labels = np.searchsorted(values, labels)
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

DATASETS = {
    "chehablab/NIHChestXR": NIHChestXR,
    "chehablab/JCBTD": JCBTD,
    "chehablab/NCT-CRC-HE-100K": NCTCRCHE100K,
    "chehablab/PBC": PBC,
    "chehablab/HyperKvasirDataset": HyperKvasir,
    "chehablab/PAD-UFES-20": PADUFES20,
    "chehablab/OCT2017": OCT2017,
    "chehablab/FETAL_PLANES_DB": FetalPlanesDB,
}

class MedicalDataset(Dataset):
    def __init__(self, dataset_id, transform, seed=0, n_per_class=800):
        if dataset_id not in DATASETS:
            raise Exception(f"No dataset for {dataset_id}.")
        # n_per_class only applies to NIHChestXR; the other datasets are loaded whole
        if DATASETS[dataset_id] is NIHChestXR:
            self.dataset = NIHChestXR(transform=transform, seed=seed, n_per_class=n_per_class)
        else:
            self.dataset = DATASETS[dataset_id](transform=transform, seed=seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)


def _test_datasets(dataset_id="chehablab/JCBTD", n_per_class=800, seed=0):

    dataset = MedicalDataset(dataset_id, transform=transforms.ToTensor(), seed=seed, n_per_class=n_per_class)
    n_classes = len(dataset.class_names)
    counts = np.bincount(dataset.labels)

    # 1. Labels 0 ... n_classes - 1, every class present
    assert len(counts) == n_classes and counts.min() > 0, "Labels should be 0 ... n_classes - 1"

    # 2. NIHChestXR: exactly n_per_class images of every class
    if dataset_id == "chehablab/NIHChestXR":
        assert np.array_equal(counts, [n_per_class] * n_classes), "Every class should have n_per_class images"

    # 3. One image is a 3-channel tensor with its label
    image, label = dataset[0]
    assert image.shape[0] == 3, f"Expected 3 channels, got {tuple(image.shape)}"
    assert label == dataset.labels[0], "Wrong label for the first image"


    print(f"{dataset_id}: {len(dataset)} images, {n_classes} classes {dataset.class_names}, per class {counts.tolist()}, image {tuple(image.shape)} -> OK")
    return dataset
