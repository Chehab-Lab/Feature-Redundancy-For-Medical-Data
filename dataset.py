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

    def __init__(self, transform, seed=0, n_per_class=800):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "/datasets")
        data = load_dataset("chehablab/JCBTD", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 800 random slices of every label with at least 800
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, no patient information
        names = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = None

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class NCTCRCHE100K(Dataset):

    def __init__(self, transform, seed=0, n_per_class=800):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/NCT-CRC-HE-100K", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 800 random patches of every tissue class with at least 800
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, no patient or slide information
        names = ["Adipose", "Background", "Debris", "Lymphocytes", "Mucus",
                 "Smooth Muscle", "Normal Mucosa", "Stroma", "Tumor"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = None

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class PBC(Dataset):

    def __init__(self, transform, seed=0, n_per_class=800):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/PBC", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 800 random cells of every cell type with at least 800
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, no patient information
        names = ["Basophil", "Eosinophil", "Erythroblast", "Immature Granulocyte",
                 "Lymphocyte", "Monocyte", "Neutrophil", "Platelet"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = None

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
}

class MedicalDataset(Dataset):
    def __init__(self, dataset_id, transform, seed=0, n_per_class=800):
        if dataset_id not in DATASETS:
            raise Exception(f"No dataset for {dataset_id}.")
        self.dataset = DATASETS[dataset_id](transform=transform, seed=seed, n_per_class=n_per_class)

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

    # 1. Exactly n_per_class images of every class, labels 0 ... n_classes - 1
    assert len(dataset) == n_per_class * n_classes, f"Expected {n_per_class * n_classes} images, got {len(dataset)}"
    assert np.array_equal(np.bincount(dataset.labels), [n_per_class] * n_classes), "Every class should have n_per_class images"

    # 2. One image is a 3-channel tensor with its label
    image, label = dataset[0]
    assert image.shape[0] == 3, f"Expected 3 channels, got {tuple(image.shape)}"
    assert label == dataset.labels[0], "Wrong label for the first image"


    print(f"{dataset_id}: {len(dataset)} images, {n_classes} classes {dataset.class_names}, image {tuple(image.shape)} -> OK")
    return dataset
