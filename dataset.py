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

    def __init__(self, transform, seed=0, n_per_class=700):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/JCBTD", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 700 random slices of every label with at least 700
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, and the patient of each slice
        names = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]



class PADUFES20(Dataset):

    def __init__(self, transform, seed=0, n_per_class=150):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/PAD-UFES-20", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 150 random lesion photos of every diagnosis with at least 150 (melanoma, 52 photos, is dropped)
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, and the patient of each photo
        names = ["Actinic Keratosis", "Basal Cell Carcinoma", "Melanoma",
                 "Nevus", "Squamous Cell Carcinoma", "Seborrheic Keratosis"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class OCT2017(Dataset):

    def __init__(self, transform, seed=0, n_per_class=3000):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        # The Hub "train" split holds both original splits (see the split column); both are sampled from
        data = load_dataset("chehablab/OCT2017", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 3000 random B-scans of every diagnosis with at least 3000
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, and the patient of each B-scan
        names = ["CNV", "DME", "Drusen", "Normal"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]


class BUSBRA(Dataset):

    def __init__(self, transform, seed=0, n_per_class=600):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/BUS-BRA", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # 600 random ultrasound images of every pathology with at least 600 (malignant has 607)
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 (benign) and 1 (malignant), and the patient of each image
        names = ["Benign", "Malignant"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class SICAPv2(Dataset):

    def __init__(self, transform, seed=0, n_per_class=None):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        data = load_dataset("chehablab/SICAPv2", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # n_per_class random patches of every Gleason grade; by default the size of the smallest grade
        if n_per_class is None:
            n_per_class = int(np.bincount(labels).min())
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, and the patient of each patch
        names = ["Non-cancerous", "Gleason 3", "Gleason 4", "Gleason 5"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class CNMC2019(Dataset):

    def __init__(self, transform, seed=0, n_per_class=None):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        # The Hub "train" split holds the 3 training folds and the preliminary test set (see the split column)
        data = load_dataset("chehablab/C-NMC-2019", split="train", cache_dir=cache_dir)

        labels = np.array(data["label"])
        # n_per_class random cells of every class; by default the size of the smaller class (normal)
        if n_per_class is None:
            n_per_class = int(np.bincount(labels).min())
        self.indices = sample_per_class(labels, n_per_class, seed)
        data = data.select(self.indices.tolist())

        # Labels 0 (normal) and 1 (leukemia), and the patient of each cell
        names = ["Normal", "Leukemia"]
        values = np.unique(labels[self.indices])
        self.labels = np.searchsorted(values, labels[self.indices])
        self.class_names = [names[v] for v in values]
        self.groups = np.array(data["patient_id"])

        self.data = data.select_columns(["image"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        return self.transform(image), self.labels[idx]

class ODIR5K(Dataset):

    def __init__(self, transform, seed=0, n_per_class=None):

        self.transform = transform
        cache_dir = os.environ.get("FRFMD_DATASETS_CACHE", "datasets")
        # One row per eye (left and right fundus photo of each patient), labels from that eye's keywords
        data = load_dataset("chehablab/ODIR-5K", split="train", cache_dir=cache_dir)

        # Labels of the fundus photos with exactly one label
        all_labels = data["labels"]
        single = np.array([i for i, l in enumerate(all_labels) if len(l) == 1])
        labels = np.array([all_labels[i][0] for i in single])

        # n_per_class random photos of every label; by default the size of the smallest label
        if n_per_class is None:
            n_per_class = int(np.unique(labels, return_counts=True)[1].min())
        keep = sample_per_class(labels, n_per_class, seed)
        self.indices = single[keep]
        data = data.select(self.indices.tolist())

        # Labels 0 ... n_classes - 1, and the patient of each photo (both eyes share a patient)
        names = ["Normal", "Diabetic Retinopathy", "Glaucoma", "Cataract",
                 "AMD", "Hypertensive Retinopathy", "Myopia", "Other"]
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

DATASETS = {
    "chehablab/NIHChestXR": NIHChestXR,
    "chehablab/JCBTD": JCBTD,
    "chehablab/PAD-UFES-20": PADUFES20,
    "chehablab/OCT2017": OCT2017,
    "chehablab/BUS-BRA": BUSBRA,
    "chehablab/SICAPv2": SICAPv2,
    "chehablab/C-NMC-2019": CNMC2019,
    "chehablab/ODIR-5K": ODIR5K,
}

class MedicalDataset(Dataset):
    def __init__(self, dataset_id, transform, seed=0, n_per_class=None):
        if dataset_id not in DATASETS:
            raise Exception(f"No dataset for {dataset_id}.")
        # n_per_class=None uses the dataset's own number of images per class
        kwargs = {} if n_per_class is None else {"n_per_class": n_per_class}
        self.dataset = DATASETS[dataset_id](transform=transform, seed=seed, **kwargs)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)


def _test_datasets(dataset_id="chehablab/JCBTD", n_per_class=None, seed=0):

    dataset = MedicalDataset(dataset_id, transform=transforms.ToTensor(), seed=seed, n_per_class=n_per_class)
    n_classes = len(dataset.class_names)
    counts = np.bincount(dataset.labels)

    # 1. The same number of images in every class, labels 0 ... n_classes - 1
    assert len(counts) == n_classes, "Labels should be 0 ... n_classes - 1"
    assert np.all(counts == counts[0]), f"Every class should have the same number of images, got {counts.tolist()}"
    if n_per_class is not None:
        assert counts[0] == n_per_class, f"Expected {n_per_class} images per class, got {counts[0]}"

    # 2. One image is a 3-channel tensor with its label
    image, label = dataset[0]
    assert image.shape[0] == 3, f"Expected 3 channels, got {tuple(image.shape)}"
    assert label == dataset.labels[0], "Wrong label for the first image"


    print(f"{dataset_id}: {len(dataset)} images ({counts[0]} per class), {n_classes} classes {dataset.class_names}, image {tuple(image.shape)} -> OK")
    return dataset
