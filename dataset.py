from datasets import load_dataset
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import json
import os


def load_dataset_config(name, config_path="config.json"):

    with open(config_path) as f:
        config = json.load(f)

    for dataset_config in config["dataset"]:
        if dataset_config["name"] == name:
            return dataset_config

    raise Exception(f"Dataset {name} is not in {config_path}.")


def balance_binary(labels, seed=0):

    # Keep every slice of the smaller class and the same number of
    # randomly chosen slices of the larger class
    labels = np.asarray(labels, dtype=bool)
    positives = np.where(labels)[0]
    negatives = np.where(~labels)[0]

    n = min(len(positives), len(negatives))
    rng = np.random.default_rng(seed)
    positives = rng.choice(positives, size=n, replace=False)
    negatives = rng.choice(negatives, size=n, replace=False)

    return np.sort(np.concatenate([positives, negatives]))


def report_class_balance(name, labels, class_names):

    counts = np.bincount(labels, minlength=len(class_names))
    total = counts.sum()

    print(f"{name}: {total} samples")
    for class_name, count in zip(class_names, counts):
        print(f"    {class_name:<20} {count:>7}  ({100 * count / total:.2f}%)")


class MedicalDataset(Dataset):

    def __init__(self, config, transform=None, seed=0, cache_dir=None):

        self.name = config["name"]
        self.transform = transform if transform is not None else transforms.ToTensor()

        # Where to download the datasets, None = default Hugging Face cache
        if cache_dir is None:
            cache_dir = os.environ.get("FRFMD_DATASETS_CACHE")

        data = load_dataset(config["id"], split="train", cache_dir=cache_dir)

        # Reading one column does not decode the images
        raw_labels = list(data[config["label_column"]])

        # NIH: keep the X-rays with exactly one label, as a multiclass problem
        if config["sampling"] == "single_label":
            indices = np.array([i for i, l in enumerate(raw_labels) if len(l) == 1])
            raw_labels = [raw_labels[i][0] for i in indices]

        # Positive slices and the same number of negative slices
        elif config["sampling"] == "balanced":
            indices = balance_binary(raw_labels, seed)
            raw_labels = [raw_labels[i] for i in indices]

        # Every image
        elif config["sampling"] == "all":
            indices = np.arange(len(raw_labels))

        else:
            raise Exception(f"Unknown sampling: {config['sampling']}")

        data = data.select(indices.tolist())

        # Map the original label values (e.g. 1, 2, 3 or False, True)
        # to 0 ... n_classes - 1, in the order of the values
        values = sorted(int(v) for v in config["class_names"])
        self.class_names = [config["class_names"][str(v)] for v in values]
        to_index = {v: i for i, v in enumerate(values)}
        self.labels = np.array([to_index[int(y)] for y in raw_labels])

        # Patient / volume of each image, to split without leakage.
        # UCSF-PDGM follow-up scans (e.g. 0433_FU007d) belong to the same patient.
        if config["group_column"] is not None:
            self.groups = np.array([str(g).split("_FU")[0] for g in data[config["group_column"]]])
        else:
            self.groups = None

        # Keep only the image column so other image columns are not decoded
        self.data = data.select_columns([config["image_column"]])
        self.image_column = config["image_column"]

        report_class_balance(self.name, self.labels, self.class_names)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        # Slices are grayscale, the encoders expect 3 channels
        image = self.data[idx][self.image_column].convert("RGB")

        return self.transform(image), self.labels[idx]


def _test_dataset(name, config_path="config.json"):

    # Load the dataset, the class balance is reported when loading
    dataset = MedicalDataset(load_dataset_config(name, config_path))

    image, label = dataset[0]
    groups = "none" if dataset.groups is None else len(np.unique(dataset.groups))

    print(
        f"{name}: "
        f"image {tuple(image.shape)}, "
        f"label {label} ({dataset.class_names[label]}), "
        f"groups {groups}"
    )

    return dataset
