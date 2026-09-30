from torch.utils.data import DataLoader
from encoders import get_encoder, get_layers, get_transform, get_features as get_batch_features
from dataset import MedicalDataset, load_dataset_config
import torch
import os


def get_features(encoder_id, dataset_name, layer=-1, batch_size=32, seed=0, device=None, config_path="config.json"):

    # Where to save the features, None = no cache
    cache_dir = os.environ.get("FRFMD_FEATURES_CACHE")

    # One file per encoder, dataset, layer and sampling seed
    cache_path = None
    if cache_dir is not None:
        file_name = f"{encoder_id.replace('/', '_')}__{dataset_name}__layer{layer}__seed{seed}.pt"
        cache_path = os.path.join(cache_dir, file_name)

        if os.path.exists(cache_path):
            print(f"Loading cached features from {cache_path}")
            return torch.load(cache_path, weights_only=False)

    # Load the model and give the dataset the model's preprocessing
    encoder, image_processor = get_encoder(encoder_id, device)
    dataset = MedicalDataset(
        load_dataset_config(dataset_name, config_path),
        transform=get_transform(image_processor),
        seed=seed,
    )

    selected_layer = get_layers(encoder)[layer]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Features of every image, in the order of the dataset
    features = []
    for X, _ in loader:
        features.append(get_batch_features(encoder, X, selected_layer).cpu())

    result = {
        "features": torch.cat(features),          # (n_images, feature_size)
        "labels": torch.tensor(dataset.labels),   # (n_images,)
        "groups": dataset.groups,                 # patient / volume of each image, or None
        "class_names": dataset.class_names,
    }

    if cache_path is not None:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(result, cache_path)

    return result


def feature_redundancy(features, labels):

    # TODO
    pass
