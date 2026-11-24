from torch.utils.data import DataLoader
from encoders import get_encoder, get_transform, get_features
from dataset import MedicalDataset
from metrics import pca, luo_score
from training import train_xgboost
import numpy as np
import torch
import json
import os


def load_features(encoder_id, dataset_id, layer=-1, seed=0, batch_size=32, device="cuda"):

    # Where to save the features, feature_cache by default
    cache_dir = os.environ.get("FRFMD_FEATURES_CACHE", "feature_cache")

    # One file per encoder, dataset, layer and sampling seed
    file_name = f"{encoder_id.replace('/', '_')}__{dataset_id.replace('/', '_')}__layer{layer}__seed{seed}.pt"
    cache_path = os.path.join(cache_dir, file_name)

    # Features from the cache
    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        data = torch.load(cache_path, weights_only=False)

    else:
        # Load the model and give the dataset the model's preprocessing
        encoder, image_processor = get_encoder(encoder_id, device)
        dataset = MedicalDataset(dataset_id, transform=get_transform(image_processor), seed=seed)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        # Features of every image, in the order of the dataset
        features = []
        for X, _ in loader:
            features.append(get_features(encoder, X, layer, device=device).cpu())

        data = {
            "features": torch.cat(features),          # (n_images, feature_size)
            "labels": torch.tensor(dataset.labels),   # (n_images,)
            "groups": dataset.groups,                 # patient of each image, or None
            "class_names": dataset.class_names,
        }

        # Cache the features for the next run
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(data, cache_path)

    # Caches from before patient IDs were saved have no "groups"
    if "groups" not in data:
        raise ValueError(f"{cache_path} has no patient IDs; delete it to extract the features again")

    return data["features"].numpy(), data["labels"].numpy(), data["groups"]


def save_result(result, analysis, encoder_id, dataset_id, results_dir, layer, seed):

    # One file per analysis, encoder, dataset, layer and seed
    os.makedirs(results_dir, exist_ok=True)
    file_name = f"{analysis}__{encoder_id.replace('/', '_')}__{dataset_id.replace('/', '_')}__layer{layer}__seed{seed}.json"
    with open(os.path.join(results_dir, file_name), "w") as f:
        json.dump(result, f)


def random_baseline(X, y, n_shuffles=100, seed=0):

    # Luo score with shuffled labels, averaged over n_shuffles: the score of each feature by chance
    rng = np.random.default_rng(seed)
    return np.mean([luo_score(X, rng.permutation(y)) for _ in range(n_shuffles)], axis=0)


def pca_score_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda"):

    X, y, _ = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)

    # Number of standardised PCA components that explain more than 90% of the variance
    n_components, _ = pca(X)

    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "n_components": int(n_components),
    }
    save_result(result, "pca", encoder_id, dataset_id, results_dir, layer, seed)
    return result


def pca_luo_score_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda"):

    X, y, _ = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)

    # Luo score of every PCA component (PC1 first), and the same with shuffled labels
    n_components, X_pca = pca(X)

    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "n_components": int(n_components),
        "luo_score": luo_score(X_pca, y).tolist(),
        "random_baseline": random_baseline(X_pca, y, seed=seed).tolist(),
    }
    save_result(result, "pca_luo", encoder_id, dataset_id, results_dir, layer, seed)
    return result


def luo_score_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda"):

    X, y, _ = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)

    # Luo score of every feature, and the same with shuffled labels
    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "luo_score": luo_score(X, y).tolist(),
        "random_baseline": random_baseline(X, y, seed=seed).tolist(),
    }
    save_result(result, "luo", encoder_id, dataset_id, results_dir, layer, seed)
    return result


def xgb_score_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda"):

    X, y, groups = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)

    # XGBoost on patient-level 5-fold cross-validation, repeated 4 times (20 splits)
    n_folds, n_repeats = 5, 4
    models, aucs = train_xgboost(X, y, groups=groups, seed=seed, n_folds=n_folds, n_repeats=n_repeats)

    # Gain of every feature in every model, 0 for the features a model never used
    gains = np.zeros((len(models), X.shape[1]))
    for i, model in enumerate(models):
        for name, gain in model.get_booster().get_score(importance_type="gain").items():
            gains[i, int(name[1:])] = gain   # names are "f0", "f1", ...

    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "mean_auc": float(aucs.mean()),
        "std_auc": float(aucs.std()),      # spread of the validation AUC over the 20 splits
        "aucs": aucs.tolist(),             # every split's AUC, repeat by repeat, fold by fold
        "gain": gains.mean(axis=0).tolist(),   # averaged over the 20 splits
    }
    save_result(result, "xgb", encoder_id, dataset_id, results_dir, layer, seed)
    return result
