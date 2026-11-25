from torch.utils.data import DataLoader
from encoders import get_encoder, get_transform, get_features
from dataset import MedicalDataset
from metrics import pca, luo_score
from training import train_xgboost, make_safe_splits, new_xgboost
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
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


def pool_by_patient(X, y, groups):

    # One row per (patient, label): the mean feature vector of that patient's images with that label.
    # A patient with images of several labels (e.g. patches of different Gleason grades) gives one row per label.
    keys = np.array([f"{g}\x00{label}" for g, label in zip(groups, y)])
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    counts = np.bincount(inverse)
    X_pooled = np.zeros((len(unique_keys), X.shape[1]))
    np.add.at(X_pooled, inverse, X)
    X_pooled /= counts[:, None]

    # Label of every row: every image of a row has the same label by construction
    y_pooled = np.zeros(len(unique_keys), dtype=y.dtype)
    y_pooled[inverse] = y
    return X_pooled, y_pooled


def pooled_luo_score_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda"):

    X, y, groups = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)
    if groups is None:
        raise ValueError(f"{dataset_id} has no patient IDs; pooled Luo needs them")

    # Luo score on patient means: separability between patients, not between images. Features that only
    # recognise which patient an image comes from (stain, session) stop looking discriminative here.
    X_pooled, y_pooled = pool_by_patient(X, y, np.asarray(groups))

    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "n_images": int(len(y)),
        "n_pooled": int(len(y_pooled)),                    # number of (patient, label) rows
        "pooled_per_class": np.bincount(y_pooled).tolist(),
        "luo_score": luo_score(X_pooled, y_pooled).tolist(),
        # Shuffled labels on the pooled rows: the chance level for this (smaller) number of rows
        "random_baseline": random_baseline(X_pooled, y_pooled, seed=seed).tolist(),
    }
    save_result(result, "pooled_luo", encoder_id, dataset_id, results_dir, layer, seed)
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


def _validation_auc(model, X, y):

    # 2 classes -> ROC AUC, more -> one-vs-rest AUC averaged over the classes (as in train_xgboost)
    proba = model.predict_proba(X)
    if proba.shape[1] == 2:
        return float(roc_auc_score(y, proba[:, 1]))
    return float(roc_auc_score(y, proba, multi_class="ovr"))


def xgb_pca_vs_luo_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda",
                            variance=0.9):

    X, y, groups = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)

    # Same 20 patient-level splits as xgb_score_analysis (5 folds x 4 repeats, same seed)
    n_folds, n_repeats = 5, 4
    splits = make_safe_splits(y, groups, n_folds=n_folds, n_repeats=n_repeats, seed=seed)

    pca_aucs, luo_aucs, n_components = [], [], []
    for train_idx, val_idx in splits:
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 1. PCA arm: standardised PCA fitted on the training fold, the components that explain
        #    `variance` of the variance (ranked by variance, labels not used)
        scaler = StandardScaler().fit(X_train)
        pca_model = PCA(n_components=variance, svd_solver="full").fit(scaler.transform(X_train))
        n = int(pca_model.n_components_)
        model = new_xgboost(seed, device)
        model.fit(pca_model.transform(scaler.transform(X_train)), y_train)
        pca_aucs.append(_validation_auc(model, pca_model.transform(scaler.transform(X_val)), y_val))

        # 2. Luo arm: the same number n of raw features, the n with the highest Luo score on the training fold
        top = np.argsort(-luo_score(X_train, y_train), kind="stable")[:n]
        model = new_xgboost(seed, device)
        model.fit(X_train[:, top], y_train)
        luo_aucs.append(_validation_auc(model, X_val[:, top], y_val))

        n_components.append(n)

    pca_aucs, luo_aucs = np.array(pca_aucs), np.array(luo_aucs)
    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "variance": variance,
        "n_components": n_components,          # per split: features in both arms
        "pca_aucs": pca_aucs.tolist(),         # per split, first n PCA components
        "luo_aucs": luo_aucs.tolist(),         # per split, top-n raw features by Luo score
        "pca_mean_auc": float(pca_aucs.mean()),
        "pca_std_auc": float(pca_aucs.std()),
        "luo_mean_auc": float(luo_aucs.mean()),
        "luo_std_auc": float(luo_aucs.std()),
    }
    save_result(result, "xgb_pca_vs_luo", encoder_id, dataset_id, results_dir, layer, seed)
    return result
