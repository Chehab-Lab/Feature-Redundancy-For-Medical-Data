from torch.utils.data import DataLoader
from encoders import get_encoder, get_layers, get_transform, get_features as get_batch_features
from dataset import MedicalDataset, load_dataset_config
import torch
import os

from sklearn.model_selection import StratifiedShuffleSplit, cross_validate
import numpy as np
import xgboost as xgb
import shap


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

def make_splits(X, y, n_repeats=10, n_splits=10, train_size=0.6, seed=0):

    # 10 repeats x 10 random splits = 100 (train, validation) pairs,
    # 60% train / 40% validation, same class balance in both
    splits = []
    for r in range(n_repeats):
        sss = StratifiedShuffleSplit(
            n_splits=n_splits,
            train_size=train_size,
            test_size=1 - train_size,
            random_state=seed + r,   # fixed seed per repeat for reproducibility
        )
        splits.extend(sss.split(X, y))

    return splits

def train_xgboost(X, y, splits, seed=0):

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=seed,
    )

    # Train and validate one model per split
    results = cross_validate(model, X, y, cv=splits, return_estimator=True)

    # Keep the model with the best validation accuracy
    best_idx = int(results["test_score"].argmax())
    best_model = results["estimator"][best_idx]
    best_val_idx = splits[best_idx][1]

    return best_model, best_val_idx, results["test_score"]

def compute_shap(model, X):

    #SHAP value of every feature for every image
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Older SHAP versions return one array per class: stack them
    if isinstance(shap_values, list):
        shap_values = np.stack(shap_values, axis=-1)

    return np.asarray(shap_values)

def shap_redundancy(shap_values):

    # Multi-class: treat every (image, class) pair as one row
    if shap_values.ndim == 3:
        n_images, n_features, n_classes = shap_values.shape
        shap_values = shap_values.transpose(0, 2, 1).reshape(n_images * n_classes, n_features)

    # Features never used by the trees have SHAP = 0 everywhere: skip them
    used = shap_values.std(axis=0) > 0
    n_used = int(used.sum())
    if n_used < 2:
        return float("nan"), n_used

    # Correlation between the SHAP values of every pair of used features
    corr = np.corrcoef(shap_values[:, used], rowvar=False)

    # Average absolute correlation, without the diagonal (a feature with itself = 1)
    off_diagonal = corr[~np.eye(n_used, dtype=bool)]
    return float(np.abs(off_diagonal).mean()), n_used

def feature_redundancy(features, labels, seed=0):

    X = np.asarray(features)
    y = np.asarray(labels)

    # d. 100 cross-validation splits
    splits = make_splits(X, y, seed=seed)

    # e. XGBoost on every split, keep the best
    best_model, val_idx, scores = train_xgboost(X, y, splits, seed)

    # f. SHAP values of the best model, on its validation images
    shap_values = compute_shap(best_model, X[val_idx])

    # g. mean correlation of the SHAP values
    redundancy, n_used = shap_redundancy(shap_values)

    return {
        "redundancy": redundancy,
        "n_used_features": n_used,
        "best_accuracy": scores.max(),
        "mean_accuracy": scores.mean(),
        "std_accuracy": scores.std(),
        "shap_values": shap_values,
        "val_idx": val_idx,
    }

def report_redundancy(encoder_ids, dataset_names, layer=-1, seed=0, results_dir="results"):

    os.makedirs(results_dir, exist_ok=True)
    rows = []

    for encoder_id in encoder_ids:
        for dataset_name in dataset_names:

            # a, b, c: features from the cache, or computed and cached
            data = get_features(encoder_id, dataset_name, layer=layer, seed=seed)

            result = feature_redundancy(
                data["features"].numpy(),
                data["labels"].numpy(),
                seed=seed,
            )

            # Save the SHAP values and the mean correlation
            file_name = f"{encoder_id.replace('/', '_')}__{dataset_name}__layer{layer}__seed{seed}.npz"
            np.savez_compressed(
                os.path.join(results_dir, file_name),
                shap_values=result["shap_values"],
                val_idx=result["val_idx"],
                mean_correlation=result["redundancy"],
            )

            print(
                f"{encoder_id} x {dataset_name}: "
                f"redundancy {result['redundancy']:.3f}, "
                f"accuracy {result['mean_accuracy']:.3f} ± {result['std_accuracy']:.3f}, "
                f"{result['n_used_features']} features used"
            )

            result.pop("shap_values")
            result.update({"encoder": encoder_id, "dataset": dataset_name})
            rows.append(result)

    return rows

def _test_feature_redundancy(encoder_id="google/vit-base-patch16-224-in21k", dataset_name="JCBTD"):

    # Small dataset, one model: check the whole pipeline runs
    rows = report_redundancy([encoder_id], [dataset_name])
    result = rows[0]

    assert 0 <= result["redundancy"] <= 1, "Redundancy should be between 0 and 1"
    print("OK")

    return result