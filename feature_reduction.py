import os
import json
import numpy as np
import torch
import xgboost as xgb

from training import make_safe_splits
from metrics import luo_score, pca_loading_score
from sklearn.metrics import roc_auc_score

# Experiment settings
K_VALUES = [25, 50, 100, 200, 400, 768]
N_FOLDS = 5      # 5-fold cross-validation ...
N_REPEATS = 4    # ... repeated 4 times = 20 splits
METHODS = ["gain", "luo", "pca_loading", "random"]   # how the top-k features are ranked


# 1. Loads the 768 extracted features from the cache
def load_cached(encoder_id, dataset_id, features_dir, layer=-1, seed=0):

    file_name = (
        f"{encoder_id.replace('/', '_')}__"
        f"{dataset_id.replace('/', '_')}__"
        f"layer{layer}__seed{seed}.pt"
    )

    path = os.path.join(features_dir, file_name)
    data = torch.load(path, map_location="cpu", weights_only=False)

    X = data["features"].numpy()
    y = data["labels"].numpy()
    groups = data["groups"]

    return X, y, groups


# 2. Create XGBoost classifier
def new_model(seed=0):

    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=seed
    )


# 3. Calculate validation AUC
def auc(model, X, y):

    proba = model.predict_proba(X)

    if proba.shape[1] == 2:
        return float(roc_auc_score(y, proba[:, 1]))

    return float(roc_auc_score(y, proba, multi_class="ovr"))


# 4. Calculate each feature's share of total gain
def total_gain_share(model, n_features):

    scores = model.get_booster().get_score(
        importance_type="total_gain"
    )

    gains = np.zeros(n_features)

    for name, value in scores.items():
        gains[int(name[1:])] = value

    if gains.sum() == 0:
        raise ValueError("XGBoost produced no feature gain")

    return gains / gains.sum()


print("XGBoost helper functions: OK")

def feature_reduction(
    encoder_id, dataset_id, features_dir, reduction_dir,
    seed=0, n_folds=N_FOLDS, n_repeats=N_REPEATS, layer=-1 ):

    os.makedirs(reduction_dir, exist_ok=True)
    n_splits = n_folds * n_repeats

    # Unique filename: prevents mixing experiments (and old 60/40-split results)
    k_tag = "-".join(map(str, K_VALUES))
    m_tag = "-".join(METHODS)
    file_name = (
        f"reduction__{encoder_id.replace('/', '_')}__"
        f"{dataset_id.replace('/', '_')}__"
        f"layer{layer}__seed{seed}__cv{n_folds}x{n_repeats}__k{k_tag}__{m_tag}.json"
    )
    path = os.path.join(reduction_dir, file_name)

    # Reuse completed results
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)

        if (saved.get("n_folds") == n_folds
            and saved.get("n_repeats") == n_repeats
            and saved["k_values"] == K_VALUES
            and saved.get("methods") == METHODS
            and len(saved["runs"]) == n_splits * len(K_VALUES) * len(METHODS)):
            print("Already completed:", file_name)
            return saved

        raise ValueError("Saved experiment configuration mismatch")

    # Load cached features, labels and patient IDs
    X, y, groups = load_cached(
        encoder_id, dataset_id, features_dir, layer=layer, seed=seed)

    assert X.shape[1] == 768

    # Patient-aware repeated k-fold splitting
    splits = make_safe_splits(
        y, groups, n_folds=n_folds, n_repeats=n_repeats, seed=seed
    )

    runs = []
    shares = []
    luos = []
    loadings = []

    for i, (train_idx, val_idx) in enumerate(splits):

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 1. Train using all 768 features
        full = new_model(seed + i)
        full.fit(X_train, y_train)

        full_auc = auc(full, X_val, y_val)

        # 2. Score every feature using training data only
        share = total_gain_share(full, X.shape[1])   # XGBoost total_gain share
        luo = luo_score(X_train, y_train)            # class separability of each feature alone
        loading = pca_loading_score(X_train)         # share of the dominant (90%) variance, no labels
        shares.append(share.tolist())
        luos.append(luo.tolist())
        loadings.append(loading.tolist())

        # 3. Rank features from most to least important, one ranking per method
        rankings = {
            "gain": np.argsort(-share, kind="stable"),
            "luo": np.argsort(-luo, kind="stable"),
            "pca_loading": np.argsort(-loading, kind="stable"),
            # Chance baseline: a new random order on every split
            "random": np.random.default_rng([seed, i]).permutation(X.shape[1]),
        }

        # 4. Retrain with the top-k features of every ranking
        for method in METHODS:
            ranking = rankings[method]

            for k in K_VALUES:

                if k == X.shape[1]:
                    score = full_auc
                else:
                    selected = ranking[:k]

                    model = new_model(seed + i)
                    model.fit(X_train[:, selected], y_train)

                    score = auc(model, X_val[:, selected], y_val)

                runs.append({
                    "split": i + 1,
                    "repeat": i // n_folds + 1,
                    "fold": i % n_folds + 1,
                    "method": method,
                    "k": int(k),
                    "auc": float(score),
                    "delta_auc": float(score - full_auc)
                })

        if (i + 1) % 5 == 0 or i + 1 == n_splits:
            print(f"Completed {i+1}/{n_splits} splits")

    # 5. Save all results
    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "patient_split": groups is not None,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "n_splits": n_splits,
        "k_values": list(K_VALUES),
        "methods": list(METHODS),
        "runs": runs,
        "total_gain_share": shares,   # per split, from the training fold
        "luo_score": luos,            # per split, from the training fold
        "pca_loading_score": loadings # per split, from the training fold
    }

    with open(path, "w") as f:
        json.dump(result, f)

    print("Saved:", file_name)

    return result

print("feature_reduction function: OK")
