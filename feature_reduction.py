import os
import json
import numpy as np
import torch
import xgboost as xgb

from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit
from sklearn.metrics import roc_auc_score

# Experiment settings
K_VALUES = [25, 50, 100, 200, 400, 768]
N_SPLITS = 20

def make_safe_splits(y, groups=None, n_splits=20, seed=0):
    y = np.asarray(y)
    all_classes = set(np.unique(y))

    # Datasets without patient IDs (none of the current datasets): split by image
    if groups is None:
        cv = StratifiedShuffleSplit(
            n_splits=n_splits,
            train_size=0.6,
            test_size=0.4,
            random_state=seed
        )
        return list(cv.split(np.zeros(len(y)), y))

    # NIHChestXR, JCBTD, PAD-UFES-20, OCT2017: split by patient, not by image
    groups = np.asarray(groups)

    cv = GroupShuffleSplit(
        n_splits=n_splits * 30,
        train_size=0.6,
        test_size=0.4,
        random_state=seed
    )

    valid_splits = []

    for train_idx, val_idx in cv.split(
        np.zeros(len(y)), y, groups
    ):
        # Both sets must contain every class
        train_classes = set(np.unique(y[train_idx]))
        val_classes = set(np.unique(y[val_idx]))

        if train_classes != all_classes:
            continue

        if val_classes != all_classes:
            continue

        # Verify no patient appears in both sets
        train_patients = set(groups[train_idx])
        val_patients = set(groups[val_idx])

        assert train_patients.isdisjoint(val_patients)

        valid_splits.append((train_idx, val_idx))

        if len(valid_splits) == n_splits:
            break

    if len(valid_splits) < n_splits:
        raise ValueError(
            "Could not generate enough valid patient-level splits"
        )

    return valid_splits

print("Patient-aware splitting function: OK")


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
    seed=0, n_splits=N_SPLITS, layer=-1 ):

    os.makedirs(reduction_dir, exist_ok=True)

    # Unique filename: prevents mixing experiments
    k_tag = "-".join(map(str, K_VALUES))
    file_name = (
        f"reduction__{encoder_id.replace('/', '_')}__"
        f"{dataset_id.replace('/', '_')}__"
        f"layer{layer}__seed{seed}__splits{n_splits}__k{k_tag}.json"
    )
    path = os.path.join(reduction_dir, file_name)

    # Reuse completed results
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)

        if (saved["n_splits"] == n_splits
            and saved["k_values"] == K_VALUES
            and len(saved["runs"]) == n_splits * len(K_VALUES)):
            print("Already completed:", file_name)
            return saved

        raise ValueError("Saved experiment configuration mismatch")

    # Load cached features, labels and patient IDs
    X, y, groups = load_cached(
        encoder_id, dataset_id, features_dir, layer=layer, seed=seed)

    assert X.shape[1] == 768

    # Patient-aware splitting
    splits = make_safe_splits(
        y, groups, n_splits=n_splits, seed=seed
    )

    runs = []
    shares = []

    for i, (train_idx, val_idx) in enumerate(splits):

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 1. Train using all 768 features
        full = new_model(seed + i)
        full.fit(X_train, y_train)

        full_auc = auc(full, X_val, y_val)

        # 2. Calculate total_gain using training data only
        share = total_gain_share(full, X.shape[1])
        shares.append(share.tolist())

        # 3. Rank features from most to least important
        ranking = np.argsort(-share, kind="stable")

        # 4. Retrain with different numbers of features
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
        "n_splits": n_splits,
        "k_values": list(K_VALUES),
        "runs": runs,
        "total_gain_share": shares
    }

    with open(path, "w") as f:
        json.dump(result, f)

    print("Saved:", file_name)

    return result

print("feature_reduction function: OK")
