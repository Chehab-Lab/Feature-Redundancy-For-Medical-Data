from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit, cross_validate
import numpy as np
import xgboost as xgb
import torch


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

    # Every current dataset: split by patient, not by image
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


def train_xgboost(X, y, groups=None, seed=0):

    # 20 random (train, validation) splits, 60% / 40%, every class in both;
    # by patient when groups (the patient of each image) is given
    splits = make_safe_splits(y, groups, n_splits=20, seed=seed)

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=seed,
    )

    # Validation AUC: 2 classes -> ROC AUC, more -> one-vs-rest AUC averaged over the classes
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"

    # Train and validate one model per split
    results = cross_validate(model, X, y, cv=splits, scoring=scoring, return_estimator=True)

    # Every trained model and its validation AUC
    return results["estimator"], results["test_score"]
