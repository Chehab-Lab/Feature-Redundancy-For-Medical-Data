from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate
import numpy as np
import xgboost as xgb
import torch


def make_safe_splits(y, groups=None, n_folds=5, n_repeats=4, seed=0, max_tries=30):

    # Repeated k-fold: n_repeats times, a new random partition into n_folds folds;
    # each fold is the validation set once, the other folds are the training set.
    # Returns n_repeats * n_folds (train, validation) splits, repeat by repeat.
    y = np.asarray(y)
    all_classes = set(np.unique(y))
    if groups is not None:
        groups = np.asarray(groups)

    # A different seed for every repeat (and every retry), all derived from seed
    rng = np.random.default_rng(seed)

    splits = []
    for repeat in range(n_repeats):

        for _ in range(max_tries):
            repeat_seed = int(rng.integers(2**31 - 1))

            # Datasets without patient IDs: folds by image, same class balance in every fold
            if groups is None:
                cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=repeat_seed)
                folds = list(cv.split(np.zeros(len(y)), y))

            # Datasets with patient IDs: folds by patient, class balance as close as possible
            else:
                cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=repeat_seed)
                folds = list(cv.split(np.zeros(len(y)), y, groups))

            # Every class in the training and the validation set of every fold, else reshuffle
            if all(set(np.unique(y[train_idx])) == all_classes and set(np.unique(y[val_idx])) == all_classes
                   for train_idx, val_idx in folds):
                break
        else:
            raise ValueError(f"Repeat {repeat + 1}: no {n_folds}-fold partition with every class "
                             f"in every fold after {max_tries} tries")

        for train_idx, val_idx in folds:
            # Verify no patient appears in both sets
            if groups is not None:
                assert set(groups[train_idx]).isdisjoint(groups[val_idx]), "A patient is in both sets"
            splits.append((train_idx, val_idx))

    return splits


def new_xgboost(seed=0, device=None):

    # The XGBoost classifier of every analysis: same hyperparameters everywhere
    if device is None or not torch.cuda.is_available():
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        tree_method="hist",
        device=device,
        random_state=seed,
    )


def train_xgboost(X, y, groups=None, seed=0, n_folds=5, n_repeats=4):

    # 5-fold cross-validation repeated 4 times = 20 (train, validation) splits;
    # by patient when groups (the patient of each image) is given
    splits = make_safe_splits(y, groups, n_folds=n_folds, n_repeats=n_repeats, seed=seed)

    model = new_xgboost(seed)

    # Validation AUC: 2 classes -> ROC AUC, more -> one-vs-rest AUC averaged over the classes
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"

    # Train and validate one model per split
    results = cross_validate(model, X, y, cv=splits, scoring=scoring, return_estimator=True)

    # Every trained model and its validation AUC, in the order of the splits
    return results["estimator"], results["test_score"]
