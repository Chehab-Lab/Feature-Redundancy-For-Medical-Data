from feature_analysis import load_features, save_result, _validation_auc
from training import make_safe_splits
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import numpy as np
import json
import os


# Inverse L2 strength of the logistic regression tried in the inner cross-validation
C_GRID = np.logspace(-4, 2, 7).tolist()   # 1e-4 ... 1e2


def new_probe(seed=0):

    # Linear probe: standardised features -> L2 logistic regression (multinomial for > 2 classes)
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, random_state=seed))


def tune_probe(X, y, groups=None, seed=0, n_inner_folds=5, c_grid=C_GRID):

    # Inner cross-validation on the training set only: n_inner_folds folds, by patient when
    # groups is given, every class in every fold (same rules as the outer splits)
    inner_splits = make_safe_splits(y, groups, n_folds=n_inner_folds, n_repeats=1, seed=seed)

    # Best C by mean inner validation AUC, then refit on the whole training set
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"
    search = GridSearchCV(new_probe(seed), {"logisticregression__C": c_grid},
                          scoring=scoring, cv=inner_splits, refit=True, n_jobs=-1)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_["logisticregression__C"]


def probe_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda",
                   n_inner_folds=5, c_grid=C_GRID):

    n_folds, n_repeats = 5, 4

    # Reuse a completed run with the same configuration
    file_name = f"probe__{encoder_id.replace('/', '_')}__{dataset_id.replace('/', '_')}__layer{layer}__seed{seed}.json"
    path = os.path.join(results_dir, file_name)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if (saved.get("n_folds") == n_folds
                and saved.get("n_repeats") == n_repeats
                and saved.get("n_inner_folds") == n_inner_folds
                and saved.get("c_grid") == list(c_grid)
                and len(saved.get("aucs", [])) == n_folds * n_repeats):
            print(f"Already completed: {path}")
            return saved
        raise ValueError(f"{path} was saved with another configuration; delete it to run again")

    # Features from FRFMD_FEATURES_CACHE, extracted if not cached yet
    X, y, groups = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)
    groups = None if groups is None else np.asarray(groups)

    # Outer loop: the same 20 patient-level splits as xgb_score_analysis (5 folds x 4 repeats,
    # same seed), so the probe AUCs are paired split by split with the XGBoost AUCs
    splits = make_safe_splits(y, groups, n_folds=n_folds, n_repeats=n_repeats, seed=seed)

    aucs, best_cs = [], []
    for train_idx, val_idx in splits:
        train_groups = None if groups is None else groups[train_idx]

        # C tuned inside the training fold only; the validation fold is never seen before scoring
        model, best_c = tune_probe(X[train_idx], y[train_idx], train_groups, seed, n_inner_folds, c_grid)
        aucs.append(_validation_auc(model, X[val_idx], y[val_idx]))
        best_cs.append(float(best_c))

    aucs = np.array(aucs)
    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "n_inner_folds": n_inner_folds,
        "c_grid": list(c_grid),
        "best_c": best_cs,                 # per split, C chosen by the inner cross-validation
        "mean_auc": float(aucs.mean()),
        "std_auc": float(aucs.std()),      # spread of the validation AUC over the 20 splits
        "aucs": aucs.tolist(),             # every split's AUC, repeat by repeat, fold by fold
    }
    save_result(result, "probe", encoder_id, dataset_id, results_dir, layer, seed)
    return result
