from sklearn.model_selection import StratifiedShuffleSplit, cross_validate
import numpy as np
import xgboost as xgb
import torch


def train_xgboost(X, y, seed=0):

    # 20 random (train, validation) splits,
    # 60% train / 40% validation, same class balance in both
    sss = StratifiedShuffleSplit(n_splits=20, train_size=0.6, test_size=0.4, random_state=seed)
    splits = list(sss.split(X, y))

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
