from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np


def luo_score(X, y, eps=1e-12):

    # Luo et al. (2022): importance of feature k for 2 classes a, b
    #   w_k = |mean_a,k - mean_b,k| / (std_a,k + std_b,k)
    # Multi-class: average w_k over every pair of classes (2 classes -> exactly Luo)
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes, got {len(classes)}")

    means = np.stack([X[y == c].mean(axis=0) for c in classes])   # (classes, features)
    stds = np.stack([X[y == c].std(axis=0) for c in classes])     # (classes, features)

    # w_k of every pair of classes: (classes, classes, features)
    pair_scores = np.abs(means[:, None] - means[None]) / (stds[:, None] + stds[None] + eps)

    # Keep each pair once (a < b) and average over the pairs
    a, b = np.triu_indices(len(classes), k=1)
    return pair_scores[a, b].mean(axis=0)   # (features,)


def pca(X, variance=0.9):

    # Standardise every feature (mean 0, std 1) so a few large features do not dominate
    X = StandardScaler().fit_transform(X)

    # Smallest number of components that explain more than 90% of the variance
    model = PCA(n_components=variance, svd_solver="full").fit(X)

    # Every image projected on those components: (images, n_components), ready for luo_score
    return model.n_components_, model.transform(X)


def _test_luo_score():

    # 1. Hand-computed: means 0 and 2, stds 1 and 1 -> |0 - 2| / (1 + 1) = 1
    X = np.array([[-1.0], [1.0], [1.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    assert np.isclose(luo_score(X, y)[0], 1), "Should match Luo's formula"

    # 2. Labels that are not 0, 1, 2 (e.g. JCBTD's 1, 2, 3) give the same scores
    X = np.array([[0.0], [1.0], [5.0], [6.0], [10.0], [11.0]])
    assert np.allclose(luo_score(X, np.array([0, 0, 1, 1, 2, 2])), luo_score(X, np.array([1, 1, 2, 2, 3, 3]))), \
        "Label values should not matter"

    # 3. Constant feature (std 0 in every class) -> 0, not NaN
    X = np.ones((4, 1))
    y = np.array([0, 0, 1, 1])
    assert luo_score(X, y)[0] == 0, "Constant feature should give 0, not NaN"

    # 4. One score per feature
    assert luo_score(np.zeros((4, 7)), y).shape == (7,), "Should return one score per feature"

    print("luo_score: OK")
    return True
