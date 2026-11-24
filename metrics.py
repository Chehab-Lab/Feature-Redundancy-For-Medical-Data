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


def pca_loading_score(X, variance=0.9):

    # Same standardised PCA as pca(): the components that explain more than 90% of the variance
    X = StandardScaler().fit_transform(X)
    model = PCA(n_components=variance, svd_solver="full").fit(X)

    # Importance of feature k: its squared loading on every kept component, weighted by the
    # share of variance the component explains. This is feature k's communality (the share of
    # its variance the 90% subspace reconstructs) / n_features: features lying in the dominant,
    # shared directions score high, idiosyncratic features score low. Labels are not used.
    return model.explained_variance_ratio_ @ model.components_ ** 2   # (features,)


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


def _test_pca_loading_score():

    rng = np.random.default_rng(0)

    # Like an embedding: features 0-59 driven by 3 shared factors, features 60-79 idiosyncratic noise
    factors = rng.normal(size=(1000, 3))
    shared = np.repeat(factors, 20, axis=1) + 0.1 * rng.normal(size=(1000, 60))
    X = np.hstack([shared, rng.normal(size=(1000, 20))])
    scores = pca_loading_score(X)

    # 1. One non-negative score per feature
    assert scores.shape == (80,) and np.all(scores >= 0), "Should return one non-negative score per feature"

    # 2. The features lying in the dominant subspace rank first
    assert set(np.argsort(-scores)[:60]) == set(range(60)), "Shared-factor features should rank first"

    # 3. Scores sum to the explained variance kept (loadings are unit vectors)
    model = PCA(n_components=0.9, svd_solver="full").fit(StandardScaler().fit_transform(X))
    assert np.isclose(scores.sum(), model.explained_variance_ratio_.sum()), "Should sum to the variance kept"

    print("pca_loading_score: OK")
    return True
