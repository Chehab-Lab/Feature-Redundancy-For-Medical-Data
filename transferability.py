from feature_analysis import load_features, save_result, random_baseline
from metrics import pca, snr
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
import numpy as np
import itertools
import json
import time
import os


# Transferability estimators: scores computed on the frozen features, no classifier trained.
# Every function takes X (images, features) and y with labels 0..K-1; higher score = better.

def logme(X, y):

    # LogME (You et al., 2021): log marginal evidence of a Bayesian linear model from the features
    # to the one-hot label of each class, maximised over the prior precision alpha and noise
    # precision beta by fixed-point iteration, divided by n and averaged over the classes
    F = X.astype(np.float64)
    n, d = F.shape
    u, s, _ = np.linalg.svd(F, full_matrices=False)
    s2 = s ** 2
    r = len(s)

    evidences = []
    for c in np.unique(y):
        t = (y == c).astype(np.float64)
        x2 = (u.T @ t) ** 2
        res_out = t @ t - x2.sum()   # part of t outside the span of the features

        alpha, beta = 1.0, 1.0
        for _ in range(100):
            denom = alpha + beta * s2
            gamma = (beta * s2 / denom).sum()
            m2 = (beta ** 2 * s2 * x2 / denom ** 2).sum()
            res2 = (alpha ** 2 * x2 / denom ** 2).sum() + res_out
            new_alpha = gamma / (m2 + 1e-5)
            new_beta = (n - gamma) / (res2 + 1e-5)
            converged = abs(new_alpha / new_beta - alpha / beta) / (alpha / beta) < 1e-4
            alpha, beta = new_alpha, new_beta
            if converged:
                break

        denom = alpha + beta * s2
        m2 = (beta ** 2 * s2 * x2 / denom ** 2).sum()
        res2 = (alpha ** 2 * x2 / denom ** 2).sum() + res_out
        logdet = np.log(denom).sum() + (d - r) * np.log(alpha)
        evidence = (d / 2 * np.log(alpha) + n / 2 * np.log(beta) - alpha / 2 * m2
                    - beta / 2 * res2 - logdet / 2 - n / 2 * np.log(2 * np.pi))
        evidences.append(evidence / n)
    return float(np.mean(evidences))


def hscore_reg(X, y):

    # Shrinkage-regularised H-score: tr(Cov(f)^-1 Cov(E[f | y])), with the feature covariance
    # estimated by Ledoit-Wolf shrinkage so it stays invertible when features outnumber images
    F = X.astype(np.float64)
    F = F - F.mean(axis=0)
    cov = LedoitWolf(assume_centered=True).fit(F).covariance_

    # Every image replaced by the mean feature vector of its class
    G = np.zeros_like(F)
    for c in np.unique(y):
        G[y == c] = F[y == c].mean(axis=0)
    cov_g = G.T @ G / len(y)
    return float(np.trace(np.linalg.pinv(cov, rcond=1e-15) @ cov_g))


def gbc(X, y, n_components=64, seed=0):

    # GBC (Pandy et al., 2022): every class a diagonal Gaussian on the first n_components PCA
    # components; minus the sum of the Bhattacharyya coefficients over every ordered pair of
    # classes (overlap between classes -> lower score)
    Z = PCA(n_components=min(n_components, X.shape[1]), random_state=seed).fit_transform(X)
    classes = np.unique(y)
    mu = np.stack([Z[y == c].mean(axis=0) for c in classes])
    var = np.stack([Z[y == c].var(axis=0) + 1e-6 for c in classes])

    total = 0.0
    for i, j in itertools.combinations(range(len(classes)), 2):
        v = (var[i] + var[j]) / 2
        distance = (0.125 * np.sum((mu[i] - mu[j]) ** 2 / v)
                    + 0.5 * (np.sum(np.log(v)) - 0.5 * np.sum(np.log(var[i])) - 0.5 * np.sum(np.log(var[j]))))
        total += np.exp(-distance)
    return float(-2 * total)   # each unordered pair counted twice


def _coding_rate(Z, eps):

    # Rate-distortion of Z at distortion eps: 1/2 log det(I + Z^T Z / (n eps))
    n, d = Z.shape
    _, rate = np.linalg.slogdet(np.eye(d) + (1.0 / (n * eps)) * Z.T @ Z)
    return 0.5 * rate


def transrate(X, y, eps=1e-4):

    # TransRate (Huang et al., 2022), as in the official implementation: coding rate of all the
    # features minus the (scaled) coding rates of each class's features
    Z = X.astype(np.float64)
    Z = Z - Z.mean(axis=0, keepdims=True)
    K = int(y.max() + 1)
    rate_all = _coding_rate(Z, eps)
    rate_classes = sum(_coding_rate(Z[y == k], eps) for k in range(K))
    return float(rate_all - rate_classes / (2 * K))


def nleep(X, y, comps_per_class=5, variance=0.8, seed=0):

    # NLEEP (Li et al., 2022): LEEP where the source "labels" are the posteriors of a diagonal GMM
    # (comps_per_class components per class) fitted on the PCA components keeping `variance`
    Z = PCA(n_components=variance, svd_solver="full", random_state=seed).fit_transform(X)
    C = int(y.max() + 1)
    gmm = GaussianMixture(comps_per_class * C, covariance_type="diag", reg_covar=1e-4,
                          max_iter=200, random_state=seed).fit(Z)
    theta = gmm.predict_proba(Z)                                   # (images, components)

    # Empirical P(y | component), then the mean log-likelihood of each image's true label
    joint = np.eye(C)[y].T @ theta / len(y)                        # (classes, components)
    cond = joint / (joint.sum(axis=0, keepdims=True) + 1e-12)
    p = (theta @ cond.T)[np.arange(len(y)), y]
    return float(np.mean(np.log(p + 1e-12)))


def pc_snr_excess(X, y, variance=0.9, seed=0):

    # SNR of every standardised PCA component keeping `variance` (as in pc_snr_analysis),
    # minus its shuffled-label baseline, clipped at 0: the separability above chance per component
    _, X_pca = pca(X, variance)
    excess = snr(X_pca, y) - random_baseline(X_pca, y, seed=seed)
    return np.clip(excess, 0, None)


def pc_snr_aggregate(excess, squared=True, aggregate="sum"):

    # One score from the per-component excesses: squared or not, then summed or averaged over
    # the kept components (sum grows with the number of components, mean does not)
    values = excess ** 2 if squared else excess
    return float(values.sum() if aggregate == "sum" else values.mean())


def pc_snr_score(X, y, variance=0.9, squared=True, aggregate="sum", seed=0):

    # PC-SNR of the paper: 90% variance, squared, summed
    return pc_snr_aggregate(pc_snr_excess(X, y, variance, seed), squared, aggregate)


def pc_snr_name(variance, squared, aggregate):

    # e.g. "PC-SNR(90,sq,sum)", "PC-SNR(95,abs,mean)"
    return f"PC-SNR({round(variance * 100)},{'sq' if squared else 'abs'},{aggregate})"


# The baselines; PC-SNR is computed separately, once per cutoff for all its variants
TRANSFERABILITY_METRICS = {
    "LogME": logme,
    "H-score(reg)": hscore_reg,
    "GBC": gbc,
    "TransRate": transrate,
    "NLEEP": nleep,
}

# PC-SNR variants: variance cutoff x squared or not x sum or mean (12 by default)
PC_SNR_CUTOFFS = (0.80, 0.90, 0.95)
PC_SNR_SQUARED = (True, False)
PC_SNR_AGGREGATES = ("sum", "mean")


def _result_path(analysis, encoder_id, dataset_id, results_dir, layer, seed):

    # Same file name as save_result
    file_name = f"{analysis}__{encoder_id.replace('/', '_')}__{dataset_id.replace('/', '_')}__layer{layer}__seed{seed}.json"
    return os.path.join(results_dir, file_name)


def transferability_analysis(encoder_id, dataset_id, results_dir, layer=-1, seed=0, batch_size=32, device="cuda",
                             cutoffs=PC_SNR_CUTOFFS, squared=PC_SNR_SQUARED, aggregates=PC_SNR_AGGREGATES):

    # Scores already saved for this encoder and dataset: only the missing (or failed) ones are computed
    path = _result_path("transferability", encoder_id, dataset_id, results_dir, layer, seed)
    scores, times = {}, {}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        scores, times = saved["scores"], saved["times_s"]

    def missing(name):
        return scores.get(name) is None

    baselines = [name for name in TRANSFERABILITY_METRICS if missing(name)]
    variants = {v: [(s, a) for s in squared for a in aggregates if missing(pc_snr_name(v, s, a))]
                for v in cutoffs}
    variants = {v: todo for v, todo in variants.items() if todo}
    if not baselines and not variants:
        print(f"Already computed: {path}")
        return saved

    # Features from FRFMD_FEATURES_CACHE, extracted if not cached yet
    X, y, _ = load_features(encoder_id, dataset_id, layer, seed, batch_size, device)
    X = np.asarray(X, dtype=np.float64)
    y = LabelEncoder().fit_transform(y)   # labels 0..K-1 (TransRate and NLEEP index by label)

    # Every baseline on the same features, with its run time; a failure gives None, not a crash
    for name in baselines:
        start = time.time()
        try:
            kwargs = {"seed": seed} if name in ("GBC", "NLEEP") else {}
            scores[name] = TRANSFERABILITY_METRICS[name](X, y, **kwargs)
        except Exception as e:
            print(f"{name} failed on {encoder_id} / {dataset_id}: {e}")
            scores[name] = None
        times[name] = time.time() - start

    # PC-SNR: PCA, SNR and shuffled baseline once per cutoff, then every squared / aggregate variant.
    # Each variant's time is the time of its cutoff (what computing it alone would cost)
    for variance, todo in variants.items():
        start = time.time()
        try:
            excess = pc_snr_excess(X, y, variance, seed)
        except Exception as e:
            print(f"PC-SNR({variance}) failed on {encoder_id} / {dataset_id}: {e}")
            excess = None
        elapsed = time.time() - start
        for sq, agg in todo:
            name = pc_snr_name(variance, sq, agg)
            scores[name] = None if excess is None else pc_snr_aggregate(excess, sq, agg)
            times[name] = elapsed

    result = {
        "encoder": encoder_id,
        "dataset": dataset_id,
        "layer": layer,
        "seed": seed,
        "scores": scores,     # higher = predicted to transfer better
        "times_s": times,
    }
    save_result(result, "transferability", encoder_id, dataset_id, results_dir, layer, seed)
    return result
