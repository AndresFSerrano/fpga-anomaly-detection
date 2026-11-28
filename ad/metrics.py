"""Anomaly scores and ROC figures of merit."""
from operator import itemgetter

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

PAPER_TABLE_1 = {
    ("ae", "IO"): {"leptoquark": (0.05, 95), "Ato4l": (3.56, 96), "hChToTauNu": (0.06, 96), "hToTauTau": (0.09, 87)},
    ("vae", "IO"): {"leptoquark": (0.07, 93), "Ato4l": (5.23, 95), "hChToTauNu": (0.08, 95), "hToTauTau": (0.11, 85)},
    ("vae", "KL"): {"leptoquark": (0.07, 92), "Ato4l": (5.27, 94), "hChToTauNu": (0.08, 94), "hToTauTau": (0.11, 81)},
    ("vae", "Rz"): {"leptoquark": (0.06, 86), "Ato4l": (4.05, 93), "hChToTauNu": (0.07, 88), "hToTauTau": (0.10, 76)},
}


def kl_score(mu, log_var):
    """KL divergence of the encoder Gaussian from N(0, 1), per event."""
    return -0.5 * np.sum(1.0 + log_var - mu ** 2 - np.exp(log_var), axis=-1)


def kl_poly_score(mu, log_var):
    """D_KL with exp(log_var) replaced by its second-order expansion: 0.5 * sum(mu^2 + log_var^2 / 2)."""
    return 0.5 * np.sum(mu ** 2 + 0.5 * log_var ** 2, axis=-1)


def rz_score(mu, log_var):
    """R_z = sum of mu^2 / sigma^2, per event (paper Eq. 3)."""
    return np.sum(mu ** 2 / np.exp(log_var), axis=-1)


def mu2_score(mu):
    """Sum of mu^2, per event; needs only the mu head."""
    return np.sum(mu ** 2, axis=-1)


def labeled(background, signal):
    """Concatenate scores with labels 0 for background and 1 for signal."""
    scores = np.concatenate([background, signal])
    labels = np.concatenate([np.zeros(len(background)), np.ones(len(signal))])
    return labels, scores


def auc(background, signal):
    """Area under the ROC curve."""
    return float(roc_auc_score(*labeled(background, signal)))


def threshold_at_fpr(background, fpr):
    """Score threshold that keeps a fraction fpr of the given background."""
    return float(np.quantile(background, 1.0 - fpr))


def efficiency_above(scores, threshold):
    """Fraction of events with a score strictly above the threshold."""
    return float(np.mean(scores > threshold))


def bootstrap_tail(background, signals, fpr, n_resamples=200, seed=42):
    """TPR at a background FPR for bootstrap resamples of the background and of each signal."""
    rng = np.random.default_rng(seed)
    values = {name: np.empty(n_resamples) for name in signals}
    for index in range(n_resamples):
        threshold = threshold_at_fpr(rng.choice(background, size=len(background)), fpr)
        for name, signal in signals.items():
            values[name][index] = efficiency_above(rng.choice(signal, size=len(signal)), threshold)
    return values


def lsb_histogram(reference, candidate, lsb, edges=(0, 1, 2, 5, 17)):
    """Per-event max |difference| in LSB units, counted in bins that start at each edge."""
    worst = np.max(np.abs(np.asarray(candidate) - np.asarray(reference)), axis=-1) / lsb
    bins = np.searchsorted(np.asarray(edges, dtype=np.float64), np.rint(worst), side="right") - 1
    return np.bincount(bins, minlength=len(edges))


def tpr_at_fpr(background, signal, fpr):
    """Signal efficiency above the background score quantile that keeps a fraction fpr."""
    threshold = threshold_at_fpr(background, fpr)
    return efficiency_above(signal, threshold), threshold


def best_by_tail(candidates):
    """Pick the (name, mean TPR at 1e-5, mean TPR at 1e-4) tuple with the best tail, 1e-4 breaking ties."""
    return max(candidates, key=itemgetter(1, 2))


def roc_points(background, signal):
    """False and true positive rates of the ROC curve."""
    fpr, tpr, _ = roc_curve(*labeled(background, signal))
    return fpr, tpr
