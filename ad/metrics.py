"""Anomaly scores and ROC figures of merit."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def kl_score(mu, log_var):
    """KL divergence of the encoder Gaussian from N(0, 1), per event."""
    return -0.5 * np.sum(1.0 + log_var - mu ** 2 - np.exp(log_var), axis=-1)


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


def tpr_at_fpr(background, signal, fpr):
    """Signal efficiency above the background score quantile that keeps a fraction fpr."""
    threshold = np.quantile(background, 1.0 - fpr)
    return float(np.mean(signal > threshold)), float(threshold)


def roc_points(background, signal):
    """False and true positive rates of the ROC curve."""
    fpr, tpr, _ = roc_curve(*labeled(background, signal))
    return fpr, tpr
