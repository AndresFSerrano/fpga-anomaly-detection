"""Loading and preprocessing of the LHC anomaly detection challenge events."""
import json

import h5py
import numpy as np

N_OBJECTS = 19
N_FEATURES = 3
N_INPUTS = N_OBJECTS * N_FEATURES
ETA_LIMITS = np.array([0.0] + [3.0] * 4 + [2.1] * 4 + [4.0] * 10, dtype=np.float32)
SPLIT_FRACTIONS = (0.5, 0.1, 0.4)
PT_SCALE = 256.0
INPUT_BITS = 16
INPUT_INTEGER_BITS = 3
INPUT_MAX = 2.0 ** INPUT_INTEGER_BITS - 2.0 ** (INPUT_INTEGER_BITS + 1 - INPUT_BITS)
BACKGROUND_FILE = "background_for_training.h5"
SIGNALS = {
    "leptoquark": ("leptoquark_LOWMASS_lepFilter_13TeV.h5", r"$\mathrm{LQ} \to b\tau$"),
    "Ato4l": ("Ato4l_lepFilter_13TeV.h5", r"$A \to 4\ell$"),
    "hChToTauNu": ("hChToTauNu_13TeV_PU20.h5", r"$h^{\pm} \to \tau\nu$"),
    "hToTauTau": ("hToTauTau_13TeV_PU20.h5", r"$h^{0} \to \tau\tau$"),
}


def clean_features(particles):
    """Keep (pT, eta, phi) and zero the eta and phi of slots with pT = 0."""
    features = np.array(particles[:, :, :N_FEATURES], dtype=np.float32)
    features[features[:, :, 0] <= 0] = 0.0
    return features


def load_features(path, max_events=None, chunk_size=500000):
    """Read the Particles dataset in chunks and return (N, 19, 3) float32 features."""
    with h5py.File(path, "r") as handle:
        dataset = handle["Particles"]
        n_events = len(dataset) if max_events is None else min(max_events, len(dataset))
        features = np.empty((n_events, N_OBJECTS, N_FEATURES), dtype=np.float32)
        for start in range(0, n_events, chunk_size):
            stop = min(start + chunk_size, n_events)
            features[start:stop] = clean_features(dataset[start:stop])
    return features


def presence_mask(features):
    """Elementwise mask: 1 for real entries, 0 for zero padding."""
    return (features != 0).astype(np.float32)


def split_indices(n_events, seed, fractions=SPLIT_FRACTIONS):
    """Shuffle event indices and cut them into train, validation and test."""
    order = np.random.default_rng(seed).permutation(n_events)
    n_train = int(fractions[0] * n_events)
    n_val = int(fractions[1] * n_events)
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def fit_pt_scaler(features):
    """Per-slot mean and standard deviation of pT over real objects only."""
    pt = features[:, :, 0].astype(np.float64)
    present = pt > 0
    counts = np.maximum(present.sum(axis=0), 1)
    mean = np.where(present, pt, 0.0).sum(axis=0) / counts
    variance = np.where(present, (pt - mean) ** 2, 0.0).sum(axis=0) / counts
    std = np.sqrt(variance)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def flat_inputs(features):
    """Flatten (N, 19, 3) features into the (N, 57) network input."""
    return features.reshape(len(features), N_INPUTS)


def hardware_inputs(features):
    """Flat input with pT / 256 clipped to the ap_fixed<16,4> range; eta and phi unchanged."""
    scaled = features.copy()
    scaled[:, :, 0] = np.minimum(scaled[:, :, 0] / PT_SCALE, INPUT_MAX)
    return flat_inputs(scaled)


def packed_targets(features, pt_mean, pt_std):
    """Target with standardized pT for real objects, concatenated with its padding mask."""
    mask = presence_mask(features)
    target = features.copy()
    target[:, :, 0] = (target[:, :, 0] - pt_mean) / pt_std * mask[:, :, 0]
    return np.concatenate([flat_inputs(target), flat_inputs(mask)], axis=1)


def save_scaler(path, pt_mean, pt_std, info):
    """Write the pT scaler and split information to a JSON file."""
    payload = {"pt_mean": pt_mean.tolist(), "pt_std": pt_std.tolist(), **info}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_scaler(path):
    """Read the pT scaler written by save_scaler."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return np.array(payload["pt_mean"], dtype=np.float32), np.array(payload["pt_std"], dtype=np.float32), payload
