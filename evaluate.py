"""Evaluate the float AE and VAE on the background test split and the four signal benchmarks."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from ad.data import BACKGROUND_FILE, SIGNALS, flat_inputs, load_features, load_scaler, packed_targets, split_indices
from ad.metrics import auc, kl_score, mu2_score, roc_points, rz_score, tpr_at_fpr
from ad.models import load_vae, masked_mse
from ad.plots import plot_roc_panels

SCORES = [("ae", "IO"), ("vae", "IO"), ("vae", "KL"), ("vae", "Rz"), ("vae", "mu2")]
SCORE_LABELS = {"IO": "IO (masked MSE)", "KL": r"$D_{KL}$", "Rz": r"$R_z$", "mu2": r"$\sum \mu^2$"}
PAPER_TABLE_1 = {
    ("ae", "IO"): {"leptoquark": (0.05, 95), "Ato4l": (3.56, 96), "hChToTauNu": (0.06, 96), "hToTauTau": (0.09, 87)},
    ("vae", "IO"): {"leptoquark": (0.07, 93), "Ato4l": (5.23, 95), "hChToTauNu": (0.08, 95), "hToTauTau": (0.11, 85)},
    ("vae", "KL"): {"leptoquark": (0.07, 92), "Ato4l": (5.27, 94), "hChToTauNu": (0.08, 94), "hToTauTau": (0.11, 81)},
    ("vae", "Rz"): {"leptoquark": (0.06, 86), "Ato4l": (4.05, 93), "hChToTauNu": (0.07, 88), "hToTauTau": (0.10, 76)},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results/stage1")
    parser.add_argument("--batch-size", type=int, default=8192)
    return parser.parse_args()


def io_score(model, x, y, batch_size):
    """Masked MSE between the target and the model reconstruction, per event."""
    output = model.predict(x, batch_size=batch_size, verbose=0)
    chunks = [masked_mse(tf.constant(y[i:i + batch_size]), tf.constant(output[i:i + batch_size])).numpy()
              for i in range(0, len(x), batch_size)]
    return np.concatenate(chunks)


def all_scores(features, pt_mean, pt_std, ae, vae, encoder, batch_size):
    """Every anomaly score of both models for one sample."""
    x, y = flat_inputs(features), packed_targets(features, pt_mean, pt_std)
    mu, log_var = [array.astype(np.float64) for array in encoder.predict(x, batch_size=batch_size, verbose=0)]
    return {
        ("ae", "IO"): io_score(ae, x, y, batch_size),
        ("vae", "IO"): io_score(vae, x, y, batch_size),
        ("vae", "KL"): kl_score(mu, log_var),
        ("vae", "Rz"): rz_score(mu, log_var),
        ("vae", "mu2"): mu2_score(mu),
    }


def main():
    args = parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    data_dir, models_dir, results_dir = Path(args.data_dir), Path(args.models_dir), Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pt_mean, pt_std, info = load_scaler(models_dir / "pt_scaler.json")
    ae = keras.models.load_model(models_dir / "ae.keras", compile=False)
    vae = load_vae(models_dir / "vae.keras")
    encoder = keras.models.load_model(models_dir / "vae_encoder.keras", compile=False)

    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    _, _, test_idx = split_indices(len(features), info["seed"])
    background = all_scores(features[test_idx], pt_mean, pt_std, ae, vae, encoder, args.batch_size)
    del features
    print(f"background test events {len(test_idx)}", flush=True)

    rows, curves = [], {}
    for signal, (filename, label) in SIGNALS.items():
        signal_scores = all_scores(load_features(data_dir / filename), pt_mean, pt_std, ae, vae, encoder, args.batch_size)
        for key in SCORES:
            tpr5, _ = tpr_at_fpr(background[key], signal_scores[key], 1e-5)
            tpr4, _ = tpr_at_fpr(background[key], signal_scores[key], 1e-4)
            area = auc(background[key], signal_scores[key])
            paper_tpr, paper_auc = PAPER_TABLE_1.get(key, {}).get(signal, ("", ""))
            rows.append({"model": key[0], "score": key[1], "signal": signal, "n_signal": len(signal_scores[key]),
                         "n_background": len(background[key]), "auc_pct": round(100 * area, 2),
                         "tpr_at_fpr_1e-5_pct": round(100 * tpr5, 3), "tpr_at_fpr_1e-4_pct": round(100 * tpr4, 3),
                         "paper_auc_pct": paper_auc, "paper_tpr_at_fpr_1e-5_pct": paper_tpr})
            curves[(key, signal)] = (label, area, *roc_points(background[key], signal_scores[key]))
            print(rows[-1], flush=True)

    with open(results_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ae_curves = [(f"{label} (AUC {area:.3f})", fpr, tpr) for label, area, fpr, tpr in
                 [curves[(("ae", "IO"), signal)] for signal in SIGNALS]]
    plot_roc_panels([("IO score", ae_curves)], results_dir / "roc_ae.png", "Dense AE (float)")
    vae_panels = []
    for signal, (_, label) in SIGNALS.items():
        panel = [(f"{SCORE_LABELS[key[1]]} (AUC {curves[(key, signal)][1]:.3f})", *curves[(key, signal)][2:])
                 for key in SCORES if key[0] == "vae"]
        vae_panels.append((label, panel))
    plot_roc_panels(vae_panels, results_dir / "roc_vae.png", "Dense VAE (float)")


if __name__ == "__main__":
    main()
