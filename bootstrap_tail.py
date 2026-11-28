"""Bootstrap uncertainty of the trigger tail (FPR 1e-5) for the float encoder and the 12-bit circuit."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from ad.data import BACKGROUND_FILE, SIGNALS, flat_inputs, hardware_inputs, load_features, load_scaler, split_indices
from ad.hls import INPUT_TYPE, poly_score, quantize_fixed
from ad.metrics import PAPER_TABLE_1, bootstrap_tail, efficiency_above, threshold_at_fpr
from ad.models import configure_tensorflow
from ad.plots import SERIES_COLORS, TEXT, styled_axes
from convert_hls import keras_outputs, load_encoder

FPR = 1e-5
MODELS = {"float": "Float, β = 1", "circuit": "12-bit circuit"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--float-encoder", default="models/vae_stage2_encoder.keras")
    parser.add_argument("--circuit-encoder", default="models/vae_encoder_ptq12.h5")
    parser.add_argument("--results-dir", default="results/stage3")
    parser.add_argument("--n-resamples", type=int, default=200)
    return parser.parse_args()


def scores(encoder, inputs):
    """Polynomial D_KL score of an encoder for each named input array."""
    return {name: poly_score(*keras_outputs(encoder, x)) for name, x in inputs.items()}


def tail_rows(label, background, signals, n_resamples):
    """Central TPR at FPR 1e-5 and the 68 % bootstrap interval, per signal."""
    threshold = threshold_at_fpr(background, FPR)
    resamples = bootstrap_tail(background, signals, FPR, n_resamples)
    rows = []
    for name, signal in signals.items():
        low, high = np.percentile(resamples[name], [16, 84])
        rows.append({"model": label, "signal": name, "tpr_pct": round(100 * efficiency_above(signal, threshold), 4),
                     "low_pct": round(100 * low, 4), "high_pct": round(100 * high, 4), "n_background": len(background),
                     "n_background_above": int(np.sum(background > threshold)), "n_resamples": n_resamples})
    return rows


def plot_tail(rows, path):
    """TPR at FPR 1e-5 per signal: paper values and this repo with 68 % bootstrap intervals."""
    figure, ax = plt.subplots(figsize=(8.0, 4.4))
    names = list(SIGNALS)
    positions = np.arange(len(names))
    paper = [PAPER_TABLE_1[("vae", "KL")][name][0] for name in names]
    ax.scatter(positions - 0.2, paper, marker="s", s=40, color=TEXT, label="Paper, VAE $D_{KL}$", zorder=3)
    for offset, (index, (model, label)) in zip((0.0, 0.2), enumerate(MODELS.items())):
        selected = [next(row for row in rows if row["model"] == model and row["signal"] == name) for name in names]
        centre = np.array([row["tpr_pct"] for row in selected])
        errors = np.array([[row["tpr_pct"] - row["low_pct"] for row in selected], [row["high_pct"] - row["tpr_pct"] for row in selected]])
        ax.errorbar(positions + offset, centre, yerr=errors, fmt="o", color=SERIES_COLORS[index], capsize=4, label=label, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels([SIGNALS[name][1] for name in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("Signal efficiency at FPR 10$^{-5}$ [%]")
    ax.set_title("Trigger tail with 68 % bootstrap intervals (test background)")
    styled_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def main():
    args = parse_args()
    configure_tensorflow(42)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    _, _, test_idx = split_indices(len(features), info["seed"])
    test = features[test_idx]
    del features
    signal_features = {name: load_features(data_dir / filename) for name, (filename, _) in SIGNALS.items()}

    float_encoder = keras.models.load_model(args.float_encoder, compile=False)
    float_inputs = {"background": flat_inputs(test), **{name: flat_inputs(values) for name, values in signal_features.items()}}
    float_scores = scores(float_encoder, float_inputs)
    del float_inputs
    circuit_inputs = {"background": quantize_fixed(hardware_inputs(test), *INPUT_TYPE).astype(np.float32),
                      **{name: quantize_fixed(hardware_inputs(values), *INPUT_TYPE).astype(np.float32)
                         for name, values in signal_features.items()}}
    circuit_scores = scores(load_encoder(args.circuit_encoder), circuit_inputs)
    del circuit_inputs

    rows = []
    for model, model_scores in (("float", float_scores), ("circuit", circuit_scores)):
        background = model_scores.pop("background")
        rows += tail_rows(model, background, model_scores, args.n_resamples)
    with open(results_dir / "tail_uncertainty.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    plot_tail(rows, results_dir / "tail_uncertainty.png")


if __name__ == "__main__":
    main()
