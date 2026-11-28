"""Quantize the VAE encoder with QKeras (QAT by distillation and PTQ), scan the bit width and evaluate D_KL on the test split."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hls4ml
import numpy as np
import yaml
from tensorflow import keras

from ad.data import BACKGROUND_FILE, SIGNALS, flat_inputs, hardware_inputs, load_features, load_scaler, split_indices
from ad.metrics import PAPER_TABLE_1, auc, kl_poly_score, kl_score, rz_score, tpr_at_fpr
from ad.models import configure_tensorflow
from ad.plots import plot_series_panels
from ad.quantized import build_quantized_encoder, compile_distillation, load_float_weights, profile_ranges

FPRS = {"1e-5": 1e-5, "1e-4": 1e-4}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 6, 8, 10, 12, 16])
    parser.add_argument("--float-encoder", default="vae_stage2_encoder")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--clipnorm", type=float, default=1.0)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results/stage2")
    return parser.parse_args()


def encoder_outputs(encoder, x, batch_size=8192):
    """Encoder (mu, log_var) as float64 arrays."""
    return [array.astype(np.float64) for array in encoder.predict(x, batch_size=batch_size, verbose=0)]


def latent_scores(encoder, x):
    """D_KL, its exp-free approximation and R_z from the encoder outputs."""
    mu, log_var = encoder_outputs(encoder, x)
    return {"KL": kl_score(mu, log_var), "KLpoly": kl_poly_score(mu, log_var), "Rz": rz_score(mu, log_var)}


def score_rows(method, bits, encoder, background_x, signals, scores):
    """AUC and TPR at the test-background thresholds for each signal and score."""
    background = latent_scores(encoder, background_x)
    rows = []
    for signal, x in signals.items():
        signal_scores = latent_scores(encoder, x)
        for score in scores:
            row = {"method": method, "bits": bits, "score": score, "signal": signal,
                   "auc_pct": round(100 * auc(background[score], signal_scores[score]), 2)}
            for label, fpr in FPRS.items():
                row[f"tpr_at_fpr_{label}_pct"] = round(100 * tpr_at_fpr(background[score], signal_scores[score], fpr)[0], 4)
            rows.append(row)
    return rows


def add_ratios(rows, reference):
    """Ratio of each D_KL figure of merit to the float D_KL value for the same signal, plus paper values."""
    for row in rows:
        base = reference[row["signal"]]
        for key in ["auc_pct", "tpr_at_fpr_1e-5_pct", "tpr_at_fpr_1e-4_pct"]:
            comparable = row["score"] in ("KL", "KLpoly") and base[key] > 0
            row[f"ratio_{key[:-4]}"] = round(row[key] / base[key], 4) if comparable else ""
        paper = PAPER_TABLE_1.get(("vae", row["score"]), {}).get(row["signal"], ("", ""))
        row["paper_auc_pct"], row["paper_tpr_at_fpr_1e-5_pct"] = (paper[1], paper[0]) if row["method"] == "float" else ("", "")
    return rows


def write_rows(path, rows):
    """Write a list of dicts as CSV."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_ratio(rows, method, bits, key):
    """Mean over signals of a D_KL ratio column for one method and bit width."""
    return float(np.mean([row[key] for row in rows if row["method"] == method and row["bits"] == bits and row["score"] == "KL"]))


def passes(rows, method, bits, tolerance):
    """True when the mean D_KL TPR ratios to float at FPR 1e-5 and 1e-4 are both within tolerance."""
    return all(mean_ratio(rows, method, bits, key) >= 1.0 - tolerance for key in ["ratio_tpr_at_fpr_1e-5", "ratio_tpr_at_fpr_1e-4"])


def plot_bit_scan(rows, bits_list, path):
    """TPR at FPR 1e-5 and AUC of D_KL versus bit width, QAT and PTQ, float reference dashed."""
    panels = []
    for key, ylabel, yscale in [("tpr_at_fpr_1e-5_pct", "Signal efficiency at FPR $10^{-5}$ [%]", "log"),
                                ("auc_pct", "AUC [%]", "linear")]:
        for method in ["qat", "ptq"]:
            series = []
            for index, (name, (_, label)) in enumerate(SIGNALS.items()):
                values = [row[key] for bits in bits_list for row in rows
                          if row["method"] == method and row["bits"] == bits and row["signal"] == name and row["score"] == "KL"]
                reference = [row[key] for row in rows if row["method"] == "float" and row["signal"] == name and row["score"] == "KL"]
                series.append((label, bits_list, values, index, False))
                series.append(("_float", [bits_list[0], bits_list[-1]], reference * 2, index, True))
            panels.append((f"{method.upper()} (dashed: float)", ylabel, yscale, series))
    plot_series_panels(panels, path, r"Quantized VAE encoder, $D_{KL}$ score (test split)", "Bit width")


def main():
    args = parse_args()
    configure_tensorflow(args.seed)
    data_dir, models_dir, results_dir = Path(args.data_dir), Path(args.models_dir), Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    _, _, info = load_scaler(models_dir / "pt_scaler.json")
    float_encoder = keras.models.load_model(models_dir / f"{args.float_encoder}.keras", compile=False)

    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    train_idx, val_idx, test_idx = split_indices(len(features), info["seed"])
    raw_val = flat_inputs(features[val_idx])
    teacher_train = encoder_outputs(float_encoder, flat_inputs(features[train_idx]))
    teacher_val = encoder_outputs(float_encoder, raw_val)
    x_train, x_val = hardware_inputs(features[train_idx]), hardware_inputs(features[val_idx])
    raw_test, x_test = flat_inputs(features[test_idx]), hardware_inputs(features[test_idx])
    del features
    signal_features = {name: load_features(data_dir / filename) for name, (filename, _) in SIGNALS.items()}
    raw_signals = {name: flat_inputs(values) for name, values in signal_features.items()}
    signals = {name: hardware_inputs(values) for name, values in signal_features.items()}
    del signal_features

    ranges = profile_ranges(float_encoder, raw_val)
    with open(results_dir / "ranges.json", "w", encoding="utf-8") as handle:
        json.dump(ranges, handle, indent=2)
    print("ranges", ranges, flush=True)
    rows = score_rows("float", 32, float_encoder, raw_test, raw_signals, ["KL", "KLpoly", "Rz"])
    del raw_val, raw_test, raw_signals
    reference = {row["signal"]: row for row in rows if row["score"] == "KL"}

    encoders = {}
    for bits in args.bits:
        encoder = build_quantized_encoder(bits, ranges)
        load_float_weights(float_encoder, encoder)
        rows += score_rows("ptq", bits, encoder, x_test, signals, ["KL", "KLpoly"])
        encoders[("ptq", bits)] = encoder

        keras.utils.set_random_seed(args.seed)
        encoder = build_quantized_encoder(bits, ranges)
        load_float_weights(float_encoder, encoder)
        compile_distillation(encoder, *teacher_train, args.learning_rate, args.clipnorm)
        stopper = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
        start = time.time()
        history = encoder.fit(x_train, teacher_train, validation_data=(x_val, teacher_val), epochs=args.epochs,
                              batch_size=args.batch_size, callbacks=[stopper], verbose=2)
        print(f"qat {bits} bits: {time.time() - start:.1f} s, {len(history.history['loss'])} epochs", flush=True)
        rows += score_rows("qat", bits, encoder, x_test, signals, ["KL", "KLpoly"])
        encoders[("qat", bits)] = encoder
        write_rows(results_dir / "metrics.csv", add_ratios(rows, reference))
        print([row for row in rows if row["bits"] == bits], flush=True)

    add_ratios(rows, reference)
    write_rows(results_dir / "metrics.csv", rows)
    plot_bit_scan(rows, args.bits, results_dir / "bit_scan.png")

    passing = [(method, bits) for bits in sorted(args.bits) for method in ["qat", "ptq"]
               if passes(rows, method, bits, args.tolerance)]
    method, bits = passing[0] if passing else ("ptq", max(args.bits))
    encoder = encoders[(method, bits)]
    encoder.save(models_dir / f"vae_encoder_{method}{bits}.h5")
    config = hls4ml.utils.config_from_keras_model(encoder, granularity="name", backend="Vivado")
    with open(results_dir / f"hls4ml_config_{method}{bits}.yml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    summary = {"recommended": {"method": method, "bits": bits}, "passing": passing, "tolerance": args.tolerance,
               "mean_ratio_tpr_1e-5": {f"{name}{size}": mean_ratio(rows, name, size, "ratio_tpr_at_fpr_1e-5")
                                       for size in args.bits for name in ["qat", "ptq"]},
               "mean_ratio_tpr_1e-4": {f"{name}{size}": mean_ratio(rows, name, size, "ratio_tpr_at_fpr_1e-4")
                                       for size in args.bits for name in ["qat", "ptq"]}}
    with open(results_dir / "recommendation.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("summary", summary, flush=True)


if __name__ == "__main__":
    main()
