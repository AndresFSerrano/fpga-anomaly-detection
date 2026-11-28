"""Choose the VAE beta by the D_KL tail on held-out background, then retrain the chosen beta on the full training split."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from tensorflow import keras

import train
from ad.data import BACKGROUND_FILE, SIGNALS, flat_inputs, load_features, load_scaler, packed_targets, split_indices
from ad.metrics import auc, best_by_tail, kl_score, tpr_at_fpr
from ad.models import build_vae, compile_model, configure_tensorflow
from ad.plots import plot_series_panels

FPRS = {"1e-5": 1e-5, "1e-4": 1e-4}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--betas", type=float, nargs="+", default=[0.01, 0.1, 0.3, 0.5, 0.8, 1.0])
    parser.add_argument("--n-train", type=int, default=1000000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--clipnorm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results/stage2")
    return parser.parse_args()


def kl_of(encoder, x, batch_size=8192):
    """D_KL score of the encoder outputs, computed in float64."""
    mu, log_var = [array.astype(np.float64) for array in encoder.predict(x, batch_size=batch_size, verbose=0)]
    return kl_score(mu, log_var)


def write_rows(path, rows):
    """Write a list of dicts as CSV."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_scan(rows, betas, path):
    """Signal efficiency of D_KL at FPR 1e-5 and 1e-4 versus beta, one line per signal."""
    panels = []
    for label in FPRS:
        series = [(SIGNALS[name][1], betas, [float(row[f"tpr_at_fpr_{label}_pct"]) for row in rows if row["signal"] == name],
                   index, False) for index, name in enumerate(SIGNALS)]
        panels.append((f"FPR = {label} (held-out background)", r"$D_{KL}$ signal efficiency [%]", "log", series))
    plot_series_panels(panels, path, r"VAE $\beta$ scan, $D_{KL}$ score", r"$\beta$", xscale="log")


def main():
    args = parse_args()
    configure_tensorflow(args.seed)
    data_dir, models_dir, results_dir = Path(args.data_dir), Path(args.models_dir), Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pt_mean, pt_std, info = load_scaler(models_dir / "pt_scaler.json")

    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    train_idx, val_idx, _ = split_indices(len(features), info["seed"])
    fit_idx, spare_idx = train_idx[:args.n_train], train_idx[args.n_train:]
    x_fit, y_fit = flat_inputs(features[fit_idx]), packed_targets(features[fit_idx], pt_mean, pt_std)
    x_val, y_val = flat_inputs(features[val_idx]), packed_targets(features[val_idx], pt_mean, pt_std)
    x_select = np.concatenate([x_val, flat_inputs(features[spare_idx])])
    del features
    signals = {name: flat_inputs(load_features(data_dir / filename)) for name, (filename, _) in SIGNALS.items()}
    print(f"fit {len(x_fit)} validation {len(x_val)} selection background {len(x_select)}", flush=True)

    rows = []
    for beta in args.betas:
        keras.utils.set_random_seed(args.seed)
        vae, encoder = build_vae(beta)
        compile_model(vae, args.learning_rate, args.clipnorm, 1.0 - beta)
        stopper = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
        start = time.time()
        history = vae.fit(x_fit, y_fit, validation_data=(x_val, y_val), epochs=args.epochs,
                          batch_size=args.batch_size, callbacks=[stopper], verbose=0)
        seconds = time.time() - start
        background = kl_of(encoder, x_select)
        for name, x in signals.items():
            signal = kl_of(encoder, x)
            row = {"beta": beta, "signal": name, "auc_pct": round(100 * auc(background, signal), 2)}
            for label, fpr in FPRS.items():
                row[f"tpr_at_fpr_{label}_pct"] = round(100 * tpr_at_fpr(background, signal, fpr)[0], 4)
            row.update({"epochs": len(history.history["loss"]), "train_seconds": round(seconds, 1),
                        "val_kl": round(float(history.history["val_kl"][stopper.best_epoch]), 6),
                        "background_kl_median": float(np.median(background))})
            rows.append(row)
            print(row, flush=True)
        write_rows(results_dir / "beta_scan.csv", rows)

    candidates = []
    for beta in args.betas:
        selected = [row for row in rows if row["beta"] == beta]
        candidates.append((beta, float(np.mean([row["tpr_at_fpr_1e-5_pct"] for row in selected])),
                           float(np.mean([row["tpr_at_fpr_1e-4_pct"] for row in selected]))))
    chosen = best_by_tail(candidates)
    summary = {"chosen_beta": chosen[0], "mean_tpr_at_fpr_1e-5_pct": chosen[1], "mean_tpr_at_fpr_1e-4_pct": chosen[2],
               "candidates": candidates, "n_fit": len(x_fit), "n_selection_background": len(x_select)}
    with open(results_dir / "beta_choice.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("chosen", summary, flush=True)

    plot_scan(rows, args.betas, results_dir / "beta_scan.png")

    del x_fit, y_fit, x_val, y_val, x_select, signals
    train.main(train.parse_args(["vae", "--beta", str(chosen[0]), "--tag", "_stage2", "--seed", str(args.seed),
                                 "--data-dir", str(data_dir), "--models-dir", str(models_dir),
                                 "--results-dir", str(results_dir)]))


if __name__ == "__main__":
    main()
