"""Train the float dense AE or VAE on the background training split."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow import keras

from ad.data import BACKGROUND_FILE, flat_inputs, fit_pt_scaler, load_features, packed_targets, save_scaler, split_indices
from ad.models import build_autoencoder, build_vae, compile_model
from ad.plots import plot_losses


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ae", "vae"], required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results/stage1")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--clipnorm", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="")
    return parser.parse_args()


def configure_tensorflow(seed):
    """Limit CPU threads and fix all random seeds."""
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(seed)


def main():
    args = parse_args()
    configure_tensorflow(args.seed)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(Path(args.data_dir) / BACKGROUND_FILE, args.max_events)
    train_idx, val_idx, test_idx = split_indices(len(features), args.seed)
    train, val = features[train_idx], features[val_idx]
    del features
    pt_mean, pt_std = fit_pt_scaler(train)
    split_info = {"seed": args.seed, "n_events": int(len(train_idx) + len(val_idx) + len(test_idx)),
                  "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx))}
    save_scaler(models_dir / "pt_scaler.json", pt_mean, pt_std, split_info)
    print("split", split_info, flush=True)

    x_train, y_train = flat_inputs(train), packed_targets(train, pt_mean, pt_std)
    x_val, y_val = flat_inputs(val), packed_targets(val, pt_mean, pt_std)
    del train, val

    name = f"{args.model}{args.tag}"
    if args.model == "ae":
        model = build_autoencoder()
        compile_model(model, args.learning_rate, args.clipnorm)
    else:
        model, encoder = build_vae(args.beta)
        compile_model(model, args.learning_rate, args.clipnorm, 1.0 - args.beta)
    model.summary(print_fn=print)

    stopper = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
    start = time.time()
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs,
                        batch_size=args.batch_size, callbacks=[stopper], verbose=2)
    seconds = time.time() - start
    print(f"training time {seconds:.1f} s over {len(history.history['loss'])} epochs", flush=True)

    model.save(models_dir / f"{name}.keras")
    if args.model == "vae":
        encoder.save(models_dir / f"{name}_encoder.keras")
    record = {key: [float(value) for value in values] for key, values in history.history.items()}
    record.update({"training_seconds": seconds, "best_epoch": int(stopper.best_epoch) + 1,
                   "beta": args.beta if args.model == "vae" else None, "clipnorm": args.clipnorm,
                   "learning_rate": args.learning_rate, "batch_size": args.batch_size, **split_info})
    with open(results_dir / f"history_{name}.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    plot_losses(record, results_dir / f"loss_{name}.png", f"Dense {args.model.upper()} training (float)")


if __name__ == "__main__":
    main()
