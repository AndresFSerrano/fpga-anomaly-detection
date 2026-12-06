"""Stage 5: distil the 12-bit teacher circuit into small QKeras students that regress its log score, and compare the tails."""
import argparse
import csv
import json
import os
import time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from tensorflow import keras

from ad.data import BACKGROUND_FILE, SIGNALS, hardware_inputs, load_features, load_scaler, split_indices
from ad.hls import INPUT_TYPE, poly_score, quantize_fixed, reference_forward
from ad.metrics import efficiency_above, threshold_at_fpr
from ad.models import configure_tensorflow
from ad.student import (STUDENT_INPUT_TYPE, build_student, describe, log_score_target, student_forward, student_inputs,
                        student_score)
from bootstrap_tail import FPR, tail_rows
from convert_hls import convert, load_encoder
from prepare_board import emulate, load_emulation

SEED_KEYS = ("seed", "epochs", "train_seconds", "val_weighted_mse", "val_correlation", "val_tail_correlation")
STUDENTS = {"s8": ([8], 8, 10), "s16": ([16], 8, 10), "s32": ([32], 8, 10), "s32_8": ([32, 8], 8, 10)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", nargs="*", default=list(STUDENTS))
    parser.add_argument("--n-train", type=int, default=2000000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--floor-quantile", type=float, default=0.9)
    parser.add_argument("--boost-quantile", type=float, default=0.99)
    parser.add_argument("--boost", type=float, default=10.0)
    parser.add_argument("--n-resamples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2])
    parser.add_argument("--tail-quantile", type=float, default=0.999)
    parser.add_argument("--teacher", default="models/vae_encoder_ptq12.h5")
    parser.add_argument("--teacher-dir", default="build/hls4ml_encoder")
    parser.add_argument("--ranges", default="results/stage2/ranges.json")
    parser.add_argument("--cache", default="build/stage5/teacher_scores.npz")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results/stage5")
    return parser.parse_args()


def board_inputs(features):
    """ap_fixed<16,4> values the board sends for (N, 19, 3) features."""
    return quantize_fixed(hardware_inputs(features), *INPUT_TYPE)


def teacher_emulation(args):
    """Double-precision entry of the teacher's hls4ml emulation, built as convert_hls.py does when build/ has none."""
    encoder_dir = Path(args.teacher_dir)
    if not (encoder_dir / "build_lib.sh").exists():
        ranges = json.loads(Path(args.ranges).read_text(encoding="utf-8"))
        convert(load_encoder(args.teacher), ranges, Namespace(strategy="Resource", reuse=19, output_dir=str(encoder_dir),
                                                               project="anomaly_encoder", dataflow=False))
    return load_emulation(encoder_dir, "anomaly_encoder")


def teacher_scores(args, samples):
    """Trigger score of the teacher circuit (its hls4ml emulation) for each named sample, cached under build/."""
    cache = Path(args.cache)
    if cache.exists():
        stored = np.load(cache)
        if all(name in stored.files and len(stored[name]) == len(x) for name, x in samples.items()):
            return {name: stored[name] for name in samples}, json.loads(str(stored["library"]))
    function, stamp = teacher_emulation(args)
    scores = {}
    for name, x in samples.items():
        start = time.time()
        scores[name] = poly_score(*emulate(function, x))
        print(f"teacher emulation {name}: {len(x)} events in {time.time() - start:.0f} s", flush=True)
    library = {"dir": args.teacher_dir, "library": f"anomaly_encoder-{stamp}.so"}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, library=json.dumps(library), **scores)
    return scores, library


def teacher_summary(args, library, scores, val_x):
    """What the target is, and how the emulated teacher compares with the exact fixed-point reference on validation."""
    reference = poly_score(*reference_forward(load_encoder(args.teacher), val_x))
    background = np.concatenate([scores["train"], scores["val"]])
    return {"teacher": "hls4ml emulation of the 12-bit PTQ encoder (the circuit), D_KL polynomial score",
            "model": args.teacher, **library, "target": "(log2(score) + 26) / 8, scores below 2^-26 at 0",
            "val_events": len(val_x), "val_identical_to_float64_reference": float(np.mean(reference == scores["val"])),
            "val_max_relative_difference": float(np.max(np.abs(reference - scores["val"]) / scores["val"])),
            "background_log2_quantiles": {str(q): round(float(np.log2(np.quantile(background, q))), 3)
                                          for q in (0.0, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 1.0)},
            "floor_quantile": args.floor_quantile, "boost_quantile": args.boost_quantile, "boost": args.boost}


def floored(target, floor):
    """Target with everything below floor raised to it, so the fit spends its capacity on the upper tail."""
    return np.maximum(target, floor).astype(np.float32)


def tail_weights(target, cut, boost):
    """Sample weights: boost for the events with target above cut, 1 for the rest."""
    return np.where(target > cut, boost, 1.0).astype(np.float32)


def tail_correlation(output, target, quantile):
    """Correlation of student output and target on the events whose target is above its quantile."""
    top = target > np.quantile(target, quantile)
    return float(np.corrcoef(output[top], target[top])[0, 1])


def train_student(name, spec, seed, data, args):
    """QAT of one student on the tail-weighted log-score target; returns the model, its history and the seconds it took."""
    hidden, weight_bits, activation_bits = spec
    keras.utils.set_random_seed(seed)
    model = build_student(hidden, weight_bits, activation_bits, name=f"student_{name}")
    model.compile(optimizer=keras.optimizers.Adam(args.learning_rate), loss="mse", weighted_metrics=[])
    callbacks = [keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5),
                 keras.callbacks.EarlyStopping(patience=args.patience, restore_best_weights=True)]
    start = time.time()
    history = model.fit(data["x_train"], data["y_train"], sample_weight=data["w_train"],
                        validation_data=(data["x_val"], data["y_val"], data["w_val"]), epochs=args.epochs,
                        batch_size=args.batch_size, callbacks=callbacks, verbose=2)
    history = {key: [float(value) for value in values] for key, values in history.history.items()}
    return model, history, time.time() - start


def central_tpr(model, evaluation):
    """TPR in percent at FPR 1e-5 of the test background, per signal, without resampling."""
    scores = {sample: student_score(student_forward(model, x)) for sample, x in evaluation.items()}
    threshold = threshold_at_fpr(scores["test"], FPR)
    return {name: round(100 * efficiency_above(scores[name], threshold), 4) for name in SIGNALS}


def write_rows(path, rows):
    """Rows of dictionaries as a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    configure_tensorflow(args.seed)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    train_idx, val_idx, test_idx = split_indices(len(features), info["seed"])
    samples = {"train": board_inputs(features[train_idx]), "val": board_inputs(features[val_idx]),
               "test": board_inputs(features[test_idx])}
    del features
    for name, (filename, _) in SIGNALS.items():
        samples[name] = board_inputs(load_features(data_dir / filename))
    teacher, library = teacher_scores(args, samples)
    summary = teacher_summary(args, library, teacher, samples["val"])

    rng = np.random.default_rng(args.seed)
    keep = np.sort(rng.choice(len(samples["train"]), size=min(args.n_train, len(samples["train"])), replace=False))
    target_train = log_score_target(teacher["train"][keep])
    floor = float(np.quantile(target_train, args.floor_quantile))
    cut = float(np.quantile(target_train, args.boost_quantile))
    target_val = floored(log_score_target(teacher["val"]), floor)
    data = {"x_train": student_inputs(samples["train"][keep]).astype(np.float32), "y_train": floored(target_train, floor),
            "w_train": tail_weights(target_train, cut, args.boost), "x_val": student_inputs(samples["val"]).astype(np.float32),
            "y_val": target_val, "w_val": tail_weights(target_val, cut, args.boost)}
    summary.update({"floor_target": floor, "boost_cut_target": cut, "seeds": args.seeds,
                    "seed_choice": f"highest validation correlation above the {args.tail_quantile} target quantile"})
    print(summary, flush=True)
    (results_dir / "teacher_target.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    evaluation = {name: student_inputs(samples[name]) for name in ["test", *SIGNALS]}
    teacher_signals = {name: teacher[name] for name in SIGNALS}
    rows = tail_rows("teacher", teacher["test"], teacher_signals, args.n_resamples)
    reference = {row["signal"]: row["tpr_pct"] for row in rows}
    records, seed_rows = [], []
    for name in args.students:
        hidden, weight_bits, activation_bits = STUDENTS[name]
        best = None
        for seed in args.seeds:
            model, history, seconds = train_student(name, STUDENTS[name], seed, data, args)
            val_output = student_forward(model, data["x_val"])
            seed_row = {"student": name, "seed": seed, "epochs": len(history["loss"]), "train_seconds": round(seconds, 1),
                        "val_weighted_mse": round(min(history["val_loss"]), 6),
                        "val_correlation": round(float(np.corrcoef(val_output, data["y_val"])[0, 1]), 5),
                        "val_tail_correlation": round(tail_correlation(val_output, data["y_val"], args.tail_quantile), 5),
                        **{f"tpr_{signal}_pct": value for signal, value in central_tpr(model, evaluation).items()}}
            print(seed_row, flush=True)
            seed_rows.append(seed_row)
            if best is None or seed_row["val_tail_correlation"] > best[0]["val_tail_correlation"]:
                best = (seed_row, model, history)
        seed_row, model, history = best
        (results_dir / f"history_{name}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        model.save(Path(args.models_dir) / f"student_{name}.h5")
        record = {"student": name, "architecture": describe(hidden, weight_bits, activation_bits),
                  "hidden": "-".join(str(units) for units in hidden), "input_bits": STUDENT_INPUT_TYPE[0],
                  "weight_bits": weight_bits, "activation_bits": activation_bits, "parameters": model.count_params(),
                  "multiplications": int(sum(np.prod(layer.kernel.shape) for layer in model.layers if hasattr(layer, "kernel"))),
                  "n_train": len(data["x_train"]), **{key: seed_row[key] for key in SEED_KEYS}}
        scores = {sample: student_score(student_forward(model, x)) for sample, x in evaluation.items()}
        student_rows = tail_rows(name, scores.pop("test"), scores, args.n_resamples)
        for row in student_rows:
            record[f"tpr_{row['signal']}_pct"] = row["tpr_pct"]
        record["mean_ratio_to_teacher"] = round(float(np.mean([row["tpr_pct"] / reference[row["signal"]] for row in student_rows])), 4)
        print(record, flush=True)
        rows += student_rows
        records.append(record)
        write_rows(results_dir / "students.csv", records)
        write_rows(results_dir / "seeds.csv", seed_rows)
        write_rows(results_dir / "tail_uncertainty.csv", rows)


if __name__ == "__main__":
    main()
