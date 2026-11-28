"""Convert the PTQ encoder with hls4ml (Vitis backend), check it against QKeras and compare the trigger tail."""
import argparse
import csv
import json
import os
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hls4ml
import numpy as np
from tensorflow import keras

from ad.data import BACKGROUND_FILE, SIGNALS, flat_inputs, hardware_inputs, load_features, load_scaler, split_indices
from ad.hls import (INPUT_TYPE, apply_precisions, compile_emulation, layer_precisions, poly_score, quantize_fixed,
                    reference_forward, sequential_top, write_vectors)
from ad.metrics import auc, tpr_at_fpr
from ad.models import configure_tensorflow
from ad.quantized import quantized_custom_objects

FPRS = {"1e-5": 1e-5, "1e-4": 1e-4}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/vae_encoder_ptq12.h5")
    parser.add_argument("--float-encoder", default="models/vae_stage2_encoder.keras")
    parser.add_argument("--output-dir", default="build/hls4ml_encoder")
    parser.add_argument("--project", default="anomaly_encoder")
    parser.add_argument("--strategy", default="Resource")
    parser.add_argument("--reuse", type=int, default=19)
    parser.add_argument("--n-compare", type=int, default=300000)
    parser.add_argument("--skip-tail", action="store_true")
    parser.add_argument("--dataflow", action="store_true")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--ranges", default="results/stage2/ranges.json")
    parser.add_argument("--vectors", default="build/hls/vectors.txt")
    parser.add_argument("--vector-group", type=int, default=32)
    parser.add_argument("--results-dir", default="results/stage3")
    return parser.parse_args()


def load_encoder(path):
    """Load the QKeras encoder with the current Keras float type."""
    return keras.models.load_model(path, custom_objects=quantized_custom_objects(), compile=False)


def keras_outputs(model, x):
    """(mu, log_var) of a Keras model as float64 arrays."""
    return [array.astype(np.float64) for array in model.predict(x, batch_size=8192, verbose=0)]


def hls_outputs(hls_model, x, chunk=100000):
    """(mu, log_var) from the hls4ml C++ emulation, in chunks."""
    parts = [hls_model.predict(np.ascontiguousarray(x[start:start + chunk])) for start in range(0, len(x), chunk)]
    return [np.concatenate([part[index] for part in parts]).astype(np.float64) for index in range(2)]


def agreement(reference, candidate):
    """Max absolute difference and fraction of events whose six outputs are identical."""
    diff = np.concatenate([np.abs(reference[0] - candidate[0]), np.abs(reference[1] - candidate[1])], axis=1)
    return {"max_abs_diff": float(diff.max()), "fraction_bit_exact": float(np.mean(np.all(diff == 0, axis=1))),
            "fraction_values_exact": float(np.mean(diff == 0)), "lsb": 2.0 ** -15}


def tail_rows(label, background, signals):
    """AUC and TPR of the polynomial score at the test-background thresholds."""
    rows = []
    for name, signal in signals.items():
        row = {"model": label, "signal": name, "auc_pct": round(100 * auc(background, signal), 2)}
        for key, fpr in FPRS.items():
            row[f"tpr_at_fpr_{key}_pct"] = round(100 * tpr_at_fpr(background, signal, fpr)[0], 4)
        rows.append(row)
    return rows


def convert(model, ranges, args):
    """Build the hls4ml model with explicit precisions and compile its emulation library."""
    config = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="Vitis")
    config["Model"]["Strategy"] = args.strategy
    config["Model"]["ReuseFactor"] = args.reuse
    for layer in config["LayerName"].values():
        layer["ReuseFactor"] = args.reuse
        layer["Trace"] = getattr(args, "trace", False)
    apply_precisions(config, layer_precisions(model, ranges))
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=args.output_dir, project_name=args.project, backend="Vitis",
        part="xc7z020clg400-1", clock_period=10, io_type="io_parallel")
    hls_model.compile = partial(compile_emulation, hls_model)
    hls_model.compile()
    if not getattr(args, "dataflow", False):
        sequential_top(args.output_dir, args.project)
    return hls_model, config


def main():
    args = parse_args()
    configure_tensorflow(42)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(args.ranges, encoding="utf-8") as handle:
        ranges = json.load(handle)
    model = load_encoder(args.model)
    start = time.time()
    hls_model, config = convert(model, ranges, args)
    print(f"converted and compiled in {time.time() - start:.1f} s", flush=True)

    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    _, _, test_idx = split_indices(len(features), info["seed"])
    test = features[test_idx]
    del features
    signal_features = {name: load_features(data_dir / filename) for name, (filename, _) in SIGNALS.items()}
    x_test = quantize_fixed(hardware_inputs(test), *INPUT_TYPE).astype(np.float32)

    compare = x_test[:args.n_compare]
    start = time.time()
    hls_compare = hls_outputs(hls_model, compare)
    seconds = time.time() - start
    qkeras_compare = keras_outputs(model, compare)
    double_compare = reference_forward(model, compare)
    summary = {"n_events": len(compare), "emulation_seconds": round(seconds, 1),
               "hls_vs_qkeras_float32": agreement(qkeras_compare, hls_compare),
               "hls_vs_qkeras_float64": agreement(double_compare, hls_compare),
               "qkeras_float32_vs_float64": agreement(double_compare, qkeras_compare),
               "strategy": args.strategy, "reuse": args.reuse, "precisions": config["LayerName"]}
    print({key: value for key, value in summary.items() if key != "precisions"}, flush=True)
    with open(results_dir / "bitexact.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    threshold_code = int(np.floor(tpr_at_fpr(poly_score(*hls_compare), np.zeros(1), 1e-4)[1] * 2.0 ** 30))
    signal_x = quantize_fixed(hardware_inputs(signal_features["Ato4l"][:20000]), *INPUT_TYPE).astype(np.float32)
    signal_scores = poly_score(*hls_outputs(hls_model, signal_x))
    chosen = np.concatenate([np.argsort(signal_scores)[::-1][:args.vector_group], np.arange(args.vector_group)])
    vector_x = np.concatenate([compare[:2 * args.vector_group], signal_x[chosen]])
    fired = write_vectors(args.vectors, vector_x, *hls_outputs(hls_model, vector_x), threshold_code)
    print(f"vectors: {len(vector_x)} events, threshold code {threshold_code}, expected triggers {fired}", flush=True)

    if not args.skip_tail:
        float_encoder = keras.models.load_model(args.float_encoder, compile=False)
        signal_inputs = {name: quantize_fixed(hardware_inputs(values), *INPUT_TYPE).astype(np.float32)
                         for name, values in signal_features.items()}
        sources = {"float": (float_encoder, flat_inputs(test), {name: flat_inputs(values) for name, values in signal_features.items()}),
                   "qkeras_ptq12": (model, x_test, signal_inputs)}
        rows = []
        for label, (encoder, background_x, signal_x) in sources.items():
            background = poly_score(*keras_outputs(encoder, background_x))
            rows += tail_rows(label, background, {name: poly_score(*keras_outputs(encoder, x)) for name, x in signal_x.items()})
        start = time.time()
        background = poly_score(*hls_outputs(hls_model, x_test))
        signal_scores = {name: poly_score(*hls_outputs(hls_model, x)) for name, x in signal_inputs.items()}
        rows += tail_rows("hls4ml", background, signal_scores)
        print(f"hls4ml tail emulation {time.time() - start:.1f} s", flush=True)
        thresholds = {key: {"score": tpr_at_fpr(background, background, fpr)[1],
                            "register_code": int(np.floor(tpr_at_fpr(background, background, fpr)[1] * 2.0 ** 30))}
                      for key, fpr in FPRS.items()}
        with open(results_dir / "thresholds.json", "w", encoding="utf-8") as handle:
            json.dump(thresholds, handle, indent=2)
        with open(results_dir / "tail.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(row, flush=True)


if __name__ == "__main__":
    main()
