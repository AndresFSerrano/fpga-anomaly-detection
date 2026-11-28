"""Stage 3 summary: collect the Vitis HLS reports, then plot the design points and the circuit agreement."""
import argparse
import csv
import json
import os
import shutil
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ad.data import BACKGROUND_FILE, SIGNALS, hardware_inputs, load_features, load_scaler, split_indices
from ad.hls import INPUT_TYPE, OUTPUT_TYPE, csynth_summary, loop_iteration_latency, poly_score, quantize_fixed, reference_forward
from ad.metrics import lsb_histogram
from ad.models import configure_tensorflow
from ad.plots import GRID, SERIES_COLORS, TEXT, TEXT_SECONDARY, styled_axes
from convert_hls import convert, hls_outputs, keras_outputs, load_encoder

DESIGN_LABELS = {
    "trigger_rf16": "RF 19\ndataflow\nwide types",
    "trigger_v2": "RF 19\ndataflow\ntuned types",
    "trigger_rf57": "RF 57\ndataflow",
    "trigger_rf57_seq": "RF 57\nsequential",
    "trigger_final": "RF 19\nsequential\n(exported)",
}
RESOURCES = [("LUT_pct", "LUT"), ("FF_pct", "FF"), ("DSP_pct", "DSP"), ("BRAM_18K_pct", "BRAM")]
LSB_BINS = ["0 (exact)", "1", "2-4", "5-16", "17+"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model", default="models/vae_encoder_ptq12.h5")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--ranges", default="results/stage2/ranges.json")
    parser.add_argument("--results-dir", default="results/stage3")
    parser.add_argument("--output-dir", default="build/hls4ml_figures")
    parser.add_argument("--build-dir", default="build/hls")
    parser.add_argument("--top", default="anomaly_trigger")
    parser.add_argument("--n-compare", type=int, default=300000)
    parser.add_argument("--n-scatter", type=int, default=30000)
    return parser.parse_args()


def report_row(report_dir, point, description, top):
    """Latency, interval and resources of one synthesized design point."""
    if (report_dir / "anomaly_encoder_csynth.xml").exists():
        encoder = csynth_summary(report_dir / "anomaly_encoder_csynth.xml")
        latency, interval = encoder["latency_cycles"], encoder["interval_cycles"]
    else:
        latency = loop_iteration_latency(report_dir / "encode_events_csynth.xml")
        interval = latency
    row = {"point": point, "description": description, "encoder_latency_cycles": latency,
           "encoder_latency_ns": 10.0 * latency, "encoder_interval_cycles": interval}
    row.update(csynth_summary(report_dir / f"{top}_csynth.xml"))
    return row


def update_synthesis_table(build_dir, results_dir, top):
    """Refresh synthesis.csv and the copied reports with every design point found under build_dir."""
    table = results_dir / "synthesis.csv"
    rows = {}
    if table.exists():
        with open(table, encoding="utf-8") as handle:
            rows = {row["point"]: row for row in csv.DictReader(handle)}
    (results_dir / "reports").mkdir(parents=True, exist_ok=True)
    for point_dir in sorted(Path(build_dir).glob("*")):
        report_dir = point_dir / f"{top}_prj" / "solution1" / "syn" / "report"
        if not (report_dir / f"{top}_csynth.xml").exists():
            continue
        description = rows.get(point_dir.name, {}).get("description", point_dir.name)
        rows[point_dir.name] = {**rows.get(point_dir.name, {}), **report_row(report_dir, point_dir.name, description, top)}
        shutil.copy(report_dir / f"{top}_csynth.rpt", results_dir / "reports" / f"{point_dir.name}_csynth.rpt")
    fields = list(next(iter(rows.values())).keys())
    with open(table, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    return list(rows.values())


def design_points(rows):
    """Rows for the labelled design points, in table order."""
    return [row for row in rows if row["point"] in DESIGN_LABELS]


def plot_design_points(rows, path):
    """Resource use per design point against the xc7z020 capacity, and encoder latency."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9.0, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    positions = np.arange(len(rows))
    width = 0.2
    for index, (column, label) in enumerate(RESOURCES):
        values = [float(row[column]) for row in rows]
        top.bar(positions + (index - 1.5) * width, values, width, color=SERIES_COLORS[index], label=label)
    top.axhline(100, color=TEXT, linewidth=1.2, linestyle="--")
    top.text(len(rows) - 0.5, 104, "xc7z020 capacity", color=TEXT, ha="right", va="bottom", fontsize=9)
    top.set_ylabel("Device utilisation [%]")
    top.legend(frameon=False, labelcolor=TEXT, ncol=4, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    styled_axes(top)
    latency = [float(row["encoder_latency_ns"]) / 1000.0 for row in rows]
    bars = bottom.bar(positions, latency, 0.5, color=[SERIES_COLORS[0] if row["point"] == "trigger_final" else GRID for row in rows])
    for bar, value in zip(bars, latency):
        bottom.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}", ha="center", va="bottom", color=TEXT, fontsize=9)
    bottom.set_ylabel("Encoder latency [µs]")
    bottom.set_ylim(0, max(latency) * 1.3)
    bottom.set_xticks(positions)
    bottom.set_xticklabels([DESIGN_LABELS[row["point"]] for row in rows], fontsize=9)
    styled_axes(bottom)
    figure.suptitle("Vitis HLS 2022.2 estimates, xc7z020 at 100 MHz", color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_agreement(counts, background, signal, threshold, path):
    """Per-event output differences in LSB, and the trigger score of the circuit against QKeras."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    total = int(sum(counts))
    bars = left.bar(LSB_BINS, counts, color=SERIES_COLORS[0])
    for bar, count in zip(bars, counts):
        left.text(bar.get_x() + bar.get_width() / 2, max(count, 1) * 1.3, f"{int(count)}", ha="center", va="bottom", color=TEXT, fontsize=9)
    left.set_yscale("log")
    left.set_ylim(0.5, total * 10)
    left.set_xlabel("Worst output difference per event [LSB = 2$^{-15}$]")
    left.set_ylabel("Events")
    left.set_title(f"hls4ml C++ vs exact fixed-point reference ({total:,} events)")
    styled_axes(left)
    for scores, label, color in ((signal, r"$A \to 4\ell$", SERIES_COLORS[1]), (background, "Background (test)", SERIES_COLORS[0])):
        right.scatter(scores[:, 0], scores[:, 1], s=4, alpha=0.4, color=color, label=label, rasterized=True)
    limits = [min(background.min(), signal.min()) * 0.8, max(background.max(), signal.max()) * 1.2]
    right.plot(limits, limits, color=TEXT_SECONDARY, linewidth=1)
    right.axvline(threshold, color=TEXT, linewidth=1, linestyle="--")
    right.axhline(threshold, color=TEXT, linewidth=1, linestyle="--")
    right.text(threshold * 1.15, limits[0] * 1.5, "threshold\nFPR 10$^{-5}$", color=TEXT, fontsize=8)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlim(limits)
    right.set_ylim(limits)
    right.set_xlabel("QKeras score")
    right.set_ylabel("hls4ml circuit score")
    right.set_title("Trigger score, circuit vs QKeras")
    styled_axes(right)
    right.legend(frameon=False, labelcolor=TEXT, loc="upper left", markerscale=3)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def positive(scores):
    """Rows whose QKeras and circuit scores are both above zero, so they fit on log axes."""
    return scores[np.all(scores > 0, axis=1)]


def main():
    args = parse_args()
    configure_tensorflow(42)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    rows = update_synthesis_table(args.build_dir, results_dir, args.top)
    plot_design_points(design_points(rows), results_dir / "design_points.png")

    with open(args.ranges, encoding="utf-8") as handle:
        ranges = json.load(handle)
    with open(results_dir / "thresholds.json", encoding="utf-8") as handle:
        threshold = json.load(handle)["1e-5"]["score"]
    model = load_encoder(args.model)
    hls_model, _ = convert(model, ranges, Namespace(strategy="Resource", reuse=19, output_dir=args.output_dir,
                                                    project="anomaly_encoder", dataflow=False))
    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    _, _, test_idx = split_indices(len(features), info["seed"])
    compare = quantize_fixed(hardware_inputs(features[test_idx[:args.n_compare]]), *INPUT_TYPE).astype(np.float32)
    del features
    signal_x = quantize_fixed(hardware_inputs(load_features(data_dir / SIGNALS["Ato4l"][0])), *INPUT_TYPE).astype(np.float32)

    lsb = 2.0 ** -(OUTPUT_TYPE[0] - OUTPUT_TYPE[1])
    hls_background = hls_outputs(hls_model, compare)
    exact = reference_forward(model, compare)
    counts = lsb_histogram(np.concatenate(exact, axis=1), np.concatenate(hls_background, axis=1), lsb)
    rng = np.random.default_rng(42)
    pick = rng.choice(len(compare), size=min(args.n_scatter, len(compare)), replace=False)
    background = np.column_stack([poly_score(*keras_outputs(model, compare[pick])), poly_score(*[part[pick] for part in hls_background])])
    signal = np.column_stack([poly_score(*keras_outputs(model, signal_x)), poly_score(*hls_outputs(hls_model, signal_x))])
    plot_agreement(counts, positive(background), positive(signal), threshold, results_dir / "circuit_agreement.png")
    print({"lsb_bins": dict(zip(LSB_BINS, counts.tolist())),
           "signal_score_identical": float(np.mean(signal[:, 0] == signal[:, 1]))}, flush=True)


if __name__ == "__main__":
    main()
