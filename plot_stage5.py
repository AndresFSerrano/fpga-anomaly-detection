"""Stage 5 summary: implementation table of the student overlay, tail efficiency against latency, student against teacher."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ad.data import BACKGROUND_FILE, SIGNALS, load_features, load_scaler, split_indices
from ad.models import configure_tensorflow
from ad.plots import SERIES_COLORS, TEXT, TEXT_SECONDARY, styled_axes
from ad.student import student_forward, student_inputs, student_score, teacher_equivalent
from convert_hls import load_encoder
from distill import board_inputs

CLOCK_NS = 10.0
BUNCH_SPACING_NS = 25.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/stage5")
    parser.add_argument("--teacher-synthesis", default="results/stage3/synthesis.csv")
    parser.add_argument("--teacher-point", default="trigger_final")
    parser.add_argument("--teacher-thresholds", default="results/stage3/thresholds.json")
    parser.add_argument("--vivado-tag", default="student_100_probe")
    parser.add_argument("--cache", default="build/stage5/teacher_scores.npz")
    parser.add_argument("--n-scatter", type=int, default=30000)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    return parser.parse_args()


def read_rows(path):
    """Rows of a CSV file as dictionaries."""
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def hierarchy_cells(path, instance):
    """Total LUTs and FFs of one instance in a hierarchical utilization report."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == instance:
            return {"ip_lut": int(cells[2]), "ip_ff": int(cells[6])}
    raise KeyError(instance)


def implementation_row(results_dir, tag, choice, synthesis):
    """Place-and-route row of the student overlay in the stage-4 columns, plus the student and its HLS latencies."""
    reports = results_dir / "reports"
    vivado = read_rows(reports / f"{tag}_summary.csv")[0]
    network = next(row for row in synthesis if row["student"] == choice["chosen"])
    trigger = choice["trigger_ip"]
    interval = int(trigger["event_interval_cycles"])
    return {"point": vivado["point"], "reuse": "1", "multiplier_latency": "hls default", "fclk0_mhz": 100.0,
            "strategy": "default", "wns_ns": vivado["wns_ns"], "tns_ns": vivado["tns_ns"], "whs_ns": vivado["whs_ns"],
            "timing_met": float(vivado["wns_ns"]) >= 0,
            **{key: vivado[key] for key in ("lut", "lut_pct", "ff", "ff_pct", "dsp", "dsp_pct", "bram_tiles", "bram_pct")},
            **hierarchy_cells(reports / f"{tag}_utilization_hier.rpt", "trigger"),
            "encoder_interval_cycles": interval, "us_per_event": f"{interval / 100.0:.2f}",
            "hls_ip_lut": trigger["LUT"], "hls_ip_ff": trigger["FF"], "hls_ip_dsp": trigger["DSP"],
            "hls_ip_bram18k": trigger["BRAM_18K"], "hls_clock_ns": trigger["estimated_clock_ns"],
            "student": choice["chosen"], "architecture": network["architecture"],
            "network_latency_cycles": network["latency_cycles"], "network_interval_cycles": network["interval_cycles"],
            "ip_event_latency_cycles": trigger["event_iteration_latency_cycles"],
            "ip_first_event_cycles": trigger["first_event_cycles"]}


def plot_tail_latency(tails, synthesis, teacher_cycles, chosen, path):
    """TPR at FPR 1e-5 with 68 % bootstrap intervals against the HLS compute latency, one panel per signal."""
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), squeeze=False)
    latency = {row["student"]: float(row["latency_cycles"]) * CLOCK_NS for row in synthesis}
    latency["teacher"] = teacher_cycles * CLOCK_NS
    labels = {row["student"]: row["architecture"] for row in synthesis}
    labels["teacher"] = "Teacher, 12-bit VAE encoder"
    models = ["teacher"] + [row["student"] for row in synthesis]
    for ax, signal in zip(axes.flat, SIGNALS):
        for index, model in enumerate(models):
            row = next(item for item in tails if item["model"] == model and item["signal"] == signal)
            centre, low, high = float(row["tpr_pct"]), float(row["low_pct"]), float(row["high_pct"])
            color = TEXT if model == "teacher" else SERIES_COLORS[(index - 1) % len(SERIES_COLORS)]
            marker = "s" if model == "teacher" else ("D" if model == chosen else "o")
            label = labels[model] + (" (chosen)" if model == chosen else "")
            ax.errorbar([latency[model]], [centre], yerr=[[centre - low], [high - centre]], fmt=marker, color=color,
                        capsize=4, markersize=7, label=label, zorder=3)
        ax.axvline(BUNCH_SPACING_NS, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.text(BUNCH_SPACING_NS * 1.08, 0.04, "25 ns", transform=ax.get_xaxis_transform(), color=TEXT_SECONDARY, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(10, 5000)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("HLS compute latency at 100 MHz [ns]")
        ax.set_ylabel("Signal efficiency at FPR 10$^{-5}$ [%]")
        ax.set_title(SIGNALS[signal][1])
        styled_axes(ax)
    axes[0, 0].legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="lower right")
    figure.suptitle("Distilled students against the teacher (test background, 68 % bootstrap intervals)", color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_agreement(background, signal, threshold, path):
    """Student score, mapped back to teacher units, against the teacher score for A -> 4l and test background."""
    figure, ax = plt.subplots(figsize=(6.4, 5.6))
    for scores, label, color in ((signal, r"$A \to 4\ell$", SERIES_COLORS[1]),
                                 (background, "Background (test, random and top 0.1 %)", SERIES_COLORS[0])):
        ax.scatter(scores[:, 0], scores[:, 1], s=4, alpha=0.4, color=color, label=label, rasterized=True)
    limits = [2.0 ** -27, 2.0 ** -2]
    ax.plot(limits, limits, color=TEXT_SECONDARY, linewidth=1)
    ax.axvline(threshold["teacher"], color=TEXT, linewidth=1, linestyle="--")
    ax.axhline(threshold["student"], color=TEXT, linewidth=1, linestyle=":")
    ax.text(threshold["teacher"] * 1.3, limits[0] * 4, "teacher threshold\nFPR 10$^{-5}$", color=TEXT, fontsize=8)
    ax.text(limits[0] * 2, threshold["student"] * 1.4, "student threshold", color=TEXT, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel("Teacher score (12-bit circuit)")
    ax.set_ylabel(r"Student score as $2^{8y - 26}$")
    ax.set_title("Distilled score against the teacher")
    styled_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower right", markerscale=3)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def main():
    args = parse_args()
    configure_tensorflow(42)
    results_dir = Path(args.results_dir)
    choice = json.loads((results_dir / "choice.json").read_text(encoding="utf-8"))
    synthesis = read_rows(results_dir / "synthesis.csv")
    tails = read_rows(results_dir / "tail_uncertainty.csv")
    teacher_cycles = float(next(row for row in read_rows(args.teacher_synthesis) if row["point"] == args.teacher_point)
                           ["encoder_latency_cycles"])
    plot_tail_latency(tails, synthesis, teacher_cycles, choice["chosen"], results_dir / "tail_vs_latency.png")

    if (results_dir / "reports" / f"{args.vivado_tag}_summary.csv").exists():
        row = implementation_row(results_dir, args.vivado_tag, choice, synthesis)
        with open(results_dir / "implementation.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)

    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    features = load_features(Path(args.data_dir) / BACKGROUND_FILE, info["n_events"])
    _, _, test_idx = split_indices(len(features), info["seed"])
    background_x = board_inputs(features[test_idx])
    del features
    signal_x = board_inputs(load_features(Path(args.data_dir) / SIGNALS["Ato4l"][0]))
    teacher = np.load(args.cache)
    student = load_encoder(Path(args.models_dir) / f"student_{choice['chosen']}.h5")
    rng = np.random.default_rng(42)
    top = np.flatnonzero(teacher["test"] > np.quantile(teacher["test"], 0.999))
    pick = np.union1d(rng.choice(len(background_x), size=args.n_scatter, replace=False), top)
    background = np.column_stack([teacher["test"][pick],
                                  teacher_equivalent(student_score(student_forward(student, student_inputs(background_x[pick]))))])
    pick = rng.choice(len(signal_x), size=min(args.n_scatter, len(signal_x)), replace=False)
    signal = np.column_stack([teacher["Ato4l"][pick],
                              teacher_equivalent(student_score(student_forward(student, student_inputs(signal_x[pick]))))])
    thresholds = json.loads((results_dir / "thresholds.json").read_text(encoding="utf-8"))
    teacher_threshold = json.loads(Path(args.teacher_thresholds).read_text(encoding="utf-8"))["1e-5"]["score"]
    plot_agreement(background, signal, {"teacher": teacher_threshold, "student": float(teacher_equivalent(thresholds["1e-5"]["score"]))},
                   results_dir / "student_agreement.png")


if __name__ == "__main__":
    main()
