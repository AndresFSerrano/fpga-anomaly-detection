"""Board figure: time per event against batch size for both circuits and the ARM, end to end and inside the fabric."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ad.plots import SERIES_COLORS, TEXT, TEXT_SECONDARY, styled_axes

DESIGNS = [("VAE encoder", "results/stage4/board/timing.csv", 0), ("Student", "results/stage5/board/timing.csv", 1)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/stage5/board_timing.png")
    parser.add_argument("--bram-timing", default="results/stage6/board/timing.csv")
    parser.add_argument("--bram-out", default="results/stage6/bram_feed.png")
    return parser.parse_args()


def read_rows(path, name):
    """Rows of one path ('pl_c' or 'arm') from a board timing.csv, sorted by batch size."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["path"] == name]
    return sorted(rows, key=batch_size)


def batch_size(row):
    """Batch size of a timing row."""
    return int(row["n_events"])


def duration(us):
    """Microseconds as a short readable time."""
    if us >= 1000:
        return f"{us / 1000:.1f} ms"
    return f"{us:.0f} µs" if us >= 100 else f"{us:.3g} µs"


def label_point(ax, x, y, text, offset):
    """Direct label next to a point."""
    ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", va="center", fontsize=8, color=TEXT)


def draw_line(ax, x, y, color_index, dashed, text, first_value=False):
    """One series with its name and last value at the end, and optionally its first value."""
    ax.plot(x, y, color=SERIES_COLORS[color_index], linewidth=2, linestyle="--" if dashed else "-",
            marker="o", markersize=5, label=text)
    label_point(ax, x[-1], y[-1], f"{text}, {duration(y[-1])}", (6, 0))
    if first_value:
        label_point(ax, x[0], y[0], duration(y[0]), (6, 8))


def plot_bram_feed(path, out):
    """Time per event of the on-chip fed student against batch size, from the probe's last-input to first-output gap."""
    rows = read_rows(path, "pl_c")
    sizes = [batch_size(row) for row in rows]
    per_event_ns = [float(row["fabric_gap_cycles"]) * 10.0 / batch_size(row) for row in rows]
    figure, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(sizes, per_event_ns, color=SERIES_COLORS[1], linewidth=2, marker="o", markersize=5)
    ax.axhline(25.0, color=TEXT_SECONDARY, linewidth=1.2, linestyle="--")
    ax.annotate("LHC: one collision every 25 ns", (40, 25.0), xytext=(0, 6), textcoords="offset points",
                fontsize=8, color=TEXT_SECONDARY)
    label_point(ax, sizes[0], per_event_ns[0], f"one event, {per_event_ns[0]:.0f} ns", (8, 0))
    label_point(ax, sizes[-1], per_event_ns[-1], f"{per_event_ns[-1]:.1f} ns", (6, 8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.6, sizes[-1] * 6)
    ax.set_xlabel("Events per batch, held in on-chip memory")
    ax.set_ylabel("Time per event inside the fabric [ns]")
    ax.set_title("Student fed one whole event per clock")
    styled_axes(ax)
    figure.text(0.5, 0.005, "PYNQ-Z1 at 100 MHz, probe cycles from the last input word to the first result",
                ha="center", fontsize=8, color=TEXT_SECONDARY)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(out, dpi=150, facecolor="white")
    plt.close(figure)
    print(f"wrote {Path(out)}")


def main():
    args = parse_args()
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for name, path, color_index in DESIGNS:
        pl = read_rows(path, "pl_c")
        arm = read_rows(path, "arm")
        sizes = [batch_size(row) for row in pl]
        draw_line(left, sizes, [float(row["us_per_event"]) for row in pl], color_index, False, f"{name}, FPGA")
        draw_line(left, [batch_size(row) for row in arm], [float(row["us_per_event"]) for row in arm], color_index,
                  True, f"{name}, ARM")
        fabric = [float(row["fabric_batch_us"]) / batch_size(row) for row in pl]
        draw_line(right, sizes, fabric, color_index, False, name, first_value=True)
    left.set_title("End to end, driven from C on the ARM")
    right.set_title("Inside the fabric, counted by the probe")
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Events per batch")
        ax.set_ylabel("Time per event [µs]")
        ax.set_xlim(0.6, 65536 * 40)
        styled_axes(ax)
    left.legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.72))
    right.legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="center right")
    right.set_ylim(0.1, 3)
    figure.text(0.5, 0.005, "PYNQ-Z1 at 100 MHz, median of repeated batches", ha="center", fontsize=8,
                color=TEXT_SECONDARY)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(args.out, dpi=150, facecolor="white")
    plt.close(figure)
    print(f"wrote {Path(args.out)}")
    plot_bram_feed(args.bram_timing, args.bram_out)


if __name__ == "__main__":
    main()
