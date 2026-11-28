"""Matplotlib figures for training curves and ROC curves."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def styled_axes(ax):
    """Recessive grid and axes with dark text."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TEXT_SECONDARY)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def plot_losses(history, path, title):
    """Training and validation loss per epoch, plus the KL term when present."""
    panels = [("loss", "Total loss")] + ([("kl", "KL term")] if "kl" in history else [])
    figure, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.0), squeeze=False)
    for ax, (key, label) in zip(axes[0], panels):
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], color=SERIES_COLORS[0], linewidth=2, label="train")
        ax.plot(epochs, history[f"val_{key}"], color=SERIES_COLORS[1], linewidth=2, label="validation")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        styled_axes(ax)
        ax.legend(frameon=False, labelcolor=TEXT)
    figure.suptitle(title, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_roc_panels(panels, path, title, reference_fpr=1e-5):
    """ROC curves on log-log axes; panels is a list of (panel title, [(label, fpr, tpr)])."""
    n_cols = min(len(panels), 2)
    n_rows = (len(panels) + n_cols - 1) // n_cols
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4.6 * n_rows), squeeze=False)
    for ax, (panel_title, curves) in zip(axes.flat, panels):
        for color, (label, fpr, tpr) in zip(SERIES_COLORS, curves):
            ax.plot(fpr, tpr, color=color, linewidth=2, label=label)
        ax.axvline(reference_fpr, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-6, 1.0)
        ax.set_ylim(1e-5, 1.05)
        ax.set_xlabel("Background efficiency (FPR)")
        ax.set_ylabel("Signal efficiency (TPR)")
        ax.set_title(panel_title)
        styled_axes(ax)
        ax.legend(frameon=False, loc="lower right", labelcolor=TEXT, fontsize=9)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    figure.suptitle(title, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
