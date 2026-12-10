"""Generate the paper's monochrome, single-column pipeline figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(0, 3.5), ylim=(0, 2.65))
    ax.axis("off")

    def box(x, y, w, h, label):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                               edgecolor="black", linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", zorder=3)

    def line(points):
        ax.plot(*zip(*points), color="black", linewidth=0.8, zorder=1)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                     mutation_scale=8, color="black", linewidth=0.8,
                     shrinkA=0, shrinkB=0, zorder=1))

    box(0.08, 2.14, 1.12, 0.38, "Noisy waveform")
    box(1.57, 2.14, 1.83, 0.38, "Normalized log-Mel")
    arrow((1.20, 2.33), (1.57, 2.33))

    # Alternative denoisers, not a sequential PF-to-FlowSE cascade.
    line([(2.485, 2.14), (2.485, 1.88), (0.34, 1.88)])
    line([(1.20, 1.88), (1.20, 1.70)])
    arrow((1.20, 1.70), (1.20, 1.51))
    arrow((2.485, 1.88), (2.485, 1.51))
    box(0.66, 1.10, 1.08, 0.41, "Three-stage PF")
    box(1.99, 1.10, 0.99, 0.41, "FlowSE")
    ax.text(1.86, 1.305, "or", ha="center", va="center", fontsize=7)

    # A separate direct noisy-input comparison enters the same classifier.
    line([(0.34, 1.88), (0.34, 0.59), (0.93, 0.59)])
    arrow((0.93, 0.59), (1.13, 0.59))
    ax.text(0.39, 1.21, "Direct noisy\ncomparison", ha="left", va="center",
            rotation=90, fontsize=7, linespacing=1.1)

    line([(1.20, 1.10), (1.20, 0.89), (2.485, 0.89), (2.485, 1.10)])
    arrow((1.86, 0.89), (1.86, 0.79))
    box(1.13, 0.39, 1.46, 0.40, "CNN–TCN classifier")
    arrow((1.86, 0.39), (1.86, 0.20))
    ax.text(1.86, 0.09, "Good / Broken / Heavy load", ha="center", va="center")

    out = Path(__file__).resolve().parent
    for extension in ("pdf", "png", "svg"):
        path = out / f"denoising_classification_pipeline.{extension}"
        fig.savefig(path, dpi=400, facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
