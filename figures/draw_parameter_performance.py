"""Draw Figure 6 from the ablation results reported in Table 4."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EXPERIMENTS = np.array(["Exp1", "Exp2", "Exp3", "Exp4", "Exp5", "Exp6", "Exp7"])
PARAMETERS_M = np.array([0.89, 0.89, 0.89, 2.58, 2.66, 3.22, 4.29])
ACCURACY = np.array([56.94, 49.31, 61.11, 58.33, 65.97, 64.58, 73.61])
MACRO_F1 = np.array([57.70, 49.80, 62.02, 58.94, 66.63, 64.56, 74.18])


def draw(output: Path) -> None:
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.35), dpi=300, constrained_layout=True)
    colors = ["#5B7FA3"] * 6 + ["#C65D17"]
    offsets = [(5, -12), (5, 6), (5, -12), (5, 6), (5, -12), (5, 6), (5, 6)]

    panels = (
        (axes[0], ACCURACY, "(a) Parameter count vs ACC", "ACC (%)"),
        (axes[1], MACRO_F1, "(b) Parameter count vs Macro-F1", "Macro-F1 (%)"),
    )
    for axis, values, title, ylabel in panels:
        axis.scatter(PARAMETERS_M, values, c=colors, s=46, edgecolor="white", linewidth=0.7, zorder=3)
        for x, y, label, offset in zip(PARAMETERS_M, values, EXPERIMENTS, offsets):
            axis.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=8)
        axis.set(title=title, xlabel="Parameters (M)", ylabel=ylabel, xlim=(0.6, 4.65), ylim=(45, 76))
        axis.set_xticks([1, 2, 3, 4])
        axis.set_yticks([45, 50, 55, 60, 65, 70, 75])
        axis.grid(color="#D9D9D9", linewidth=0.55, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).with_name("figure6_parameter_performance.png"))
