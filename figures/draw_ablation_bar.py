"""Draw Figure 6: seven-group ablation comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


NAMES = ["Exp1", "Exp2", "Exp3", "Exp4", "Exp5", "Exp6", "Exp7"]
ACC = np.array([56.94, 49.31, 61.11, 58.33, 65.97, 64.58, 73.61])
MACRO_F1 = np.array([57.70, 49.80, 62.02, 58.94, 66.63, 64.56, 74.18])


def draw(output: Path) -> None:
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    fig, ax = plt.subplots(figsize=(8.0, 3.35), dpi=300)
    x = np.arange(len(NAMES))
    width = 0.34
    bars_acc = ax.bar(x - width / 2, ACC, width, label="ACC", color="#4C78A8")
    bars_f1 = ax.bar(x + width / 2, MACRO_F1, width, label="Macro-F1", color="#F28E2B")
    for bars in (bars_acc, bars_f1):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("Ablation study comparison")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).with_name("figure6_ablation.png"))
