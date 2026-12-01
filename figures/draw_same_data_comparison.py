"""Draw the fixed-split comparison used in the manuscript.

DiaMond metrics must come from the local adapted run, never from the value
reported in the original paper.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_results")
    parser.add_argument("deep_results")
    parser.add_argument("--diamond-results")
    parser.add_argument("--output", default="figure9_same_data_comparison.png")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.baseline_results, encoding="utf-8") as f:
        classical = json.load(f)
    with open(args.deep_results, encoding="utf-8") as f:
        deep = json.load(f)

    names = ["PCA + LogReg", "PCA + RBF-SVM", "3D CNN (concat)",
             "3D CNN + single-layer CA", "DiaMond (ViT adaptation)",
             "TriModalHCAFNet"]
    classical_names = ["PCA + multinomial logistic regression", "PCA + RBF-SVM"]
    accuracy = [
        100 * classical["models"][name]["test_metrics"]["accuracy"]
        for name in classical_names
    ]
    macro_f1 = [
        100 * classical["models"][name]["test_metrics"]["macro_f1"]
        for name in classical_names
    ]
    for name in ("Three-modal feature concatenation", "Single-layer cross-attention"):
        accuracy.append(100 * deep["models"][name]["accuracy"])
        macro_f1.append(100 * deep["models"][name]["macro_f1"])
    if not args.diamond_results:
        raise ValueError("--diamond-results is required for the manuscript figure")
    with open(args.diamond_results, encoding="utf-8") as f:
        diamond = json.load(f)
    accuracy.append(100 * diamond["test_acc"])
    macro_f1.append(100 * diamond["test_macro_f1"])
    accuracy.append(100 * deep["models"]["TriModalHCAFNet"]["accuracy"])
    macro_f1.append(100 * deep["models"]["TriModalHCAFNet"]["macro_f1"])

    y = np.arange(len(names))
    height = 0.34
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    bars_acc = ax.barh(y + height / 2, accuracy, height, label="ACC", color="#4C78A8")
    bars_f1 = ax.barh(y - height / 2, macro_f1, height, label="Macro-F1", color="#F28E2B")
    ax.set_yticks(y, labels=names)
    ax.invert_yaxis()
    ax.set_xlabel("Performance (%)")
    ax.set_xlim(50, 78)
    ax.set_title("Fixed-split comparison on the CN/MCI/AD test set (n=144)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper right")
    for bars in (bars_acc, bars_f1):
        for bar in bars:
            ax.text(
                bar.get_width() + 0.25,
                bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f}",
                va="center", fontsize=8.5,
            )
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
