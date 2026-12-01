"""Generate manuscript Figures 7 and 8 from saved binary predictions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


TASKS = (("CN_AD", "CN vs AD", "#2878B5"),
         ("CN_MCI", "CN vs MCI", "#F28E2B"),
         ("AD_MCI", "AD vs MCI", "#59A14F"))


def auc_ci(y, score, rng, replicates):
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    values = []
    for _ in range(replicates):
        idx = np.r_[rng.choice(neg, len(neg), replace=True),
                    rng.choice(pos, len(pos), replace=True)]
        values.append(roc_auc_score(y[idx], score[idx]))
    return np.percentile(values, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path,
                        help="JSON with CN_AD, CN_MCI and AD_MCI prediction records")
    parser.add_argument("--outdir", type=Path, default=Path("figures_output"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    fig, ax = plt.subplots(figsize=(5.7, 5.2), dpi=300)
    matrices = []
    for key, label, color in TASKS:
        item = payload[key]
        y = np.asarray(item["y_true"], dtype=int)
        score = np.asarray(item["y_score"], dtype=float)
        threshold = float(item["threshold"])
        pred = (score >= threshold).astype(int)
        fpr, tpr, _ = roc_curve(y, score)
        auc = roc_auc_score(y, score)
        lo, hi = auc_ci(y, score, rng, args.bootstrap)
        ax.step(fpr, tpr, where="post", color=color, lw=2,
                label=f"{label}: {auc:.3f} ({lo:.3f}–{hi:.3f})")
        matrices.append((label, item.get("names", label.split(" vs ")),
                         confusion_matrix(y, pred, labels=[0, 1])))
    ax.plot([0, 1], [0, 1], "--", color="#777777", lw=1, label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           xlim=(0, 1), ylim=(0, 1.01), title="Binary-task ROC curves")
    ax.set_aspect("equal"); ax.grid(alpha=0.2); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(args.outdir / "Fig7_binary_roc.png", dpi=600); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8), dpi=300, constrained_layout=True)
    for ax, (label, names, cm) in zip(axes, matrices):
        image = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
        ax.set(xlabel="Predicted", ylabel="True", title=label)
    fig.colorbar(image, ax=axes, shrink=0.78, label="Subjects")
    fig.savefig(args.outdir / "Fig8_binary_confusion.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
