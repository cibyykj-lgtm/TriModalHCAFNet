"""Generate the current manuscript Figures 10 and 11 from saved test predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_predictions(path):
    data = np.load(path, allow_pickle=False)
    required = {"y_true", "y_pred", "y_score"}
    if not required.issubset(data.files):
        raise ValueError(f"NPZ must contain {sorted(required)}")
    y_true = data["y_true"].astype(int)
    y_pred = data["y_pred"].astype(int)
    score = data["y_score"].astype(float)
    if score.shape != (len(y_true), 3) or len(y_pred) != len(y_true):
        raise ValueError("Expected y_true/y_pred length N and y_score shape (N, 3)")
    score = score / score.sum(axis=1, keepdims=True)
    return y_true, y_pred, score


def save(fig, output):
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_simplex(y_true, y_pred, score, output):
    names = np.array(["CN", "MCI", "AD"])
    colors = np.array(["#2E6F9E", "#D99A2B", "#A44444"])
    correct = y_true == y_pred
    vertices = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    xy = score @ vertices

    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    triangle = np.vstack([vertices, vertices[0]])
    ax.plot(triangle[:, 0], triangle[:, 1], color="#30343B", lw=1.2)
    for fraction in (0.25, 0.50, 0.75):
        for vertex, a, b in ((vertices[0], vertices[1], vertices[2]),
                             (vertices[1], vertices[0], vertices[2]),
                             (vertices[2], vertices[0], vertices[1])):
            p1 = fraction * vertex + (1 - fraction) * a
            p2 = fraction * vertex + (1 - fraction) * b
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#D8DCE2", lw=0.55)
    for cls in range(3):
        ok = (y_true == cls) & correct
        error = (y_true == cls) & ~correct
        ax.scatter(xy[ok, 0], xy[ok, 1], s=31, c=colors[cls], edgecolors="white",
                   linewidths=0.55, alpha=0.82, label=f"{names[cls]} correct (n={ok.sum()})")
        ax.scatter(xy[error, 0], xy[error, 1], s=47, facecolors="none", edgecolors=colors[cls],
                   marker="X", linewidths=1.15, label=f"{names[cls]} error (n={error.sum()})")
    ax.text(-0.035, -0.035, "CN probability = 1", ha="right", va="top", weight="bold")
    ax.text(1.035, -0.035, "MCI probability = 1", ha="left", va="top", weight="bold")
    ax.text(0.5, vertices[2, 1] + 0.045, "AD probability = 1", ha="center", weight="bold")
    ax.set_title("Test-set probability simplex", fontsize=12, weight="bold")
    ax.set_aspect("equal"); ax.set_xlim(-0.10, 1.10); ax.set_ylim(-0.10, 0.98); ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 0.98), frameon=False, fontsize=8)
    save(fig, output)


def calibration(confidence, correct, bins=5):
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    means, accuracies, counts = [], [], []
    for i in range(bins):
        mask = ids == i
        counts.append(mask.sum())
        means.append(confidence[mask].mean() if mask.any() else np.nan)
        accuracies.append(correct[mask].mean() if mask.any() else np.nan)
    means, accuracies, counts = map(np.asarray, (means, accuracies, counts))
    ece = sum(n / len(correct) * abs(a - c) for c, a, n in zip(means, accuracies, counts) if n)
    return means, accuracies, counts, ece


def draw_uncertainty(y_true, y_pred, score, output):
    correct = y_true == y_pred
    confidence = score.max(axis=1)
    entropy = -(score * np.log(np.clip(score, 1e-12, 1))).sum(axis=1) / np.log(3)
    means, accuracies, counts, ece = calibration(confidence, correct)
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.1), constrained_layout=True)
    for ax, values, ylabel, title in (
        (axes[0, 0], confidence, "Maximum predicted probability", "(a) Prediction confidence"),
        (axes[0, 1], entropy, "Normalized entropy", "(b) Prediction uncertainty"),
    ):
        groups = [values[correct], values[~correct]]
        parts = ax.violinplot(groups, positions=[1, 2], widths=0.68, showextrema=False)
        for body, color in zip(parts["bodies"], ["#3E7C78", "#B65A5A"]):
            body.set_facecolor(color); body.set_edgecolor("none"); body.set_alpha(0.24)
        for pos, vals, color in zip([1, 2], groups, ["#3E7C78", "#B65A5A"]):
            ax.scatter(pos + rng.uniform(-0.10, 0.10, len(vals)), vals, s=8, color=color, alpha=0.42)
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            ax.plot([pos - 0.16, pos + 0.16], [med, med], color=color, lw=1.8)
            ax.plot([pos, pos], [q1, q3], color=color, lw=4, solid_capstyle="round")
        ax.set_xticks([1, 2], [f"Correct\n(n={correct.sum()})", f"Incorrect\n(n={(~correct).sum()})"])
        ax.set(ylabel=ylabel, title=title, ylim=(0, 1.03)); ax.grid(axis="y", alpha=0.3)

    valid = counts > 0
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], "--", color="#777777", label="Perfect calibration")
    ax.plot(means[valid], accuracies[valid], "o-", color="#416E9B", label=f"Model (ECE={ece:.3f})")
    for x, y, n in zip(means[valid], accuracies[valid], counts[valid]):
        ax.annotate(f"n={n}", (x, y), xytext=(3, 4), textcoords="offset points", fontsize=7)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed accuracy",
           title="(c) Reliability diagram", xlim=(0.3, 1), ylim=(0.3, 1)); ax.legend(frameon=False)

    order = np.argsort(-confidence)
    retained = np.arange(1, len(correct) + 1)
    risk = np.cumsum((~correct[order]).astype(float)) / retained
    ax = axes[1, 1]
    ax.plot(retained / len(correct), risk, color="#8A5A9E", lw=1.7)
    ax.axhline((~correct).mean(), ls="--", color="#777777", label=f"All subjects ({(~correct).mean():.3f})")
    ax.set(xlabel="Coverage", ylabel="Error rate among retained subjects",
           title="(d) Risk–coverage curve", xlim=(0, 1)); ax.legend(frameon=False)
    save(fig, output)
    return ece


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="NPZ with y_true, y_pred and y_score")
    parser.add_argument("--outdir", type=Path, default=Path("figures_output"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred, score = load_predictions(args.predictions)
    draw_simplex(y_true, y_pred, score, args.outdir / "Fig10_probability_simplex")
    ece = draw_uncertainty(y_true, y_pred, score, args.outdir / "Fig11_uncertainty_calibration")
    print(f"n={len(y_true)}, correct={(y_true == y_pred).sum()}, ECE={ece:.6f}")


if __name__ == "__main__":
    main()
