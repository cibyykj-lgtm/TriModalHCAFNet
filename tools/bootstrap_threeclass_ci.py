"""Compute subject-level percentile-bootstrap CIs for the manuscript Table 7."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="NPZ containing y_true and y_pred")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("three_class_bootstrap_ci.json"))
    args = parser.parse_args()
    data = np.load(args.predictions, allow_pickle=False)
    y_true, y_pred = data["y_true"].astype(int), data["y_pred"].astype(int)
    rng = np.random.default_rng(args.seed)
    samples = {name: [] for name in ("ACC", "Macro-F1", "CN recall", "MCI recall", "AD recall")}
    for _ in range(args.replicates):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_pred[idx]
        samples["ACC"].append(accuracy_score(yt, yp))
        samples["Macro-F1"].append(f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0))
        recalls = recall_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)
        for name, value in zip(("CN recall", "MCI recall", "AD recall"), recalls):
            samples[name].append(value)
    point = {"ACC": accuracy_score(y_true, y_pred),
             "Macro-F1": f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro")}
    point.update(dict(zip(("CN recall", "MCI recall", "AD recall"),
                          recall_score(y_true, y_pred, labels=[0, 1, 2], average=None))))
    result = {"n_test": len(y_true), "bootstrap_replicates": args.replicates, "seed": args.seed,
              "metrics": {name: {"estimate": point[name],
                                  "ci_low": float(np.percentile(values, 2.5)),
                                  "ci_high": float(np.percentile(values, 97.5))}
                          for name, values in samples.items()}}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
