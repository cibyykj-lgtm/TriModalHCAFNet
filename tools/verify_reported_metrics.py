#!/usr/bin/env python3
"""Recompute paper metrics from saved subject-level predictions."""
import argparse
import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", help="Path to binary_3tasks_predictions.json")
    args = parser.parse_args()
    payload = json.load(open(args.predictions, encoding="utf-8"))

    for key, item in payload.items():
        truth = np.asarray(item["y_true"], dtype=int)
        score = np.asarray(item["y_score"], dtype=float)
        threshold = float(item["threshold"])
        prediction = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        result = {
            "task": item.get("task", key),
            "n": int(truth.size),
            "threshold": threshold,
            "accuracy": float(accuracy_score(truth, prediction)),
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
            "macro_f1": float(f1_score(truth, prediction, average="macro")),
            "auc": float(roc_auc_score(truth, score)),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
