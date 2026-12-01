"""Calculate reproducible one-vs-rest AUCs for the paper's fixed test set."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    data = np.load(args.predictions, allow_pickle=False)
    y_true = data["y_true"].astype(int)
    y_pred = data["y_pred"].astype(int)
    y_score = data["y_score"].astype(float)
    if y_score.shape != (len(y_true), 3):
        raise ValueError("Expected y_score with shape (N, 3)")
    y_score = y_score / y_score.sum(axis=1, keepdims=True)

    names = ("CN", "MCI", "AD")
    per_class = {
        name: float(roc_auc_score((y_true == index).astype(int), y_score[:, index]))
        for index, name in enumerate(names)
    }
    result = {
        "method": "one-vs-rest ROC-AUC; macro-AUC is the unweighted class mean",
        "class_order": list(names),
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "per_class_auc": per_class,
        "macro_auc": float(np.mean(list(per_class.values()))),
        "weighted_auc": float(roc_auc_score(y_true, y_score, multi_class="ovr", average="weighted")),
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
