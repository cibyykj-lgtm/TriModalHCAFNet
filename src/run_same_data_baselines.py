"""Run reproducible same-data baselines on the fixed ADNI split.

All baselines use the same GM, WM, and FDG-PET source volumes. Each volume is
adaptively pooled to an 8 x 8 x 8 grid, and the three modality vectors are
concatenated. Preprocessing and model fitting use the training set only;
hyperparameters are selected on the validation set; the held-out test set is
evaluated once after selection.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PHASES = ("ADNI1", "ADNI2", "ADNI3")
CATEGORIES = ("CN", "MCI", "AD")
MODALITIES = ("graymatter", "whitematter", "pet")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--label_path", default=None)
    parser.add_argument("--output_dir", default="./results/same_data_baselines")
    parser.add_argument("--pool_size", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild_features", action="store_true")
    return parser.parse_args()


def subject_file(category_dir):
    candidates = [
        name for name in os.listdir(category_dir)
        if "subject" in name.lower()
        and "graymatter" in name.lower()
        and name.endswith(".npy")
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one GM subject file in {category_dir}: {candidates}")
    return os.path.join(category_dir, candidates[0])


def extract_features(data_root, subjects, pool_size, batch_size):
    index = {subject: i for i, subject in enumerate(subjects)}
    per_modality = {
        modality: np.full(
            (len(subjects), pool_size ** 3), np.nan, dtype=np.float32
        )
        for modality in MODALITIES
    }

    for phase in PHASES:
        for category in CATEGORIES:
            category_dir = os.path.join(data_root, phase, category)
            if not os.path.isdir(category_dir):
                continue
            ids = [str(x) for x in np.load(subject_file(category_dir), allow_pickle=True)]
            selected = [(local_i, index[sid]) for local_i, sid in enumerate(ids) if sid in index]
            if not selected:
                continue
            local_indices = [item[0] for item in selected]
            global_indices = [item[1] for item in selected]

            for modality in MODALITIES:
                tensor_path = os.path.join(category_dir, f"{modality}.pth")
                volumes = torch.load(tensor_path, map_location="cpu", weights_only=False)
                if len(volumes) != len(ids):
                    raise RuntimeError(f"Subject/tensor mismatch: {tensor_path}")
                for start in range(0, len(local_indices), batch_size):
                    local_batch = local_indices[start:start + batch_size]
                    global_batch = global_indices[start:start + batch_size]
                    batch = volumes[local_batch].float()
                    pooled = F.adaptive_avg_pool3d(
                        batch, (pool_size, pool_size, pool_size)
                    ).flatten(1)
                    per_modality[modality][global_batch] = pooled.numpy()
                del volumes

    missing = {
        modality: [subjects[i] for i in np.where(np.isnan(values).any(axis=1))[0]]
        for modality, values in per_modality.items()
    }
    missing = {key: value for key, value in missing.items() if value}
    if missing:
        raise RuntimeError(f"Missing modality features: {missing}")
    return np.concatenate([per_modality[m] for m in MODALITIES], axis=1)


def specificity_macro(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    values = []
    for i in range(len(labels)):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        values.append(tn / (tn + fp) if tn + fp else 0.0)
    return float(np.mean(values))


def metrics(y_true, y_pred, n_classes, y_score=None):
    class_labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_specificity": specificity_macro(y_true, y_pred, class_labels),
        "confusion_matrix": cm.tolist(),
    }
    if n_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        out.update({
            "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "auc": float(roc_auc_score(y_true, y_score)) if y_score is not None else None,
        })
    return out


def positive_score(model, x):
    """Return a continuous positive-class score when the estimator supports it."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def candidates(seed):
    pca = PCA(n_components=0.95, svd_solver="full")
    models = {}
    for c in (0.01, 0.1, 1.0, 10.0):
        models[f"PCA_LogReg_C={c:g}"] = Pipeline([
            ("scale", StandardScaler()),
            ("pca", clone(pca)),
            ("classifier", LogisticRegression(
                C=c, class_weight="balanced", max_iter=4000,
                solver="lbfgs", random_state=seed,
            )),
        ])
    for c in (0.1, 1.0, 10.0):
        models[f"PCA_LinearSVM_C={c:g}"] = Pipeline([
            ("scale", StandardScaler()),
            ("pca", clone(pca)),
            ("classifier", SVC(
                C=c, kernel="linear", class_weight="balanced",
                random_state=seed,
            )),
        ])
        models[f"PCA_RBFSVM_C={c:g}"] = Pipeline([
            ("scale", StandardScaler()),
            ("pca", clone(pca)),
            ("classifier", SVC(
                C=c, kernel="rbf", gamma="scale", class_weight="balanced",
                random_state=seed,
            )),
        ])
    for depth in (10, 20, None):
        label = "none" if depth is None else str(depth)
        models[f"RandomForest_depth={label}"] = RandomForestClassifier(
            n_estimators=500, max_depth=depth, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed,
        )
    return models


def family(name):
    if name.startswith("PCA_LogReg"):
        return "PCA + multinomial logistic regression"
    if name.startswith("PCA_LinearSVM"):
        return "PCA + linear SVM"
    if name.startswith("PCA_RBFSVM"):
        return "PCA + RBF-SVM"
    return "Random forest"


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.split_path or os.path.join(args.data_root, "split.json")
    label_path = args.label_path or os.path.join(args.data_root, "labels.json")
    with open(split_path, encoding="utf-8") as f:
        split = json.load(f)
    with open(label_path, encoding="utf-8") as f:
        labels = json.load(f)
    subjects = split["train"] + split["val"] + split["test"]
    cache = output_dir / f"pooled_{args.pool_size}cubed_features.npz"
    if cache.exists() and not args.rebuild_features:
        data = np.load(cache)
        if list(data["subjects"]) != subjects:
            raise RuntimeError("Feature cache subject order does not match split.json")
        x = data["features"]
    else:
        x = extract_features(args.data_root, subjects, args.pool_size, args.batch_size)
        np.savez_compressed(cache, subjects=np.asarray(subjects), features=x)

    y = np.asarray([labels[s] for s in subjects], dtype=np.int64)
    n_classes = int(y.max()) + 1
    n_train, n_val = len(split["train"]), len(split["val"])
    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, len(subjects))

    searches = {}
    best_by_family = {}
    for name, model in candidates(args.seed).items():
        model.fit(x[train_idx], y[train_idx])
        val_pred = model.predict(x[val_idx])
        val_score = positive_score(model, x[val_idx]) if n_classes == 2 else None
        val_metrics = metrics(y[val_idx], val_pred, n_classes, val_score)
        score = val_metrics["accuracy"] + val_metrics["macro_f1"]
        searches[name] = {"validation": val_metrics, "selection_score": score}
        group = family(name)
        if group not in best_by_family or score > best_by_family[group][0]:
            best_by_family[group] = (score, name, model)

    final = {}
    predictions = {}
    for group, (_, selected_name, selected_model) in best_by_family.items():
        # Keep the model fitted on the training set only. The validation set is
        # used solely for configuration selection, matching the main protocol.
        test_pred = selected_model.predict(x[test_idx])
        test_score = positive_score(selected_model, x[test_idx]) if n_classes == 2 else None
        final[group] = {
            "selected_configuration": selected_name,
            "validation_metrics": searches[selected_name]["validation"],
            "test_metrics": metrics(y[test_idx], test_pred, n_classes, test_score),
        }
        predictions[group] = test_pred.tolist()

    report = {
        "protocol": {
            "source_modalities": ["GM", "WM", "FDG-PET"],
            "feature_representation": f"adaptive average pooling to {args.pool_size}^3 per modality and concatenation",
            "split_sizes": {key: len(value) for key, value in split.items()},
            "split_path": str(split_path),
            "label_path": str(label_path),
            "num_classes": n_classes,
            "selection": "models fitted on train only; hyperparameters selected on validation ACC + macro-F1; test evaluated once",
            "seed": args.seed,
        },
        "models": final,
    }
    with open(output_dir / "same_data_baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    np.savez_compressed(
        output_dir / "same_data_baseline_test_predictions.npz",
        y_true=y[test_idx],
        **{name.replace(" ", "_"): np.asarray(value) for name, value in predictions.items()},
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
