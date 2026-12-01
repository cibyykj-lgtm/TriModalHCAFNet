#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""二分类评估（单独跑，三分类结果已产出）"""
import os, sys, json, gc, argparse
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ADNIDataset
from model import TriModalHCAFNet
from eval_full import (FeatureExtractor, load_aal116, build_binary_features,
                       make_binary_split, binary_metrics, find_threshold,
                       plot_confusion, extract_features)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None, required=True,
                help="Path to the locally prepared ADNI-derived data")
ap.add_argument("--ckpt", default="./checkpoints/TriModalHCAFNet/best_model.pth")
ap.add_argument("--out", default="./eval_results")
ap.add_argument("--batch_size", type=int, default=2)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}", flush=True)

split_3 = json.load(open(os.path.join(args.data, "split.json")))
labels_all = json.load(open(os.path.join(args.data, "labels.json")))

# 加载模型
m = TriModalHCAFNet(num_classes=3, channels=128, num_heads=4,
                    num_ca_layers=3, dropout=0.3).to(device)
ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
m.load_state_dict(ckpt["model_state"])
print(f"模型: epoch {ckpt['epoch']}", flush=True)

# AAL116
aal_data = load_aal116(args.data)

# 提取全量深层特征
print("\n提取深层特征 (train/val/test)...", flush=True)
all_features = {}
for key in ['train', 'val', 'test']:
    ds = ADNIDataset(args.data, split_3[key], labels_all, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                          shuffle=False)
    feats, _ = extract_features(m, loader, device)
    all_features[key] = feats
    print(f"  {key}: {feats.shape}", flush=True)

# 三组二分类
binary_tasks = [
    ("CN vs AD",  [0, 2], ["CN", "AD"]),
    ("CN vs MCI", [0, 1], ["CN", "MCI"]),
    ("AD vs MCI", [2, 1], ["AD", "MCI"]),
]

binary_results = []
binary_yhat = {}

for task_name, keep_classes, names in binary_tasks:
    print(f"\n--- {task_name} ---", flush=True)
    new_split, bmap = make_binary_split(split_3, labels_all, keep_classes)

    datasets = {}
    for key in ['train', 'val', 'test']:
        subs = new_split[key]
        idx_map = {s: i for i, s in enumerate(split_3[key])}
        idxs = [idx_map[s] for s in subs if s in idx_map]
        X = build_binary_features(subs, all_features[key][idxs], aal_data)
        y = np.array([bmap[labels_all[s]] for s in subs])
        datasets[key] = (X, y, subs)

    tr_X, tr_y, _ = datasets['train']
    va_X, va_y, _ = datasets['val']
    te_X, te_y, te_subs = datasets['test']
    print(f"  train:{len(tr_y)} val:{len(va_y)} test:{len(te_y)}", flush=True)

    scaler = StandardScaler()
    tr_Xs = scaler.fit_transform(tr_X)
    va_Xs = scaler.transform(va_X)
    te_Xs = scaler.transform(te_X)

    xgb_m = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, reg_alpha=0.5,
        random_state=42, eval_metric="logloss", use_label_encoder=False)
    xgb_m.fit(tr_Xs, tr_y)

    va_scores = xgb_m.predict_proba(va_Xs)[:, 1]
    te_scores = xgb_m.predict_proba(te_Xs)[:, 1]
    best_th, va_acc = find_threshold(va_scores, va_y)
    te_pred = (te_scores >= best_th).astype(int)
    met = binary_metrics(te_y, te_pred, te_scores)

    print(f"  阈值={best_th:.4f} (val_acc={va_acc*100:.2f}%)")
    print(f"  Accuracy   : {met['accuracy']*100:.2f}%")
    print(f"  Sensitivity: {met['sensitivity']*100:.2f}%  (TP={met['TP']}, FN={met['FN']})")
    print(f"  Specificity: {met['specificity']*100:.2f}%  (TN={met['TN']}, FP={met['FP']})")
    print(f"  Macro-F1   : {met['f1']*100:.2f}%")
    print(f"  AUC        : {met['auc']:.4f}")

    cm_b = np.array(met["cm"])
    plot_confusion(cm_b, names, f"Confusion Matrix ({task_name})",
                   os.path.join(args.out, f"cm_{task_name.replace(' vs ','_')}.png"))

    binary_results.append({"task": task_name, "class_order": names,
                           "positive_class": names[1],
                           "threshold": float(best_th),
                           **{k: (float(v) if not isinstance(v, list) else v)
                              for k, v in met.items()},
                           "n_test": len(te_y)})
    output_key = task_name.replace(" vs ", "_")
    binary_yhat[output_key] = {"task": task_name, "names": names,
                               "threshold": float(best_th),
                               "y_true": te_y.tolist(),
                               "y_pred": te_pred.tolist(),
                               "y_score": te_scores.tolist()}
    gc.collect()

with open(os.path.join(args.out, "binary_results.json"), "w") as f:
    json.dump(binary_results, f, indent=2, ensure_ascii=False)
with open(os.path.join(args.out, "binary_3tasks_predictions.json"), "w") as f:
    json.dump(binary_yhat, f, indent=2, ensure_ascii=False)
print(f"\n✅ 二分类完成，结果保存到 {args.out}/")
