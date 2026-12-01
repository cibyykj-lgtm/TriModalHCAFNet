#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TriModalHCAFNet 完整评估脚本
================================
输出四维指标 (ACC / Recall / Specificity / F1)：
  - 三分类 (CN/MCI/AD)：per-class + macro
  - 三组二分类 (CN vs AD / CN vs MCI / AD vs MCI)：+ AUC

无需重新训练，仅加载 best_model.pth 做推理。
在 AutoDL 上直接运行：
    python eval_full.py --data /path/to/prepared_data \
                        --ckpt ./checkpoints/TriModalHCAFNet/best_model.pth

输出文件 (保存到 --out 目录)：
    3class_metrics.json   — 三分类完整指标
    3class_yhat.npz       — y_true, y_pred, y_score (可复现画图)
    binary_results.json   — 三组二分类完整指标
    binary_yhat.npz       — 每组任务的 y_true, y_pred, y_score
    eval_summary.csv      — 汇总表 (可直接贴进论文)
    confusion_matrices.png— 混淆矩阵图 (英文标签，避免字体问题)
"""
import os
import sys
import json
import gc
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)
from sklearn.preprocessing import StandardScaler

# ============================================================
# 路径 & 依赖
# ============================================================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ADNIDataset
from model import TriModalHCAFNet

# 可选依赖 (画图)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False


# ============================================================
# 特征提取器 (复用 GAP 层输出 128 维深层特征)
# ============================================================
class FeatureExtractor(nn.Module):
    """提取 GAP 层 128 维深层特征，用于二分类 XGBoost"""
    def __init__(self, model):
        super().__init__()
        self.encoder_gm  = model.encoder_gm
        self.encoder_wm  = model.encoder_wm
        self.encoder_pet = model.encoder_pet
        self.struct_hcafm = model.struct_hcafm
        self.func_hcafm   = model.func_hcafm
        self.gap = model.gap

    def forward(self, gm, wm, pet):
        f_gm  = self.encoder_gm(gm)
        f_wm  = self.encoder_wm(wm)
        f_pet = self.encoder_pet(pet)
        f_struct = self.struct_hcafm(f_gm, f_wm)
        f_fused  = self.func_hcafm(f_struct, f_pet)
        return self.gap(f_fused).flatten(1)


# ============================================================
# 指标计算
# ============================================================
def metrics_from_cm(cm):
    """从混淆矩阵计算 per-class 四维指标

    cm: (C, C) 混淆矩阵, cm[i,j] = 真实i被预测为j的数量
    返回: list of dict, 每个 dict 含 precision/recall/specificity/f1
    """
    C = cm.shape[0]
    total = cm.sum()
    results = []
    for i in range(C):
        TP = int(cm[i, i])
        FN = int(cm[i, :].sum() - TP)
        FP = int(cm[:, i].sum() - TP)
        TN = int(total - TP - FN - FP)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0    # = sensitivity
        spec      = TN / (TN + FP) if (TN + FP) > 0 else 0.0    # specificity
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        results.append({
            "precision":   precision,
            "recall":      recall,       # 敏感度 sensitivity
            "specificity": spec,
            "f1":          f1,
            "support":     TP + FN,
        })
    return results


def macro_avg(per_class):
    """宏平均"""
    keys = ["precision", "recall", "specificity", "f1"]
    return {k: float(np.mean([pc[k] for pc in per_class])) for k in keys}


def binary_metrics(y_true, y_pred, y_score=None):
    """二分类四维指标 + AUC

    y_true/y_pred: 0/1 数组 (0=negative, 1=positive)
    y_score: positive class 的概率 (用于 AUC)
    """
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = int(cm[0,0]), int(cm[0,1]), int(cm[1,0]), int(cm[1,1])

    acc  = (TP + TN) / (TP + TN + FP + FN)
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0   # recall of positive
    spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0   # specificity
    # 论文表5报告两类F1的算术平均，而不是仅报告正类F1。
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc  = roc_auc_score(y_true, y_score) if y_score is not None else None

    return {
        "accuracy":    acc,
        "sensitivity": sens,    # 召回率
        "specificity": spec,
        "f1":          float(f1),
        "auc":         auc,
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "cm": cm.tolist(),
    }


def find_threshold(scores, y_true):
    """在验证集上找最优阈值 (最大化 accuracy)"""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    best_acc, best_th = 0, 0.5
    for th in thresholds:
        acc = accuracy_score(y_true, (scores >= th).astype(int))
        if acc > best_acc:
            best_acc, best_th = acc, th
    return best_th, best_acc


# ============================================================
# 三分类推理
# ============================================================
@torch.no_grad()
def eval_3class(model, loader, device):
    """三分类推理，返回 y_true, y_pred, y_score(softmax)"""
    model.eval()
    all_preds, all_labels, all_scores = [], [], []
    for gm, wm, pet, labels in loader:
        gm  = gm.to(device)
        wm  = wm.to(device)
        pet = pet.to(device)
        logits = model(gm, wm, pet)
        probs  = torch.softmax(logits, dim=1)
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_scores.append(probs.cpu().numpy())
        del gm, wm, pet, logits, probs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return (np.array(all_labels), np.array(all_preds),
            np.vstack(all_scores))


# ============================================================
# 二分类：提取深层特征
# ============================================================
@torch.no_grad()
def extract_features(model, loader, device):
    """提取 GAP 128 维深层特征"""
    extractor = FeatureExtractor(model).to(device).eval()
    all_feats, all_labels = [], []
    for gm, wm, pet, labels in loader:
        gm  = gm.to(device)
        wm  = wm.to(device)
        pet = pet.to(device)
        feat = extractor(gm, wm, pet)
        all_feats.append(feat.cpu().numpy())
        all_labels.extend(labels.numpy())
        del gm, wm, pet, feat
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return np.vstack(all_feats), np.array(all_labels)


def load_aal116(data_root):
    """加载 AAL116 脑区特征"""
    aal_data = {}
    for phase in ['ADNI1', 'ADNI2', 'ADNI3']:
        for cat in ['CN', 'MCI', 'AD']:
            d = os.path.join(data_root, phase, cat)
            if not os.path.exists(d):
                continue
            aal_files = [f for f in os.listdir(d)
                         if 'AAL116' in f and f.endswith('.npy')]
            subj_files = [f for f in os.listdir(d)
                          if 'subject' in f.lower() and 'roi' in f.lower()
                          and f.endswith('.npy')]
            if not aal_files or not subj_files:
                continue
            aal = np.load(os.path.join(d, aal_files[0]), allow_pickle=True)
            subjs = np.load(os.path.join(d, subj_files[0]), allow_pickle=True)
            for i, s in enumerate(subjs):
                if i < aal.shape[0]:
                    aal_data[str(s)] = aal[i].astype(np.float32)
    print(f"  AAL116 加载: {len(aal_data)} 个被试", flush=True)
    return aal_data


def build_binary_features(subjects, img_feats, aal_data):
    """拼接深层特征(128) + AAL116(116) = 244 维"""
    feats = []
    for i, subj in enumerate(subjects):
        aal_vec = aal_data.get(subj, np.zeros(116, dtype=np.float32))
        feats.append(np.concatenate([img_feats[i], aal_vec]))
    return np.array(feats)


def make_binary_split(split_3class, labels_3class, keep_classes):
    """从三分类 split 派生二分类 split (保留 keep_classes 的样本)

    keep_classes: list of 2 个 label 值，如 [0, 2] 表示 CN vs AD
    返回: (subjects_list, binary_labels_dict, binary_label_map)
    """
    # {original_label: new_binary_label}
    binary_map = {keep_classes[0]: 0, keep_classes[1]: 1}
    new_split = {}
    for key in ['train', 'val', 'test']:
        subs = []
        for s in split_3class[key]:
            if labels_3class[s] in keep_classes:
                subs.append(s)
        new_split[key] = subs
    return new_split, binary_map


# ============================================================
# 画混淆矩阵 (英文标签)
# ============================================================
def plot_confusion(cm, classes, title, savepath):
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.set_title(title, fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('True', fontsize=10)
    # 格子内写数字
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(savepath, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ============================================================
# 主函数
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="TriModalHCAFNet 完整评估")
    ap.add_argument("--data", default=None, required=True,
                    help="数据根目录")
    ap.add_argument("--ckpt", default="./checkpoints/TriModalHCAFNet/best_model.pth",
                    help="best_model.pth 路径")
    ap.add_argument("--out", default="./eval_results",
                    help="结果输出目录")
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}\n", flush=True)

    # ---- 加载数据 split / labels ----
    split_path  = os.path.join(args.data, "split.json")
    label_path  = os.path.join(args.data, "labels.json")
    with open(split_path) as f:
        split_3 = json.load(f)
    with open(label_path) as f:
        labels_all = json.load(f)

    print(f"训练集: {len(split_3['train'])}, "
          f"验证集: {len(split_3['val'])}, "
          f"测试集: {len(split_3['test'])}\n", flush=True)

    CLASS_NAMES_3 = ["CN", "MCI", "AD"]

    # ---- 加载模型 ----
    print("加载模型...", flush=True)
    model = TriModalHCAFNet(
        num_classes=3, channels=128, num_heads=4,
        num_ca_layers=3, dropout=0.3
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"  Epoch {ckpt['epoch']}, val_acc={ckpt['val_acc']:.4f}\n", flush=True)

    # ========================================================
    # Part 1: 三分类测试集推理
    # ========================================================
    print("=" * 60)
    print("Part 1: 三分类 (CN/MCI/AD) 测试集评估")
    print("=" * 60, flush=True)

    test_ds = ADNIDataset(args.data, split_3['test'], labels_all, augment=False)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False)

    y_true_3, y_pred_3, y_score_3 = eval_3class(model, test_loader, device)

    cm_3 = confusion_matrix(y_true_3, y_pred_3)
    per_class = metrics_from_cm(cm_3)
    macro = macro_avg(per_class)
    acc_3 = accuracy_score(y_true_3, y_pred_3)

    print(f"\n混淆矩阵 (行=真实, 列=预测):")
    print(f"        CN  MCI  AD")
    for i, name in enumerate(CLASS_NAMES_3):
        print(f"  {name:4s} {cm_3[i,0]:4d} {cm_3[i,1]:4d} {cm_3[i,2]:4d}")

    print(f"\n{'类别':<6} {'Precision':>10} {'Recall':>10} "
          f"{'Specificity':>12} {'F1':>10} {'Support':>8}")
    print("-" * 60)
    for i, name in enumerate(CLASS_NAMES_3):
        pc = per_class[i]
        print(f"{name:<6} {pc['precision']*100:>9.2f}% {pc['recall']*100:>9.2f}% "
              f"{pc['specificity']*100:>11.2f}% {pc['f1']*100:>9.2f}% "
              f"{pc['support']:>8}")
    print("-" * 60)
    print(f"{'宏平均':<6} {macro['precision']*100:>9.2f}% {macro['recall']*100:>9.2f}% "
          f"{macro['specificity']*100:>11.2f}% {macro['f1']*100:>9.2f}%")
    print(f"\n整体 Accuracy: {acc_3*100:.2f}%")

    # 保存
    np.savez(os.path.join(args.out, "3class_yhat.npz"),
             y_true=y_true_3, y_pred=y_pred_3, y_score=y_score_3,
             subjects=np.array(split_3['test']))

    results_3class = {
        "task": "Three-class (CN/MCI/AD)",
        "accuracy": float(acc_3),
        "macro": macro,
        "per_class": {CLASS_NAMES_3[i]: per_class[i] for i in range(3)},
        "confusion_matrix": cm_3.tolist(),
        "class_order": CLASS_NAMES_3,
        "n_test": len(y_true_3),
        "best_epoch": ckpt["epoch"],
    }
    with open(os.path.join(args.out, "3class_metrics.json"), "w") as f:
        json.dump(results_3class, f, indent=2, ensure_ascii=False)

    plot_confusion(cm_3, CLASS_NAMES_3,
                   "Confusion Matrix (3-class)",
                   os.path.join(args.out, "cm_3class.png"))

    # ========================================================
    # Part 2: 三组二分类 (XGBoost)
    # ========================================================
    print("\n" + "=" * 60)
    print("Part 2: 三组二分类 (深层特征 + AAL116 + XGBoost)")
    print("=" * 60, flush=True)

    if not HAS_XGB:
        print("⚠️ xgboost 未安装，跳过二分类。pip install xgboost 后重试。")
    else:
        aal_data = load_aal116(args.data)

        # 三组二分类任务定义
        # keep_classes 用原始 label: 0=CN, 1=MCI, 2=AD
        binary_tasks = [
            ("CN vs AD",  [0, 2], ["CN", "AD"]),
            ("CN vs MCI", [0, 1], ["CN", "MCI"]),
            ("AD vs MCI", [2, 1], ["AD", "MCI"]),
        ]

        # 先提取三分类模型对所有样本的深层特征 (一次性提取，三组共用)
        print("\n提取深层特征 (train/val/test 全量)...", flush=True)
        all_features = {}
        for key in ['train', 'val', 'test']:
            ds = ADNIDataset(args.data, split_3[key], labels_all, augment=False)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=args.batch_size, shuffle=False)
            feats, _ = extract_features(model, loader, device)
            all_features[key] = feats
            print(f"  {key}: {feats.shape}", flush=True)

        binary_results = []
        binary_yhat = {}

        for task_name, keep_classes, names in binary_tasks:
            print(f"\n--- {task_name} ---", flush=True)
            new_split, bmap = make_binary_split(
                split_3, labels_all, keep_classes)

            # 构建二分类特征矩阵
            datasets = {}
            for key in ['train', 'val', 'test']:
                subs = new_split[key]
                # 找到每个 subject 在 split_3[key] 中的位置
                idx_map = {s: i for i, s in enumerate(split_3[key])}
                idxs = [idx_map[s] for s in subs if s in idx_map]
                img_feats = all_features[key][idxs]
                X = build_binary_features(subs, img_feats, aal_data)
                y = np.array([bmap[labels_all[s]] for s in subs])
                datasets[key] = (X, y, subs)

            train_X, train_y, _ = datasets['train']
            val_X, val_y, _     = datasets['val']
            test_X, test_y, test_subs = datasets['test']

            print(f"  train:{len(train_y)} val:{len(val_y)} test:{len(test_y)}",
                  flush=True)

            # StandardScaler
            scaler = StandardScaler()
            train_X_s = scaler.fit_transform(train_X)
            val_X_s   = scaler.transform(val_X)
            test_X_s  = scaler.transform(test_X)

            # XGBoost
            xgb_model = xgb.XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.5,
                reg_lambda=1.0, reg_alpha=0.5,
                random_state=42, eval_metric="logloss",
                use_label_encoder=False
            )
            xgb_model.fit(train_X_s, train_y)

            # 阈值优化 (验证集)
            val_scores  = xgb_model.predict_proba(val_X_s)[:, 1]
            test_scores = xgb_model.predict_proba(test_X_s)[:, 1]
            best_th, val_acc = find_threshold(val_scores, val_y)
            test_pred = (test_scores >= best_th).astype(int)

            m = binary_metrics(test_y, test_pred, test_scores)

            print(f"  阈值={best_th:.4f} (验证集Acc={val_acc*100:.2f}%)")
            print(f"  Accuracy   : {m['accuracy']*100:.2f}%")
            print(f"  Sensitivity: {m['sensitivity']*100:.2f}%  "
                  f"(TP={m['TP']}, FN={m['FN']})")
            print(f"  Specificity: {m['specificity']*100:.2f}%  "
                  f"(TN={m['TN']}, FP={m['FP']})")
            print(f"  F1         : {m['f1']*100:.2f}%")
            print(f"  AUC        : {m['auc']:.4f}")

            cm_b = np.array(m["cm"])
            print(f"  混淆矩阵:\n    {names[0]}(真负)  {names[1]}(真正)")
            print(f"    {names[0]}(预测负)  {cm_b[0,0]:4d}  {cm_b[0,1]:4d}")
            print(f"    {names[1]}(预测正)  {cm_b[1,0]:4d}  {cm_b[1,1]:4d}")

            binary_results.append({
                "task": task_name,
                "class_order": names,
                "positive_class": names[1],
                "threshold": float(best_th),
                **{k: (float(v) if not isinstance(v, list) else v)
                   for k, v in m.items()},
                "n_test": len(test_y),
            })

            binary_yhat[task_name] = {
                "y_true": test_y.tolist(),
                "y_pred": test_pred.tolist(),
                "y_score": test_scores.tolist(),
                "subjects": list(test_subs),
            }

            plot_confusion(
                cm_b, names,
                f"Confusion Matrix ({task_name})",
                os.path.join(args.out, f"cm_{task_name.replace(' vs ','_')}.png"))

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 保存二分类结果
        with open(os.path.join(args.out, "binary_results.json"), "w") as f:
            json.dump(binary_results, f, indent=2, ensure_ascii=False)
        np.savez(os.path.join(args.out, "binary_yhat.npz"),
                 **{k: np.array(v["y_true"]) for k, v in binary_yhat.items()},
                 **{k+"_pred": np.array(v["y_pred"]) for k, v in binary_yhat.items()},
                 **{k+"_score": np.array(v["y_score"]) for k, v in binary_yhat.items()})

    # ========================================================
    # Part 3: 汇总 CSV
    # ========================================================
    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)

    import csv
    csv_path = os.path.join(args.out, "eval_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Task", "Class", "Precision(%)", "Recall/Sens(%)",
                     "Specificity(%)", "F1(%)", "AUC", "Support"])

        # 三分类 per-class
        for i, name in enumerate(CLASS_NAMES_3):
            pc = per_class[i]
            w.writerow([f"3-class", name,
                        f"{pc['precision']*100:.2f}",
                        f"{pc['recall']*100:.2f}",
                        f"{pc['specificity']*100:.2f}",
                        f"{pc['f1']*100:.2f}",
                        "", pc["support"]])
        w.writerow(["3-class", "MACRO",
                    f"{macro['precision']*100:.2f}",
                    f"{macro['recall']*100:.2f}",
                    f"{macro['specificity']*100:.2f}",
                    f"{macro['f1']*100:.2f}",
                    "", len(y_true_3)])

        if HAS_XGB:
            for r in binary_results:
                w.writerow([r["task"], r["positive_class"]+" (pos)",
                            "", f"{r['sensitivity']*100:.2f}",
                            f"{r['specificity']*100:.2f}",
                            f"{r['f1']*100:.2f}",
                            f"{r['auc']:.4f}", r["n_test"]])
                w.writerow([r["task"], "(Overall ACC="
                            f"{r['accuracy']*100:.2f}%)",
                            "", "", "", "", "", ""])

    print(f"\n所有结果已保存到: {args.out}/")
    print(f"  3class_metrics.json   — 三分类完整指标")
    print(f"  3class_yhat.npz       — 三分类 y_true/y_pred/y_score")
    print(f"  binary_results.json   — 二分类完整指标")
    print(f"  binary_yhat.npz       — 二分类 y_true/y_pred/y_score")
    print(f"  eval_summary.csv      — 汇总表 (可直接贴论文)")
    print(f"  cm_*.png              — 混淆矩阵图")
    print(f"\n✅ 完成!")


if __name__ == "__main__":
    main()
