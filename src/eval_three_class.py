#!/usr/bin/env python3
import os, sys, json, gc, argparse
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ADNIDataset
from model import TriModalHCAFNet

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="./checkpoints/TriModalHCAFNet/best_model.pth")
ap.add_argument("--data", default=None, required=True,
                help="Path to the locally prepared ADNI-derived data")
args = ap.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}", flush=True)
print(f"模型: {args.ckpt}", flush=True)

print("读取 split...", flush=True)
with open(os.path.join(args.data, "split.json")) as f:
    split = json.load(f)
with open(os.path.join(args.data, "labels.json")) as f:
    labels = json.load(f)

print(f"构建测试集 ({len(split['test'])} 人)...", flush=True)
test_ds = ADNIDataset(args.data, split["test"], labels, augment=False)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1, shuffle=False)

print("加载模型权重...", flush=True)
model = TriModalHCAFNet().to(device)
ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"来自 Epoch {ckpt['epoch']}", flush=True)

print("开始逐样本评估 (首次加载.pth文件较慢)...", flush=True)
preds, trues, scores = [], [], []
with torch.no_grad():
    for i, (gm, wm, pet, lb) in enumerate(test_loader):
        gm, wm, pet = gm.to(device), wm.to(device), pet.to(device)
        out = model(gm, wm, pet)
        prob = torch.softmax(out, dim=1)
        preds.append(out.argmax(1).item())
        trues.append(lb.item())
        scores.append(prob.squeeze(0).cpu().numpy())
        del gm, wm, pet, out, prob
        gc.collect()
        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(test_ds)}", flush=True)

acc = accuracy_score(trues, preds)
f1 = f1_score(trues, preds, average="macro")
cm = confusion_matrix(trues, preds)

print(f"\n{'='*50}")
print(f"Accuracy  : {acc:.4f}")
print(f"F1 (macro): {f1:.4f}")
print(f"\n{classification_report(trues, preds, target_names=['CN','MCI','AD'], digits=4)}")
print(f"混淆矩阵:\n{cm}")

out_path = os.path.join(os.path.dirname(args.ckpt), "test_results.json")
with open(out_path, "w") as f:
    json.dump({"test_acc": float(acc), "test_f1": float(f1),
               "confusion_matrix": cm.tolist(), "best_epoch": ckpt["epoch"]},
              f, indent=2)
print(f"\n已保存: {out_path}", flush=True)

# Subject-level outputs used by Figures 10–11 and Table 7. Subject identifiers
# are intentionally omitted; array order follows split["test"].
npz_path = os.path.join(os.path.dirname(args.ckpt), "3class_yhat.npz")
np.savez_compressed(npz_path, y_true=np.asarray(trues), y_pred=np.asarray(preds),
                    y_score=np.asarray(scores))
print(f"已保存被试级预测（不含身份信息）: {npz_path}", flush=True)
