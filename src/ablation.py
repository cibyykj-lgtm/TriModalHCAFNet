#!/usr/bin/env python3
"""消融实验脚本 — 7组对比实验

Exp1: 灰质(GM)单模态
Exp2: 白质(WM)单模态（结果由run_wm_only_ablation.py产生）
Exp3: PET单模态
Exp4: GM+PET 双模态交叉注意力
Exp5: GM+WM+PET 三路早期融合(拼接)
Exp6: GM+WM+PET 三路单层交叉注意力
Exp7: GM+WM+PET 三路层级交叉注意力 (完整模型)
"""
import os
import sys
import json
import time
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
try:
    from torch.cuda.amp import GradScaler, autocast
except ImportError:
    from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dataset import get_dataloaders, ADNIDataset
from model import (TriModalHCAFNet, DualModalHCAFNet, EarlyFusion3Model,
                   SingleModalityModel, SingleLayerTriModalModel)


# ============================================================
# 公共工具
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            factor = self.current_epoch / max(1, self.warmup_epochs)
        else:
            progress = (self.current_epoch - self.warmup_epochs) / \
                       max(1, self.total_epochs - self.warmup_epochs)
            factor = self.eta_min + 0.5 * (1 - self.eta_min) * \
                     (1 + np.cos(np.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * factor

    def get_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for gm, wm, pet, labels in loader:
        gm = gm.to(device, non_blocking=True)
        wm = wm.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(gm, wm, pet)
        total_loss += criterion(outputs, labels).item()
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        del gm, wm, pet, labels, outputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    n = len(loader)
    return (total_loss / n, accuracy_score(all_labels, all_preds),
            f1_score(all_labels, all_preds, average="macro"),
            confusion_matrix(all_labels, all_preds), all_preds, all_labels)


# ============================================================
# 单次实验训练函数
# ============================================================
def run_experiment(name, model, train_loader, val_loader, test_loader,
                   class_weights, device, args, save_dir):
    """训练一个模型并返回测试结果"""
    print(f"\n{'='*60}")
    print(f"实验: {name}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")

    os.makedirs(save_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=args.label_smoothing
    )
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    scheduler = WarmupCosineScheduler(optimizer, args.warmup_epochs,
                                       args.epochs)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    best_score, patience_count = 0.0, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [],
               "val_acc": [], "train_f1": [], "val_f1": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        t_loss, t_preds, t_labels = 0.0, [], []
        optimizer.zero_grad()

        for gm, wm, pet, labels in train_loader:
            gm = gm.to(device, non_blocking=True)
            wm = wm.to(device, non_blocking=True)
            pet = pet.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast(enabled=(device.type == "cuda")):
                outputs = model(gm, wm, pet)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            t_loss += loss.item()
            t_preds.extend(outputs.argmax(1).cpu().numpy())
            t_labels.extend(labels.cpu().numpy())

        scheduler.step()
        t_loss /= len(train_loader)
        t_acc = accuracy_score(t_labels, t_preds)
        t_f1 = f1_score(t_labels, t_preds, average="macro")

        v_loss, v_acc, v_f1, v_cm, _, _ = evaluate(
            model, val_loader, criterion, device)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        history["train_f1"].append(t_f1)
        history["val_f1"].append(v_f1)

        elapsed = time.time() - t0
        print(f"  [{epoch:03d}/{args.epochs}] {elapsed:.0f}s "
              f"t_loss={t_loss:.4f} v_acc={v_acc:.4f} v_f1={v_f1:.4f}")

        composite = v_acc + v_f1
        if composite > best_score:
            best_score = composite
            patience_count = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                         "val_acc": v_acc, "val_f1": v_f1},
                        os.path.join(save_dir, "best_model.pth"))
        else:
            patience_count += 1

        if patience_count >= args.patience:
            print(f"  早停 (epoch {epoch})")
            break

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ---- 测试集评估 ----
    ckpt = torch.load(os.path.join(save_dir, "best_model.pth"),
                       map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    _, test_acc, test_f1, test_cm, all_p, all_l = evaluate(
        model, test_loader, criterion, device)

    report = classification_report(all_l, all_p,
                                    target_names=["CN", "MCI", "AD"],
                                    digits=4, output_dict=True)
    params = sum(p.numel() for p in model.parameters())

    result = {
        "name": name,
        "params": params,
        "test_acc": float(test_acc),
        "test_f1": float(test_f1),
        "cn_f1": float(report["CN"]["f1-score"]),
        "mci_f1": float(report["MCI"]["f1-score"]),
        "ad_f1": float(report["AD"]["f1-score"]),
        "confusion_matrix": test_cm.tolist(),
        "best_epoch": ckpt["epoch"],
    }
    with open(os.path.join(save_dir, "test_results.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"  测试 Acc={test_acc:.4f}  F1={test_f1:.4f}")
    return result


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="消融实验")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--split_path", type=str, default=None)
    parser.add_argument("--label_path", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_ca_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    if not os.path.exists(args.data_root):
        raise FileNotFoundError(f"数据目录不存在: {args.data_root}")
    if args.split_path is None:
        args.split_path = os.path.join(args.data_root, "split.json")
    if args.label_path is None:
        args.label_path = os.path.join(args.data_root, "labels.json")

    # 加载数据（所有实验共用同一套固定划分）
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        args.data_root, args.split_path, args.label_path, args.batch_size,
        num_workers=args.num_workers)

    all_results = []
    ch, heads, layers, dropout = (
        args.channels, args.num_heads, args.num_ca_layers, args.dropout
    )

    # ---- 实验1: GM单模态 ----
    model1 = SingleModalityModel(num_classes=3, channels=ch,
                                  modality='gm', dropout=dropout).to(device)
    r1 = run_experiment("Exp1: GM单模态", model1,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp1_gm_only"))
    all_results.append(r1)
    del model1
    if device.type == "cuda": torch.cuda.empty_cache()

    # ---- 实验2: WM单模态 ----
    model2 = SingleModalityModel(num_classes=3, channels=ch,
                                  modality='wm', dropout=dropout).to(device)
    r2 = run_experiment("Exp2: WM单模态", model2,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp2_wm_only"))
    all_results.append(r2)
    del model2
    if device.type == "cuda": torch.cuda.empty_cache()

    # ---- 实验3: PET单模态 ----
    model2 = SingleModalityModel(num_classes=3, channels=ch,
                                  modality='pet', dropout=dropout).to(device)
    r3 = run_experiment("Exp3: PET单模态", model2,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp3_pet_only"))
    all_results.append(r3)
    del model2
    if device.type == "cuda": torch.cuda.empty_cache()

    # ---- 实验4: GM+PET 双模态交叉注意力 ----
    model3 = DualModalHCAFNet(num_classes=3, channels=ch,
                               num_heads=heads, num_ca_layers=layers,
                               dropout=dropout).to(device)
    r4 = run_experiment("Exp4: GM+PET 双模态", model3,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp4_gm_pet"))
    all_results.append(r4)
    del model3
    if device.type == "cuda": torch.cuda.empty_cache()

    # ---- 实验5: 三路早期融合(拼接) ----
    model4 = EarlyFusion3Model(num_classes=3, channels=ch,
                                dropout=dropout).to(device)
    r5 = run_experiment("Exp5: 三路早期融合", model4,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp5_early_fusion3"))
    all_results.append(r5)
    del model4
    if device.type == "cuda": torch.cuda.empty_cache()

    # ---- 实验6: 三路单层交叉注意力 ----
    model5 = SingleLayerTriModalModel(num_classes=3, channels=ch,
                                       num_heads=heads,
                                       dropout=dropout).to(device)
    r6 = run_experiment("Exp6: 三路单层CA", model5,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp6_trimodal_single"))
    all_results.append(r6)
    del model5
    if device.type == "cuda": torch.cuda.empty_cache()

    # ---- 实验7: 三路层级交叉注意力 (完整模型) ----
    model6 = TriModalHCAFNet(num_classes=3, channels=ch,
                              num_heads=heads, num_ca_layers=layers,
                              dropout=dropout).to(device)
    r7 = run_experiment("Exp7: 三路层级CA(完整)", model6,
                        train_loader, val_loader, test_loader,
                        class_weights, device, args,
                        os.path.join(args.save_dir, "exp7_trimodal_hier"))
    all_results.append(r7)

    # ============================================================
    # 汇总对比表
    # ============================================================
    print(f"\n{'='*80}")
    print(f"{'实验':<25} {'参数量':>10} {'Acc':>8} {'F1':>8} "
          f"{'CN-F1':>8} {'MCI-F1':>8} {'AD-F1':>8}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['name']:<25} {r['params']:>10,} {r['test_acc']:>8.4f} "
              f"{r['test_f1']:>8.4f} {r['cn_f1']:>8.4f} "
              f"{r['mci_f1']:>8.4f} {r['ad_f1']:>8.4f}")
    print("=" * 80)

    with open(os.path.join(args.save_dir, "ablation_summary.json"), "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 消融实验汇总保存到: {args.save_dir}/ablation_summary.json")


if __name__ == "__main__":
    main()
