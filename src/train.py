#!/usr/bin/env python3
"""TriModal-HCAFNet 训练脚本 (支持AMP混合精度训练)

三模态层级交叉注意力: 灰质(GM) + 白质(WM) + PET
"""
import os
import sys
import json
import time
import random
import argparse
import copy
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.cuda.amp import GradScaler, autocast
except ImportError:
    from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dataset import get_dataloaders
from model import TriModalHCAFNet


# ============================================================
# 配置
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="TriModal-HCAFNet 训练脚本")

    # 数据路径
    p.add_argument("--data_root", type=str, required=True,
                   help="数据根目录 (含ADNI1/2/3子目录)")
    p.add_argument("--split_path", type=str, default=None)
    p.add_argument("--label_path", type=str, default=None)
    p.add_argument("--save_dir", type=str, default="./checkpoints/TriModalHCAFNet")

    # 模型参数
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_ca_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--norm", choices=["batch", "group"], default="batch")
    p.add_argument("--pretrained", type=str, default=None,
                   help="预训练检查点；自动跳过尺寸不匹配的分类头")

    # 训练参数
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--ordinal_weight", type=float, default=0.0,
                   help="CN-MCI-AD有序软标签损失权重，0表示关闭")
    p.add_argument("--ordinal_temperature", type=float, default=0.75)
    p.add_argument("--supcon_weight", type=float, default=0.0,
                   help="监督式对比损失权重，0表示关闭")
    p.add_argument("--supcon_temperature", type=float, default=0.1)
    p.add_argument("--no_class_weights", action="store_true",
                   help="交叉熵不使用类别权重（类别接近平衡时可改善特异度）")
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--mixup_alpha", type=float, default=0.0,
                   help="Mixup alpha (0=disabled)")
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ema_decay", type=float, default=0.0,
                   help="参数EMA衰减率，0表示关闭；建议0.995")
    p.add_argument("--freeze_backbone_epochs", type=int, default=0,
                   help="前N轮只训练新分类头，之后解冻编码器和HCAFM")
    p.add_argument("--backbone_lr_scale", type=float, default=1.0,
                   help="预训练骨干相对分类头的学习率比例")
    p.add_argument("--augmentation_mode", choices=["basic", "robust"],
                   default="basic")
    p.add_argument("--modality_attenuation_prob", type=float, default=0.0)
    p.add_argument("--selection_metric", choices=["composite", "val_loss"],
                   default="composite")
    p.add_argument("--max_train_val_gap", type=float, default=0.0,
                   help="保存模型允许的最大Acc差距；0表示不限制")

    # 设备
    p.add_argument("--device", type=str, default=None, help="cpu/cuda/auto")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--skip_test", action="store_true",
                   help="只训练/验证并保存最佳模型，不访问测试集")

    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str):
    if device_str and device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ordinal_soft_target_loss(logits, labels, temperature=0.75):
    """Distance-aware targets for ordered CN(0)-MCI(1)-AD(2)."""
    classes = torch.arange(logits.size(1), device=logits.device)[None, :]
    distance = (classes - labels[:, None]).abs().float()
    targets = torch.softmax(-distance / temperature, dim=1)
    return -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def supervised_contrastive_loss(features, labels, temperature=0.1):
    """Single-view supervised contrastive loss; anchors without positives are ignored."""
    z = F.normalize(features, dim=1)
    logits = z @ z.T / temperature
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = labels[:, None].eq(labels[None, :]) & ~eye
    logits = logits.masked_fill(eye, -1e9)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    count = positive.sum(dim=1)
    valid = count > 0
    if not valid.any():
        return features.sum() * 0.0
    return -(log_prob[valid] * positive[valid]).sum(dim=1).div(count[valid]).mean()


class ModelEMA:
    """模型参数指数滑动平均；验证和最佳检查点使用平滑后的模型。"""
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        # 训练早期快速跟随在线模型，随后平滑过渡到目标衰减率。
        # 避免从随机初始化开始使用0.995导致EMA数个epoch几乎不学习。
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        source = model.state_dict()
        for name, value in self.module.state_dict().items():
            new = source[name].detach()
            if value.is_floating_point():
                value.mul_(decay).add_(new, alpha=1.0 - decay)
            else:
                value.copy_(new)


def resolve_data_paths(args):
    """Validate data paths supplied on the command line."""
    if not os.path.exists(args.data_root):
        raise FileNotFoundError(f"数据目录不存在: {args.data_root}")

    if args.split_path is None:
        args.split_path = os.path.join(args.data_root, "split.json")
    if args.label_path is None:
        args.label_path = os.path.join(args.data_root, "labels.json")


# ============================================================
# 学习率 warmup + cosine scheduler
# ============================================================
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


# ============================================================
# 评估函数
# ============================================================
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for gm, wm, pet, labels in loader:
        gm = gm.to(device, non_blocking=True)
        wm = wm.to(device, non_blocking=True)
        pet = pet.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(gm, wm, pet)
        loss = criterion(outputs, labels)
        total_loss += loss.item()

        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        del gm, wm, pet, labels, outputs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, acc, f1, cm, all_preds, all_labels


# ============================================================
# 训练主循环
# ============================================================
def train(args):
    if args.supcon_weight > 0 and args.mixup_alpha > 0:
        raise ValueError("监督式对比损失暂不与mixup同时使用")
    if args.ordinal_weight > 0 and args.num_classes != 3:
        raise ValueError("有序损失仅适用于CN/MCI/AD三分类")
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    resolve_data_paths(args)
    os.makedirs(args.save_dir, exist_ok=True)

    # 保存配置
    config = vars(args)
    config["device"] = str(device)
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # ---- 数据 ----
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        args.data_root, args.split_path, args.label_path, args.batch_size,
        augmentation_mode=args.augmentation_mode,
        modality_attenuation_prob=args.modality_attenuation_prob,
        num_workers=args.num_workers
    )
    print(f"\n数据集: 训练{len(train_loader.dataset)} "
          f"验证{len(val_loader.dataset)} "
          f"测试{len(test_loader.dataset)}")
    print(f"类别权重: {class_weights.tolist()}")

    # ---- 模型 ----
    model_kwargs = dict(
        num_classes=args.num_classes, channels=args.channels,
        num_heads=args.num_heads, num_ca_layers=args.num_ca_layers,
        dropout=args.dropout)
    model = TriModalHCAFNet(norm=args.norm, **model_kwargs).to(device)

    if args.pretrained:
        if not os.path.isfile(args.pretrained):
            raise FileNotFoundError(f"预训练检查点不存在: {args.pretrained}")
        checkpoint = torch.load(args.pretrained, map_location="cpu",
                                weights_only=False)
        source = checkpoint.get("model_state", checkpoint)
        target = model.state_dict()
        compatible = {k: v for k, v in source.items()
                      if k in target and target[k].shape == v.shape}
        skipped = sorted(k for k in source if k not in compatible)
        target.update(compatible)
        model.load_state_dict(target)
        print(f"预训练权重: 加载{len(compatible)}项，跳过{len(skipped)}项")
        if skipped:
            print(f"跳过项: {skipped}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # ---- 损失 / 优化器 / 调度器 ----
    loss_weights = None if args.no_class_weights else class_weights.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=loss_weights,
        label_smoothing=args.label_smoothing
    )
    print(f"损失类别权重: {'关闭' if args.no_class_weights else class_weights.tolist()}")
    backbone = [p for n, p in model.named_parameters()
                if not n.startswith("classifier.")]
    head = list(model.classifier.parameters())
    if args.freeze_backbone_epochs > 0:
        for p in backbone:
            p.requires_grad_(False)
    optimizer = AdamW([
        {"params": backbone, "lr": args.lr * args.backbone_lr_scale},
        {"params": head, "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs, eta_min=1e-6
    )
    scaler = GradScaler(enabled=(device.type == "cuda"))
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    print(f"EMA: {'开启 decay='+str(args.ema_decay) if ema else '关闭'}")

    # ---- 训练记录 ----
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_f1": [], "val_f1": [],
        "lr": []
    }
    best_score = float("inf") if args.selection_metric == "val_loss" else 0.0
    patience_count = 0

    print(f"\n{'='*70}")
    print(f"开始训练 | epochs={args.epochs} | batch_size={args.batch_size} | "
          f"lr={args.lr} | warmup={args.warmup_epochs}")
    print(f"{'='*70}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        if epoch == args.freeze_backbone_epochs + 1 and args.freeze_backbone_epochs > 0:
            for p in backbone:
                p.requires_grad_(True)
            print(f"\n🔓 Epoch {epoch}: 解冻编码器与HCAFM，骨干LR比例="
                  f"{args.backbone_lr_scale}")

        # ---- 训练阶段 ----
        model.train()
        if epoch <= args.freeze_backbone_epochs:
            model.encoder_gm.eval(); model.encoder_wm.eval(); model.encoder_pet.eval()
            model.struct_hcafm.eval(); model.func_hcafm.eval()
        train_loss = 0.0
        train_preds, train_labels_list = [], []
        optimizer.zero_grad()

        for batch_idx, (gm, wm, pet, labels) in enumerate(train_loader):
            gm = gm.to(device, non_blocking=True)
            wm = wm.to(device, non_blocking=True)
            pet = pet.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if args.mixup_alpha > 0:
                lam = np.random.beta(args.mixup_alpha, args.mixup_alpha)
                idx = torch.randperm(gm.size(0), device=device)
                gm = lam * gm + (1 - lam) * gm[idx]
                wm = lam * wm + (1 - lam) * wm[idx]
                pet = lam * pet + (1 - lam) * pet[idx]
                labels_a, labels_b = labels, labels[idx]

            with autocast(enabled=(device.type == "cuda")):
                contrastive_features = None
                if args.supcon_weight > 0:
                    if not hasattr(model, "forward_features"):
                        raise RuntimeError("当前模型变体不支持--supcon_weight")
                    contrastive_features = model.forward_features(gm, wm, pet)
                    model_output = model.classifier(contrastive_features)
                else:
                    model_output = model(gm, wm, pet)
                outputs = model_output
                if args.mixup_alpha > 0:
                    loss = (lam * criterion(outputs, labels_a)
                            + (1 - lam) * criterion(outputs, labels_b))
                else:
                    loss = criterion(outputs, labels)
                    if args.ordinal_weight > 0:
                        loss = loss + args.ordinal_weight * ordinal_soft_target_loss(
                            outputs, labels, args.ordinal_temperature)
                    if args.supcon_weight > 0:
                        loss = loss + args.supcon_weight * supervised_contrastive_loss(
                            contrastive_features, labels, args.supcon_temperature)
                loss = loss / args.grad_accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % args.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if ema is not None:
                    ema.update(model)

            train_loss += loss.item() * args.grad_accum_steps
            train_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            if args.mixup_alpha > 0:
                train_labels_list.extend(labels_a.cpu().numpy())
            else:
                train_labels_list.extend(labels.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                      f"loss={loss.item() * args.grad_accum_steps:.4f}")

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels_list, train_preds)
        train_f1 = f1_score(train_labels_list, train_preds, average="macro")

        # ---- 验证阶段 ----
        eval_model = ema.module if ema is not None else model
        val_loss, val_acc, val_f1, val_cm, _, _ = evaluate(
            eval_model, val_loader, criterion, device
        )

        current_lr = scheduler.get_lr()[0]
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)
        history["lr"].append(current_lr)

        # 每轮保存 history
        with open(os.path.join(args.save_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

        print(f"\nEpoch [{epoch:03d}/{args.epochs}] "
              f"耗时:{elapsed:.0f}s  LR:{current_lr:.6f}")
        print(f"  训练 | loss:{train_loss:.4f}  acc:{train_acc:.4f}  f1:{train_f1:.4f}")
        print(f"  验证 | loss:{val_loss:.4f}  acc:{val_acc:.4f}  f1:{val_f1:.4f}")

        # ---- 保存最优模型 ----
        composite_score = val_acc + val_f1
        candidate_score = val_loss if args.selection_metric == "val_loss" else composite_score
        gap_ok = (args.max_train_val_gap <= 0 or
                  train_acc - val_acc <= args.max_train_val_gap)
        improved = (candidate_score < best_score if args.selection_metric == "val_loss"
                    else candidate_score > best_score)
        if improved and gap_ok:
            best_score = candidate_score
            patience_count = 0
            torch.save({
                "epoch": epoch,
                "model_state": eval_model.state_dict(),
                "raw_model_state": model.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_f1": val_f1,
                "config": config
            }, os.path.join(args.save_dir, "best_model.pth"))
            print(f"  ✅ 保存最优模型 (acc={val_acc:.4f}, f1={val_f1:.4f})")
        else:
            patience_count += 1
            if improved and not gap_ok:
                print(f"  ⚠️ 未保存：train-val gap={(train_acc-val_acc)*100:.2f}pp "
                      f"> {args.max_train_val_gap*100:.2f}pp")
            print(f"  ⏳ patience {patience_count}/{args.patience}")

        # 每10轮额外保存
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state": eval_model.state_dict(),
                "raw_model_state": model.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_f1": val_f1,
                "config": config
            }, os.path.join(args.save_dir, f"checkpoint_epoch{epoch}.pth"))

        if patience_count >= args.patience:
            print(f"\n早停触发！最优{args.selection_metric}: {best_score:.4f}")
            break

        print("-" * 70)

    if args.skip_test:
        print(f"\n✅ 训练完成（未评估测试集）: {args.save_dir}")
        return

    # ============================================================
    # 测试集评估
    # ============================================================
    print(f"\n{'='*70}")
    print("加载最优模型，在测试集上评估...")

    try:
        ckpt = torch.load(
            os.path.join(args.save_dir, "best_model.pth"),
            map_location=device, weights_only=False
        )
        model.load_state_dict(ckpt["model_state"])
        print(f"最优模型来自 Epoch {ckpt['epoch']}")

        test_loss, test_acc, test_f1, test_cm, all_preds, all_labels = evaluate(
            model, test_loader, criterion, device
        )

        names = ["CN", "AD"] if args.num_classes == 2 else ["CN", "MCI", "AD"]
        report = classification_report(
            all_labels, all_preds,
            target_names=names,
            digits=4
        )

        print(f"\n{'='*70}")
        print(f"测试集结果:")
        print(f"  Accuracy  : {test_acc:.4f}")
        print(f"  F1 (macro): {test_f1:.4f}")
        print(f"\n分类报告:\n{report}")
        print(f"混淆矩阵:\n{test_cm}")

        test_results = {
            "test_acc": float(test_acc),
            "test_f1": float(test_f1),
            "confusion_matrix": test_cm.tolist(),
            "best_epoch": ckpt["epoch"],
            "classification_report": report
        }
        with open(os.path.join(args.save_dir, "test_results.json"), "w") as f:
            json.dump(test_results, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"\n⚠️ 测试评估跳过: {e}")

    print(f"\n✅ 训练完成: {args.save_dir}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
