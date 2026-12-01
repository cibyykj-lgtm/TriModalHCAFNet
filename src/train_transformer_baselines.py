#!/usr/bin/env python3
"""Train same-split Transformer baselines for Table 6.

Models
------
vit3d
    Classical early-fusion 3D ViT. GM, WM and FDG-PET are concatenated as
    three channels. This is a controlled Transformer baseline, not a claimed
    reproduction of a disease-specific paper.

diamond
    Adapter around the official DiaMond implementation (WACV 2025). The
    original method accepts MRI and FDG-PET. With the paper's processed data,
    GM is used as the structural MRI-derived input and FDG-PET as the second
    input; WM is not supplied. Report this row as an architecture adaptation,
    not as the original paper's published number.

transmf
    Official ADVIT implementation from TransMF-AD (ISBI 2023), adapted to the
    fixed GM+FDG-PET tensors. The released architecture has a two-class head
    and is therefore used only for binary comparisons.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.optim import AdamW

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party" / "DiaMond" / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "TransMF_AD"))
from dataset import get_dataloaders  # noqa: E402


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyFusion3DViT(nn.Module):
    """Standard Transformer encoder over non-overlapping 3D image patches."""
    def __init__(self, num_classes=3, image_size=96, patch_size=16,
                 dim=192, depth=4, heads=6, dropout=0.1):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch = nn.Conv3d(3, dim, kernel_size=patch_size, stride=patch_size)
        token_count = (image_size // patch_size) ** 3
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, token_count + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, gm, wm, pet):
        x = torch.cat([gm, wm, pet], dim=1)
        x = F.interpolate(x, size=(self.image_size,) * 3,
                          mode="trilinear", align_corners=False)
        x = self.patch(x).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        return self.head(self.norm(self.encoder(x)[:, 0]))


class DiaMondAdapter(nn.Module):
    """Official DiaMond architecture adapted to GM + FDG-PET tensors."""
    def __init__(self, num_classes=3):
        super().__init__()
        from DiaMond import DiaMond
        factory = DiaMond()
        kwargs = dict(
            block_size=32, image_size=128, patch_size=8,
            num_classes=num_classes, channels=1, dim=512, depth=4,
            heads=8, mlp_dim=512, pool="cls", dim_head=64,
            dropout=0.0, emb_dropout=0.0, drophead=0,
            layerdrop=0, amp_enabled=True,
        )
        self.pet_branch, self.gm_branch, self.multi_branch = factory.body_all(
            None, None, **kwargs)
        self.head = factory.head(**kwargs)

    def forward(self, gm, wm, pet):
        del wm  # DiaMond is an MRI/PET method; WM is intentionally not used.
        gm = F.interpolate(gm, size=(128, 128, 128), mode="trilinear", align_corners=False)
        pet = F.interpolate(pet, size=(128, 128, 128), mode="trilinear", align_corners=False)
        z_pet = self.pet_branch(pet)
        z_gm = self.gm_branch(gm)
        z_multi = self.multi_branch(pet, gm)
        return self.head((z_pet + z_gm + z_multi) / 3.0)


class TransMFAdapter(nn.Module):
    """Official TransMF-AD ADVIT adapted to GM + FDG-PET.

    The released code expects MRI/PET volumes shaped approximately as
    (128, 128, 79). GM is used as the structural-MRI representation and WM is
    intentionally not supplied, matching the published two-input design.
    """
    def __init__(self):
        super().__init__()
        from models.ADVIT import ADVIT
        self.net = ADVIT()

    def forward(self, gm, wm, pet):
        del wm
        gm = F.interpolate(gm, size=(128, 128, 79), mode="trilinear", align_corners=False)
        pet = F.interpolate(pet, size=(128, 128, 79), mode="trilinear", align_corners=False)
        return self.net(gm, pet)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, labels_all, preds_all, probs_all = [], [], [], []
    for gm, wm, pet, labels in loader:
        gm, wm, pet = gm.to(device), wm.to(device), pet.to(device)
        labels = labels.to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(gm, wm, pet)
            loss = criterion(logits, labels)
        probs = logits.softmax(1)
        losses.append(loss.item())
        labels_all.extend(labels.cpu().tolist())
        preds_all.extend(probs.argmax(1).cpu().tolist())
        probs_all.extend(probs.cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "acc": float(accuracy_score(labels_all, preds_all)),
        "macro_f1": float(f1_score(labels_all, preds_all, average="macro")),
        "labels": np.asarray(labels_all),
        "preds": np.asarray(preds_all),
        "probs": np.asarray(probs_all),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--split_path", default=None,
                   help="Optional task-specific split.json")
    p.add_argument("--label_path", default=None,
                   help="Optional task-specific labels.json")
    p.add_argument("--model", required=True, choices=["vit3d", "diamond", "transmf"])
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--target_names", nargs="+", default=None)
    p.add_argument("--output_dir", default="results/transformer_baselines")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA GPU.")
    defaults = {
        "vit3d": {"epochs": 100, "batch_size": 4, "lr": 3e-4},
        "diamond": {"epochs": 150, "batch_size": 1, "lr": 5e-4},
        "transmf": {"epochs": 100, "batch_size": 2, "lr": 1e-4},
    }[args.model]
    for key in ("epochs", "batch_size", "lr"):
        if getattr(args, key) is None:
            setattr(args, key, defaults[key])

    seed_all(args.seed)
    device = torch.device("cuda")
    split = args.split_path or os.path.join(args.data_root, "split.json")
    labels = args.label_path or os.path.join(args.data_root, "labels.json")
    for required in (split, labels):
        if not os.path.isfile(required):
            raise FileNotFoundError(required)
    train_loader, val_loader, test_loader, weights = get_dataloaders(
        args.data_root, split, labels, batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    if args.num_classes < 2:
        raise ValueError("--num_classes must be at least 2")
    if args.model == "transmf" and args.num_classes != 2:
        raise ValueError("官方 TransMF-AD 发布的 ADVIT 头为二分类，仅用于二分类公平比较")
    if args.model == "vit3d":
        model = EarlyFusion3DViT(num_classes=args.num_classes)
    elif args.model == "diamond":
        model = DiaMondAdapter(num_classes=args.num_classes)
    else:
        model = TransMFAdapter()
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    out = Path(args.output_dir) / args.model
    out.mkdir(parents=True, exist_ok=True)
    best_score, stale, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        train_losses, y_true, y_pred = [], [], []
        for gm, wm, pet, target in train_loader:
            gm, wm, pet, target = gm.to(device), wm.to(device), pet.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                logits = model(gm, wm, pet)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())
            y_true.extend(target.detach().cpu().tolist())
            y_pred.extend(logits.detach().argmax(1).cpu().tolist())
        scheduler.step()
        val = evaluate(model, val_loader, criterion, device)
        score = val["acc"] + val["macro_f1"]
        record = {
            "epoch": epoch, "seconds": time.time() - started,
            "train_loss": float(np.mean(train_losses)),
            "train_acc": float(accuracy_score(y_true, y_pred)),
            "val_loss": val["loss"], "val_acc": val["acc"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if score > best_score:
            best_score, stale = score, 0
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, out / "best_model.pth")
        else:
            stale += 1
        if stale >= args.patience:
            break

    checkpoint = torch.load(out / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test = evaluate(model, test_loader, criterion, device)
    target_names = args.target_names
    if target_names is None:
        target_names = ["CN", "MCI", "AD"] if args.num_classes == 3 else ["class0", "class1"]
    if len(target_names) != args.num_classes:
        raise ValueError("--target_names 数量必须等于 --num_classes")
    report = classification_report(test["labels"], test["preds"],
                                   labels=list(range(args.num_classes)),
                                   target_names=target_names,
                                   output_dict=True, zero_division=0)
    result = {
        "model": args.model,
        "adaptation": (
            "GM+PET official DiaMond architecture" if args.model == "diamond"
            else "GM+PET official TransMF-AD ADVIT architecture" if args.model == "transmf"
            else "GM+WM+PET early-fusion 3D ViT"
        ),
        "num_classes": args.num_classes,
        "target_names": target_names,
        "split_path": str(split),
        "label_path": str(labels),
        "seed": args.seed, "best_epoch": checkpoint["epoch"],
        "n_test": int(len(test["labels"])), "test_acc": test["acc"],
        "test_macro_f1": test["macro_f1"],
        "confusion_matrix": confusion_matrix(test["labels"], test["preds"]).tolist(),
        "classification_report": report,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(out / "test_predictions.npz", y_true=test["labels"],
                        y_pred=test["preds"], y_prob=test["probs"])
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
