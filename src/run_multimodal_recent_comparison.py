#!/usr/bin/env python3
"""Same-data reimplementation adapters for recent MRI+PET studies.

Models:
  mdlnet2024: MRI/GM and FDG-PET dual-branch multi-fusion adapter inspired by
              Qiu et al., MDL-Net (IEEE TMI, 2024).
  odusami2024: early-fusion 3-D MobileViT-style adapter inspired by Odusami et
               al. (Heliyon, 2024).

The present tensor package contains GM, WM and PET. For strict MRI+PET input
matching, GM is used as the structural-MRI representation and PET is used as
the metabolic representation; WM is deliberately unused. These are transparent
same-data adaptations, not claims of reproducing private official pipelines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import get_dataloaders  # noqa: E402
from run_binary_fair_comparison import (  # noqa: E402
    TASKS,
    ensure_binary_splits,
    seed_all,
)
from run_binary_fair_comparison import train_deep as train_model  # noqa: E402


class Encoder3D(nn.Module):
    def __init__(self, in_ch=1, width=24, out_ch=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(width), nn.GELU(),
            nn.Conv3d(width, width * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(width * 2), nn.GELU(),
            nn.Conv3d(width * 2, out_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(out_ch), nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        self.out_ch = out_ch

    def forward(self, x):
        return self.pool(self.net(x))


class MDLNetAdapter(nn.Module):
    """MRI/PET dual-branch multi-fusion adapter."""
    def __init__(self):
        super().__init__()
        self.mri = Encoder3D(1, 24, 96)
        self.pet = Encoder3D(1, 24, 96)
        self.cross_mri = nn.MultiheadAttention(96, 4, dropout=0.1, batch_first=True)
        self.cross_pet = nn.MultiheadAttention(96, 4, dropout=0.1, batch_first=True)
        self.norm_mri = nn.LayerNorm(96)
        self.norm_pet = nn.LayerNorm(96)
        self.local = nn.Sequential(
            nn.Conv3d(192, 192, 3, padding=1, groups=8, bias=False),
            nn.BatchNorm3d(192), nn.GELU(),
            nn.Conv3d(192, 128, 1, bias=False), nn.BatchNorm3d(128), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 4 * 4 * 4 + 96 * 2, 256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, 2),
        )

    def forward(self, gm, wm, pet):
        del wm
        gm = F.interpolate(gm, size=(96, 96, 96), mode="trilinear", align_corners=False)
        pet = F.interpolate(pet, size=(96, 96, 96), mode="trilinear", align_corners=False)
        fm, fp = self.mri(gm), self.pet(pet)
        tm = fm.flatten(2).transpose(1, 2)
        tp = fp.flatten(2).transpose(1, 2)
        am, _ = self.cross_mri(tm, tp, tp)
        ap, _ = self.cross_pet(tp, tm, tm)
        tm = self.norm_mri(tm + am)
        tp = self.norm_pet(tp + ap)
        fused = self.local(torch.cat([fm, fp], dim=1))
        pooled = torch.cat([fused.flatten(1), tm.mean(1), tp.mean(1)], dim=1)
        return self.head(pooled)


class OdusamiMViTAdapter(nn.Module):
    """MRI/PET early-fusion 3-D MobileViT-style adapter."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(2, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32), nn.GELU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64), nn.GELU(),
            nn.Conv3d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(128), nn.GELU(),
        )
        self.local = nn.Sequential(
            nn.Conv3d(128, 128, 3, padding=1, groups=8, bias=False),
            nn.BatchNorm3d(128), nn.GELU(),
            nn.Conv3d(128, 128, 1, bias=False), nn.BatchNorm3d(128), nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.cls = nn.Parameter(torch.zeros(1, 1, 128))
        self.pos = nn.Parameter(torch.zeros(1, 65, 128))
        self.norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(64, 2))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, gm, wm, pet):
        del wm
        x = torch.cat([gm, pet], dim=1)
        x = F.interpolate(x, size=(96, 96, 96), mode="trilinear", align_corners=False)
        x = self.local(self.stem(x))
        x = F.adaptive_avg_pool3d(x, (4, 4, 4)).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos[:, :x.size(1) + 1]
        x = self.transformer(x)
        return self.head(self.norm(x[:, 0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--binary_root", default=None)
    p.add_argument("--model", choices=["all", "mdlnet2024", "odusami2024"], default="all")
    p.add_argument("--task", choices=["all", *TASKS], default="all")
    p.add_argument("--output_dir", default="results/multimodal_recent_comparison")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("AutoDL必须使用CUDA GPU。")
    seed_all(args.seed)
    data_root = Path(args.data_root)
    binary_root = Path(args.binary_root or (data_root.parent / "binary_splits"))
    ensure_binary_splits(data_root, binary_root)
    tasks = TASKS if args.task == "all" else (args.task,)
    models = ("mdlnet2024", "odusami2024") if args.model == "all" else (args.model,)
    constructors = {"mdlnet2024": MDLNetAdapter, "odusami2024": OdusamiMViTAdapter}
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    device = torch.device("cuda")
    for task in tasks:
        split_path = binary_root / task / "split.json"
        label_path = binary_root / task / "labels.json"
        for model_name in models:
            seed_all(args.seed)
            print(f"\n===== {task} | {model_name} =====", flush=True)
            train_loader, val_loader, test_loader, _ = get_dataloaders(
                str(data_root), str(split_path), str(label_path),
                batch_size=args.batch_size, num_workers=args.num_workers,
            )
            run_dir = out_root / task / model_name
            run_dir.mkdir(parents=True, exist_ok=True)
            result = train_model(constructors[model_name](), train_loader, val_loader,
                                 test_loader, device, args, run_dir)
            result.update({
                "task": task, "model": model_name, "seed": args.seed,
                "adaptation": True,
                "input": "GM as sMRI + FDG-PET; WM and clinical data unused",
            })
            (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            manifest.append(result)
            keys = ("task", "model", "acc", "macro_f1", "sensitivity", "specificity", "auc")
            print(json.dumps({k: result[k] for k in keys}, ensure_ascii=False), flush=True)
    (out_root / "all_results.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n完成。汇总文件：{out_root / 'all_results.json'}")


if __name__ == "__main__":
    main()
