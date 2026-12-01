#!/usr/bin/env python3
"""Run the WM-only ablation under the same fixed split and training settings."""

import os
import argparse

import torch

from ablation import set_seed, run_experiment
from dataset import get_dataloaders
from model import SingleModalityModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--label_path", default=None)
    parser.add_argument("--save_dir", default="./ablation_results/wm_only")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    args.split_path = args.split_path or os.path.join(args.data_root, "split.json")
    args.label_path = args.label_path or os.path.join(args.data_root, "labels.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        args.data_root, args.split_path, args.label_path, args.batch_size,
        num_workers=args.num_workers
    )
    model = SingleModalityModel(
        num_classes=3, channels=128, modality="wm", dropout=args.dropout
    ).to(device)
    result = run_experiment(
        "Exp-WM: WM单模态", model, train_loader, val_loader, test_loader,
        class_weights, device, args, args.save_dir
    )
    result.update({"seed": args.seed, "input": "WM", "n_test": 144})
    with open(os.path.join(args.save_dir, "wm_only_result.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
