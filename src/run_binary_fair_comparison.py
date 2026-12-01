#!/usr/bin/env python3
"""Run binary, same-data comparisons for the manuscript.

This script evaluates five rows under the manuscript's fixed binary splits:

  narazani       two-stream 3-D CNN with late fusion (sMRI/GM + FDG-PET)
  hao            MRI/FDG-PET radiomics-style features + random forest
  daghigh2026    two-stream VGG-like 3-D fusion adaptation
  lu             multi-scale two-stream 3-D CNN adaptation
  diamond        official DiaMond architecture adapted to GM + FDG-PET

Important:
  The paper-specific rows are reimplementations/adaptations for the present
  GM/PET tensor format. They are not claimed to reproduce the original
  papers' preprocessing, cohorts, or published numbers. The final manuscript
  table must use the JSON results produced here, not literature numbers.

All models use the same subject-wise fixed split for each task. WM is not
used by these MRI+PET comparison methods; GM is the structural-MRI input.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party" / "DiaMond" / "src"))
from dataset import ADNIDataset, get_dataloaders  # noqa: E402


TASKS = ("CN_vs_AD", "CN_vs_MCI", "AD_vs_MCI")
MODELS = ("narazani", "hao", "daghigh2026", "lu", "diamond")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Conv3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Branch3D(nn.Module):
    def __init__(self, base: int = 16, multiscale: bool = False):
        super().__init__()
        self.multiscale = multiscale
        self.b1 = Conv3DBlock(1, base)
        self.b2 = Conv3DBlock(base, base * 2)
        self.b3 = Conv3DBlock(base * 2, base * 4)
        self.b4 = Conv3DBlock(base * 4, base * 8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.out_dim = base * 8
        if multiscale:
            self.out_dim = base + base * 2 + base * 4 + base * 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.b1(x)
        x2 = self.b2(x1)
        x3 = self.b3(x2)
        x4 = self.b4(x3)
        if self.multiscale:
            feats = [self.pool(z).flatten(1) for z in (x1, x2, x3, x4)]
            return torch.cat(feats, dim=1)
        return self.pool(x4).flatten(1)


class TwoStreamCNN(nn.Module):
    """MRI/GM + PET two-stream network with paper-inspired fusion."""
    def __init__(self, mode: str):
        super().__init__()
        multiscale = mode == "lu"
        base = 8 if mode == "daghigh2026" else 12
        self.gm_branch = Branch3D(base=base, multiscale=multiscale)
        self.pet_branch = Branch3D(base=base, multiscale=multiscale)
        d = self.gm_branch.out_dim
        self.mode = mode
        self.gm_head = nn.Linear(d, 2)
        self.pet_head = nn.Linear(d, 2)
        self.fusion = nn.Sequential(
            nn.Linear(d * 2, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, gm: torch.Tensor, wm: torch.Tensor,
                pet: torch.Tensor) -> torch.Tensor:
        del wm
        gm = F.interpolate(gm, size=(96, 96, 96), mode="trilinear", align_corners=False)
        pet = F.interpolate(pet, size=(96, 96, 96), mode="trilinear", align_corners=False)
        fg = self.gm_branch(gm)
        fp = self.pet_branch(pet)
        if self.mode == "narazani":
            # Late fusion: average the two modality-specific logits.
            return 0.5 * (self.gm_head(fg) + self.pet_head(fp))
        return self.fusion(torch.cat([fg, fp], dim=1))


class DiaMondAdapter(nn.Module):
    """Official DiaMond body, adapted to GM + FDG-PET and a binary head."""
    def __init__(self):
        super().__init__()
        from DiaMond import DiaMond

        factory = DiaMond()
        kwargs = dict(
            block_size=32, image_size=128, patch_size=8, num_classes=2,
            channels=1, dim=512, depth=4, heads=8, mlp_dim=512, pool="cls",
            dim_head=64, dropout=0.0, emb_dropout=0.0, drophead=0,
            layerdrop=0, amp_enabled=True,
        )
        self.pet_branch, self.gm_branch, self.multi_branch = factory.body_all(
            None, None, **kwargs
        )
        self.head = factory.head(**kwargs)

    def forward(self, gm: torch.Tensor, wm: torch.Tensor,
                pet: torch.Tensor) -> torch.Tensor:
        del wm
        gm = F.interpolate(gm, size=(128, 128, 128), mode="trilinear", align_corners=False)
        pet = F.interpolate(pet, size=(128, 128, 128), mode="trilinear", align_corners=False)
        z_pet = self.pet_branch(pet)
        z_gm = self.gm_branch(gm)
        z_multi = self.multi_branch(pet, gm)
        logits = self.head((z_pet + z_gm + z_multi) / 3.0)
        # The official DiaMond Head intentionally returns one logit when
        # num_classes <= 2 (for BCEWithLogitsLoss). This script uses
        # CrossEntropyLoss, which requires two class logits for labels 0/1.
        if logits.shape[1] == 1:
            logits = torch.cat([-logits, logits], dim=1)
        return logits


def make_loaders(data_root: str, split_path: str, label_path: str,
                 batch_size: int, workers: int):
    return get_dataloaders(
        data_root, split_path, label_path, batch_size=batch_size,
        num_workers=workers,
    )


def make_noaug_loaders(data_root: str, split_path: str, label_path: str,
                       batch_size: int, workers: int):
    """Load fixed splits without stochastic augmentation for radiomics/RF."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    labels = json.loads(Path(label_path).read_text(encoding="utf-8"))
    loaders = []
    for part in ("train", "val", "test"):
        ds = ADNIDataset(data_root, split[part], labels, augment=False)
        loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=False,
                                   num_workers=workers, pin_memory=True))
    return (*loaders, None)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    for gm, wm, pet, y in loader:
        gm, wm, pet = gm.to(device), wm.to(device), pet.to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(gm, wm, pet)
        ys.extend(y.numpy().tolist())
        ps.extend(logits.softmax(1)[:, 1].float().cpu().numpy().tolist())
    return np.asarray(ys, dtype=int), np.asarray(ps, dtype=float)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        acc = accuracy_score(y, (p >= t).astype(int))
        if acc > best_acc or (acc == best_acc and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_acc = float(t), float(acc)
    return best_t


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "threshold": float(threshold),
        "confusion_matrix": cm.tolist(),
        "n": int(len(y)),
    }


def train_deep(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
               test_loader: DataLoader, device: torch.device, args, out: Path) -> dict:
    # Same optimization family for all neural baselines; only architecture differs.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    best_score, stale = -1.0, 0
    best_path = out / "best_model.pth"
    history = []
    model.to(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, yt, yp = [], [], []
        start = time.time()
        for gm, wm, pet, y in train_loader:
            gm, wm, pet, y = gm.to(device), wm.to(device), pet.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                logits = model(gm, wm, pet)
                if logits.ndim != 2 or logits.shape[1] != 2:
                    raise RuntimeError(
                        f"Binary model must return [batch, 2] logits; got {tuple(logits.shape)}"
                    )
                if int(y.min()) < 0 or int(y.max()) >= 2:
                    raise RuntimeError(
                        f"Binary labels must be 0/1; got range {int(y.min())}..{int(y.max())}"
                    )
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            yt.extend(y.cpu().tolist())
            yp.extend(logits.detach().argmax(1).cpu().tolist())
        scheduler.step()
        vy, vp = predict(model, val_loader, device)
        vt = best_threshold(vy, vp)
        vm = metrics(vy, vp, vt)
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "train_acc": float(accuracy_score(yt, yp)),
               "val_acc": vm["acc"], "val_macro_f1": vm["macro_f1"],
               "seconds": time.time() - start}
        history.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        score = vm["acc"] + vm["macro_f1"]
        if score > best_score:
            best_score, stale = score, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch}, best_path)
        else:
            stale += 1
        if stale >= args.patience:
            break
    state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    vy, vp = predict(model, val_loader, device)
    threshold = best_threshold(vy, vp)
    ty, tp = predict(model, test_loader, device)
    result = metrics(ty, tp, threshold)
    result.update({"best_epoch": int(state["epoch"]), "history": history,
                   "parameters": int(sum(p.numel() for p in model.parameters()))})
    return result


def features_from_loader(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Compact, deterministic radiomics-style descriptors for GM and PET."""
    xs, ys = [], []
    for gm, _wm, pet, y in loader:
        volumes = [gm[:, 0], pet[:, 0]]
        batch = []
        for v in volumes:
            v = v.float()
            flat = v.flatten(1)
            # torch.quantile returns [n_quantiles, batch] when dim=1;
            # transpose to [batch, n_quantiles] before concatenation.
            q = torch.quantile(
                flat,
                torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]),
                dim=1,
            ).transpose(0, 1)
            stats = torch.stack([
                flat.mean(1), flat.std(1), flat.abs().mean(1),
                (flat > 0).float().mean(1),
            ], dim=1)
            pooled = F.adaptive_avg_pool3d(v.unsqueeze(1), (4, 4, 4)).flatten(1)
            batch.append(torch.cat([stats, q, pooled], dim=1))
        xs.append(torch.cat(batch, dim=1).numpy())
        ys.extend(y.numpy().tolist())
    return np.concatenate(xs), np.asarray(ys, dtype=int)


def run_rf(train_loader: DataLoader, val_loader: DataLoader,
           test_loader: DataLoader, seed: int) -> dict:
    xtr, ytr = features_from_loader(train_loader)
    xv, yv = features_from_loader(val_loader)
    xt, yt = features_from_loader(test_loader)
    scaler = StandardScaler()
    xtr = scaler.fit_transform(xtr)
    xv, xt = scaler.transform(xv), scaler.transform(xt)
    clf = RandomForestClassifier(
        n_estimators=500, max_features="sqrt", min_samples_leaf=2,
        class_weight="balanced", random_state=seed, n_jobs=-1,
    )
    clf.fit(xtr, ytr)
    pv = clf.predict_proba(xv)[:, 1]
    threshold = best_threshold(yv, pv)
    pt = clf.predict_proba(xt)[:, 1]
    out = metrics(yt, pt, threshold)
    out.update({"parameters": int(sum(t.tree_.node_count for t in clf.estimators_)),
                "n_features": int(xtr.shape[1])})
    return out


def ensure_binary_splits(data_root: Path, binary_root: Path) -> None:
    if all((binary_root / t / "split.json").exists() for t in TASKS):
        return
    from prepare_binary_splits import main as split_main  # noqa: PLC0415
    old = sys.argv
    try:
        sys.argv = ["prepare_binary_splits", "--data_root", str(data_root),
                    "--output_root", str(binary_root)]
        split_main()
    finally:
        sys.argv = old


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--binary_root", default=None)
    p.add_argument("--model", choices=["all", *MODELS], default="all")
    p.add_argument("--task", choices=["all", *TASKS], default="all")
    p.add_argument("--output_dir", default="results/binary_fair_comparison")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required on AutoDL.")
    seed_all(args.seed)
    data_root = Path(args.data_root)
    binary_root = Path(args.binary_root or (data_root.parent / "binary_splits"))
    ensure_binary_splits(data_root, binary_root)
    tasks = TASKS if args.task == "all" else (args.task,)
    models = MODELS if args.model == "all" else (args.model,)
    device = torch.device("cuda")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for task in tasks:
        split_path = binary_root / task / "split.json"
        label_path = binary_root / task / "labels.json"
        for model_name in models:
            seed_all(args.seed)
            print(f"\n===== {task} | {model_name} =====", flush=True)
            bs = 1 if model_name == "diamond" else args.batch_size
            loader_factory = make_noaug_loaders if model_name == "hao" else make_loaders
            train_loader, val_loader, test_loader, _ = loader_factory(
                str(data_root), str(split_path), str(label_path), bs, args.num_workers)
            run_dir = out_root / task / model_name
            run_dir.mkdir(parents=True, exist_ok=True)
            if model_name == "hao":
                result = run_rf(train_loader, val_loader, test_loader, args.seed)
            else:
                model = DiaMondAdapter() if model_name == "diamond" else TwoStreamCNN(model_name)
                result = train_deep(model, train_loader, val_loader, test_loader,
                                    device, args, run_dir)
            result.update({"task": task, "model": model_name, "seed": args.seed,
                           "adaptation": True, "input": "GM + FDG-PET; WM unused"})
            (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            manifest.append(result)
            print(json.dumps({k: result[k] for k in ("task", "model", "acc", "macro_f1", "sensitivity", "specificity", "auc")}, ensure_ascii=False), flush=True)
    (out_root / "all_results.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n完成。汇总文件：{out_root / 'all_results.json'}")


if __name__ == "__main__":
    main()
