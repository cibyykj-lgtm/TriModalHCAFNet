#!/usr/bin/env python3
"""论文图表可视化脚本 — 三模态版本"""
import os
import sys
import json
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体支持
plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS",
                                    "Heiti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 14
plt.rcParams["figure.dpi"] = 150

COLORS = ["#2563EB", "#DC2626", "#16A34A", "#9333EA", "#EA580C", "#0891B2"]


def save_fig(fig, path):
    """同时保存 PNG 和 PDF"""
    png = path if path.endswith(".png") else path + ".png"
    pdf = png.replace(".png", ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {png} / {pdf}")


# ============================================================
# 1. 训练曲线
# ============================================================
def plot_training_curves(history_path, save_path):
    """绘制 loss / acc / f1 训练曲线"""
    with open(history_path) as f:
        h = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    ax = axes[0]
    epochs = range(1, len(h["train_loss"]) + 1)
    ax.plot(epochs, h["train_loss"], color=COLORS[0], label="Train")
    ax.plot(epochs, h["val_loss"], color=COLORS[1], label="Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, h["train_acc"], color=COLORS[0], label="Train")
    ax.plot(epochs, h["val_acc"], color=COLORS[1], label="Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # F1
    ax = axes[2]
    ax.plot(epochs, h["train_f1"], color=COLORS[0], label="Train")
    ax.plot(epochs, h["val_f1"], color=COLORS[1], label="Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_title("F1 Score Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_fig(fig, save_path)


# ============================================================
# 2. 混淆矩阵
# ============================================================
def plot_confusion_matrix(results_path, save_path):
    """绘制混淆矩阵热图"""
    with open(results_path) as f:
        r = json.load(f)

    cm = np.array(r["confusion_matrix"])
    labels = ["CN", "MCI", "AD"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (Acc={r.get('test_acc', 0):.4f})")

    for i in range(3):
        for j in range(3):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=16)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_fig(fig, save_path)


# ============================================================
# 3. 消融对比柱状图
# ============================================================
def plot_ablation_comparison(summary_path, save_path):
    """绘制消融实验对比柱状图"""
    with open(summary_path) as f:
        results = json.load(f)

    names = [r["name"].split(":")[-1].strip() for r in results]
    accs = [r["test_acc"] for r in results]
    f1s = [r["test_f1"] for r in results]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(names))
    w = 0.35

    bars1 = ax.bar(x - w / 2, accs, w, label="Accuracy",
                    color=COLORS[0], alpha=0.85)
    bars2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1",
                    color=COLORS[1], alpha=0.85)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, rotation=15, ha='right')
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study Comparison")
    ax.legend()
    ax.set_ylim(0, max(max(accs), max(f1s)) + 0.1)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, save_path)


# ============================================================
# 4. 注意力热图（三模态）
# ============================================================
def plot_attention_heatmap(model_path, data_root, split_path, label_path,
                           save_path, num_samples=4):
    """提取注意力权重并绘制空间热图

    三模态模型有两阶段注意力:
      - structural: GM ↔ WM
      - functional: Struct ↔ PET
    """
    import torch
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from model import TriModalHCAFNet
    from dataset import ADNIDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = TriModalHCAFNet(
        num_classes=cfg.get("num_classes", 3),
        channels=cfg.get("channels", 128),
        num_heads=cfg.get("num_heads", 4),
        num_ca_layers=cfg.get("num_ca_layers", 3),
        dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with open(split_path) as f:
        split = json.load(f)
    with open(label_path) as f:
        labels = json.load(f)

    label_names = {0: "CN", 1: "MCI", 2: "AD"}
    test_ids = split.get("test", split.get("train", []))[:num_samples]

    # 用 Dataset 加载数据
    dataset = ADNIDataset(data_root, test_ids, labels, augment=False)

    # 两行: 上=结构注意力(GM图), 下=功能注意力(PET图)
    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    if num_samples == 1:
        axes = axes.reshape(2, 1)

    D_feat, H_feat, W_feat = 6, 7, 6

    for idx, sid in enumerate(test_ids):
        gm, wm, pet, _ = dataset[idx]
        gm_t = gm.unsqueeze(0).to(device)
        wm_t = wm.unsqueeze(0).to(device)
        pet_t = pet.unsqueeze(0).to(device)

        with torch.no_grad():
            attn_maps = model.get_attention_weights(gm_t, wm_t, pet_t)

        gm_np = gm[0].cpu().numpy()
        pet_np = pet[0].cpu().numpy()
        lbl = label_names.get(labels.get(sid, 0), "?")

        # ---- 结构注意力 (GM ↔ WM) ----
        struct_maps = attn_maps["structural"]
        last_key = f"layer{cfg.get('num_ca_layers', 3) - 1}_a2b"
        if last_key in struct_maps and struct_maps[last_key] is not None:
            attn_w = struct_maps[last_key].cpu().numpy()[0]
            spatial = attn_w.mean(axis=0).mean(axis=0)
        else:
            spatial = np.ones(D_feat * H_feat * W_feat) / (D_feat * H_feat * W_feat)

        spatial_map = spatial.reshape(D_feat, H_feat, W_feat)
        from scipy.ndimage import zoom as scipy_zoom
        upsampled = scipy_zoom(spatial_map,
                               (gm_np.shape[0] / D_feat,
                                gm_np.shape[1] / H_feat,
                                gm_np.shape[2] / W_feat))
        mid_axial = upsampled[upsampled.shape[0] // 2, :, :]
        gm_slice = gm_np[gm_np.shape[0] // 2, :, :]

        ax0 = axes[0, idx]
        ax0.imshow(gm_slice, cmap="gray")
        ax0.imshow(mid_axial, cmap="jet", alpha=0.4, interpolation="bilinear")
        ax0.set_title(f"{sid} ({lbl})\nStructural Attn (GM↔WM)")
        ax0.axis("off")

        # ---- 功能注意力 (Struct ↔ PET) ----
        func_maps = attn_maps["functional"]
        last_key = f"layer{cfg.get('num_ca_layers', 3) - 1}_a2b"
        if last_key in func_maps and func_maps[last_key] is not None:
            attn_w = func_maps[last_key].cpu().numpy()[0]
            spatial = attn_w.mean(axis=0).mean(axis=0)
        else:
            spatial = np.ones(D_feat * H_feat * W_feat) / (D_feat * H_feat * W_feat)

        spatial_map = spatial.reshape(D_feat, H_feat, W_feat)
        upsampled = scipy_zoom(spatial_map,
                               (pet_np.shape[0] / D_feat,
                                pet_np.shape[1] / H_feat,
                                pet_np.shape[2] / W_feat))
        mid_axial = upsampled[upsampled.shape[0] // 2, :, :]
        pet_slice = pet_np[pet_np.shape[0] // 2, :, :]

        ax1 = axes[1, idx]
        ax1.imshow(pet_slice, cmap="gray")
        ax1.imshow(mid_axial, cmap="jet", alpha=0.4, interpolation="bilinear")
        ax1.set_title(f"Functional Attn (Struct↔PET)")
        ax1.axis("off")

    fig.suptitle("Hierarchical Cross-Attention Spatial Heatmap", fontsize=16)
    fig.tight_layout()
    save_fig(fig, save_path)


# ============================================================
# 5. 全部生成
# ============================================================
def generate_all(checkpoint_dir, data_root, figures_dir):
    """一键生成所有图表"""
    os.makedirs(figures_dir, exist_ok=True)

    # 训练曲线
    hist = os.path.join(checkpoint_dir, "history.json")
    if os.path.exists(hist):
        print("[1/4] 训练曲线...")
        plot_training_curves(hist, os.path.join(figures_dir, "training_curves"))

    # 混淆矩阵
    res = os.path.join(checkpoint_dir, "test_results.json")
    if os.path.exists(res):
        print("[2/4] 混淆矩阵...")
        plot_confusion_matrix(res, os.path.join(figures_dir, "confusion_matrix"))

    # 消融对比
    abl = os.path.join(checkpoint_dir, "ablation_summary.json")
    if os.path.exists(abl):
        print("[3/4] 消融对比...")
        plot_ablation_comparison(abl,
                                  os.path.join(figures_dir, "ablation_comparison"))

    # 注意力热图
    model_pth = os.path.join(checkpoint_dir, "exp6_trimodal_hier", "best_model.pth")
    split_p = os.path.join(data_root, "split.json")
    label_p = os.path.join(data_root, "labels.json")
    if os.path.exists(model_pth) and os.path.exists(split_p):
        print("[4/4] 注意力热图...")
        plot_attention_heatmap(model_pth, data_root, split_p, label_p,
                                os.path.join(figures_dir, "attention_heatmap"))

    print(f"\n✅ 图表已生成到: {figures_dir}")


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="论文图表生成")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("curves")
    p.add_argument("--history", required=True)
    p.add_argument("--save", default="training_curves")

    p = sub.add_parser("confusion")
    p.add_argument("--results", required=True)
    p.add_argument("--save", default="confusion_matrix")

    p = sub.add_parser("ablation")
    p.add_argument("--summary", required=True)
    p.add_argument("--save", default="ablation_comparison")

    p = sub.add_parser("attention")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--save", default="attention_heatmap")

    p = sub.add_parser("all")
    p.add_argument("--checkpoint_dir", default="./checkpoints")
    p.add_argument("--data_root", required=True)
    p.add_argument("--figures_dir", default="./figures")

    args = parser.parse_args()

    if args.cmd == "curves":
        plot_training_curves(args.history, args.save)
    elif args.cmd == "confusion":
        plot_confusion_matrix(args.results, args.save)
    elif args.cmd == "ablation":
        plot_ablation_comparison(args.summary, args.save)
    elif args.cmd == "attention":
        plot_attention_heatmap(args.model, args.data,
                                os.path.join(args.data, "split.json"),
                                os.path.join(args.data, "labels.json"),
                                args.save, args.samples)
    elif args.cmd == "all":
        generate_all(args.checkpoint_dir, args.data_root, args.figures_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
