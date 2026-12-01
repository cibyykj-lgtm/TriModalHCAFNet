import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter


class ADNIDataset(Dataset):
    """三模态ADNI数据集 — 从批量 .pth 文件加载灰质+白质+PET

    数据组织（不修改原始数据，直接读取）:
        data_root/ADNI{1,2,3}/{CN,MCI,AD}/
            graymatter.pth   → (N, 1, 113, 137, 113) float32
            whitematter.pth  → (N, 1, 113, 137, 113) float32
            pet.pth          → (N, 1, 113, 137, 113) float32
            subject_*_graymatter.npy → 被试ID列表

    返回: (gm, wm, pet, label)
        gm/wm/pet: (1, 113, 137, 113) float32
        label: 标量 LongTensor  (0=CN, 1=MCI, 2=AD)
    """

    MODALITY_FILES = {
        'graymatter': 'graymatter.pth',
        'whitematter': 'whitematter.pth',
        'pet': 'pet.pth',
    }

    def __init__(self, data_root, subjects, labels, augment=False,
                 augmentation_mode="basic", modality_attenuation_prob=0.0):
        self.data_root = data_root
        self.subjects = subjects
        self.labels = labels
        self.augment = augment
        self.augmentation_mode = augmentation_mode
        self.modality_attenuation_prob = modality_attenuation_prob

        # 被试ID → (phase, category, tensor_index)
        self._subject_locations = {}
        # (phase, category, modality) → torch.Tensor  惰性缓存
        self._tensor_cache = {}

        self._build_index()

    # --------------------------------------------------
    # 索引构建（仅扫描目录+读ID文件，不加载大tensor）
    # --------------------------------------------------
    def _build_index(self):
        for phase in ['ADNI1', 'ADNI2', 'ADNI3']:
            for cat in ['CN', 'MCI', 'AD']:
                cat_dir = os.path.join(self.data_root, phase, cat)
                if not os.path.exists(cat_dir):
                    continue

                id_files = [
                    f for f in os.listdir(cat_dir)
                    if 'subject' in f.lower()
                    and 'graymatter' in f.lower()
                    and f.endswith('.npy')
                ]
                if not id_files:
                    continue

                ids = np.load(
                    os.path.join(cat_dir, id_files[0]), allow_pickle=True
                )
                for idx, sid in enumerate(ids):
                    sid_str = str(sid)
                    if sid_str not in self._subject_locations:
                        self._subject_locations[sid_str] = (phase, cat, idx)

    # --------------------------------------------------
    # 惰性加载 .pth 文件
    # --------------------------------------------------
    def _load_tensor(self, phase, category, modality):
        key = (phase, category, modality)
        if key not in self._tensor_cache:
            fpath = os.path.join(
                self.data_root, phase, category,
                self.MODALITY_FILES[modality]
            )
            self._tensor_cache[key] = torch.load(
                fpath, map_location='cpu', weights_only=False
            )
        return self._tensor_cache[key]

    # --------------------------------------------------
    # Dataset 接口
    # --------------------------------------------------
    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        subj = self.subjects[idx]
        label = self.labels[subj]
        phase, cat, tidx = self._subject_locations[subj]

        gm = self._load_tensor(phase, cat, 'graymatter')[tidx, 0].clone()
        wm = self._load_tensor(phase, cat, 'whitematter')[tidx, 0].clone()
        pet = self._load_tensor(phase, cat, 'pet')[tidx, 0].clone()

        if self.augment:
            gm, wm, pet = self._augment(gm, wm, pet)

        # 添加通道维度 (1, D, H, W)
        gm = gm.unsqueeze(0).float()
        wm = wm.unsqueeze(0).float()
        pet = pet.unsqueeze(0).float()

        return gm, wm, pet, torch.LongTensor([label]).squeeze()

    def _augment(self, gm, wm, pet):
        if np.random.random() > 0.5:
            gm = torch.flip(gm, dims=[0])
            wm = torch.flip(wm, dims=[0])
            pet = torch.flip(pet, dims=[0])

        if self.augmentation_mode == "basic" and np.random.random() > 0.5:
            noise_std = np.random.uniform(0.01, 0.02)
            gm = gm + torch.randn_like(gm) * noise_std
            wm = wm + torch.randn_like(wm) * noise_std
            pet = pet + torch.randn_like(pet) * noise_std

        if self.augmentation_mode == "robust":
            volumes = [gm, wm, pet]
            # 各模态独立的轻度扫描强度变化；背景保持为0。
            for i, volume in enumerate(volumes):
                mask = volume.abs() > 1e-7
                scale = float(np.random.uniform(0.90, 1.10))
                noise_std = float(np.random.uniform(0.0, 0.008))
                perturbed = volume * scale
                if noise_std > 0:
                    perturbed = perturbed + torch.randn_like(volume) * noise_std * mask
                volumes[i] = perturbed
            # 不丢弃模态，只随机减弱其强度，训练HCAFM减少单模态依赖。
            if np.random.random() < self.modality_attenuation_prob:
                index = int(np.random.randint(0, 3))
                volumes[index] = volumes[index] * float(np.random.uniform(0.60, 0.90))
            gm, wm, pet = volumes

        return gm, wm, pet


# ============================================================
# DataLoader 工厂函数
# ============================================================
def get_dataloaders(data_root, split_path, label_path, batch_size=4,
                    augmentation_mode="basic", modality_attenuation_prob=0.0,
                    num_workers=0):
    """创建训练/验证/测试 DataLoader

    Args:
        data_root:  数据/data 目录路径
        split_path: split.json 路径
        label_path: labels.json 路径
        batch_size: 批大小
        num_workers: DataLoader 工作进程数

    Returns:
        train_loader, val_loader, test_loader, class_weights
    """
    with open(split_path, 'r') as f:
        split = json.load(f)
    with open(label_path, 'r') as f:
        labels = json.load(f)

    train_dataset = ADNIDataset(
        data_root, split['train'], labels, augment=True,
        augmentation_mode=augmentation_mode,
        modality_attenuation_prob=modality_attenuation_prob)
    val_dataset = ADNIDataset(data_root, split['val'], labels, augment=False)
    test_dataset = ADNIDataset(data_root, split['test'], labels, augment=False)

    # 类别权重（处理不均衡）
    train_labels_list = [labels[s] for s in split['train']]
    class_counts = Counter(train_labels_list)
    total = len(train_labels_list)
    num_classes = max(labels.values()) + 1
    class_weights = torch.FloatTensor([
        total / (num_classes * class_counts[i]) for i in range(num_classes)
    ])
    print(f"类别权重: {class_weights.tolist()}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=False
    )

    return train_loader, val_loader, test_loader, class_weights


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    args = parser.parse_args()
    DATA_ROOT = args.data_root
    SPLIT_PATH = os.path.join(DATA_ROOT, "split.json")
    LABEL_PATH = os.path.join(DATA_ROOT, "labels.json")

    if not os.path.exists(SPLIT_PATH):
        print("⚠️  split.json 不存在，请先运行 prepare_data.py")
        exit(1)

    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        DATA_ROOT, SPLIT_PATH, LABEL_PATH, batch_size=2
    )

    print(f"\n训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(val_loader)}")
    print(f"测试批次数: {len(test_loader)}")

    # 取一个batch验证形状
    gm, wm, pet, label = next(iter(train_loader))
    print(f"\nGM   shape: {gm.shape}")    # 期望: (2, 1, 113, 137, 113)
    print(f"WM   shape: {wm.shape}")    # 期望: (2, 1, 113, 137, 113)
    print(f"PET  shape: {pet.shape}")    # 期望: (2, 1, 113, 137, 113)
    print(f"Label:      {label}")
    print(f"\n✅ Dataset 验证通过！")
