#!/usr/bin/env python3
"""扫描 数据/data 目录，生成 labels.json 和 split.json

数据结构:
    数据/data/
    ├── ADNI1/{CN,MCI,AD}/subject_*_graymatter.npy (被试ID列表)
    ├── ADNI2/...
    └── ADNI3/...

输出:
    数据/data/labels.json  — {subject_id: label}  0=CN 1=MCI 2=AD
    数据/data/split.json   — {"train": [...], "val": [...], "test": [...]}
"""
import os
import json
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    args = parser.parse_args()
    data_root = args.data_root
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"数据目录不存在: {data_root}")
    label_map = {'CN': 0, 'MCI': 1, 'AD': 2}
    all_subjects = {}

    for phase in ['ADNI1', 'ADNI2', 'ADNI3']:
        for cat in ['CN', 'MCI', 'AD']:
            cat_dir = os.path.join(data_root, phase, cat)
            if not os.path.exists(cat_dir):
                continue

            # 找被试ID文件（命名大小写不统一，用模糊匹配）
            id_files = [
                f for f in os.listdir(cat_dir)
                if 'subject' in f.lower()
                and 'graymatter' in f.lower()
                and f.endswith('.npy')
            ]
            if not id_files:
                print(f"⚠️  {phase}/{cat}: 未找到被试ID文件")
                continue

            ids = np.load(os.path.join(cat_dir, id_files[0]), allow_pickle=True)
            label = label_map[cat]

            count = 0
            for sid in ids:
                sid_str = str(sid)
                if sid_str in all_subjects:
                    continue  # 跳过重复
                all_subjects[sid_str] = label
                count += 1

            print(f"  {phase}/{cat}: {count} 被试")

    # ---- 统计 ----
    label_dist = Counter(all_subjects.values())
    print(f"\n总计: {len(all_subjects)} 唯一被试")
    print(f"类别分布: CN={label_dist[0]}, MCI={label_dist[1]}, AD={label_dist[2]}")

    # ---- 保存 labels.json ----
    labels_path = os.path.join(data_root, "labels.json")
    with open(labels_path, 'w') as f:
        json.dump(all_subjects, f, indent=2)
    print(f"\n✅ labels.json → {labels_path}")

    # ---- 分层划分 70/15/15 ----
    subjects = list(all_subjects.keys())
    labels_list = [all_subjects[s] for s in subjects]

    # 先分出 test (15%)
    train_val, test, _, _ = train_test_split(
        subjects, labels_list, test_size=0.15,
        stratify=labels_list, random_state=42
    )
    # 再从 train_val 分出 val (~17.6% of 85% ≈ 15%)
    train_val_labels = [all_subjects[s] for s in train_val]
    train, val, _, _ = train_test_split(
        train_val, train_val_labels, test_size=0.176,
        stratify=train_val_labels, random_state=42
    )

    split = {'train': sorted(train), 'val': sorted(val), 'test': sorted(test)}

    # 验证划分
    print()
    for name, subset in split.items():
        dist = Counter([all_subjects[s] for s in subset])
        print(f"  {name:5s}: {len(subset):4d}  "
              f"(CN={dist[0]}, MCI={dist[1]}, AD={dist[2]})")

    split_path = os.path.join(data_root, "split.json")
    with open(split_path, 'w') as f:
        json.dump(split, f, indent=2)
    print(f"\n✅ split.json → {split_path}")


if __name__ == "__main__":
    main()
