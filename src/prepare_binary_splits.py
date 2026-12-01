#!/usr/bin/env python3
"""Derive fixed binary splits from the manuscript's three-class split.

The subject split is never re-randomized. For each task, subjects belonging to
the two requested classes are retained within their original train/val/test
partition and labels are remapped to 0/1.
"""
import argparse
import json
from pathlib import Path


TASKS = {
    "CN_vs_AD": ({"CN": 0, "AD": 1}, {0: "CN", 2: "AD"}),
    "CN_vs_MCI": ({"CN": 0, "MCI": 1}, {0: "CN", 1: "MCI"}),
    "AD_vs_MCI": ({"MCI": 0, "AD": 1}, {1: "MCI", 2: "AD"}),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_root", required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    split = json.loads((data_root / "split.json").read_text(encoding="utf-8"))
    labels = json.loads((data_root / "labels.json").read_text(encoding="utf-8"))

    # labels.json stores the canonical numeric labels: CN=0, MCI=1, AD=2.
    name_to_original = {"CN": 0, "MCI": 1, "AD": 2}
    for task_name, (names, _) in TASKS.items():
        selected = {name_to_original[name]: new for name, new in names.items()}
        task_dir = output_root / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_split = {}
        task_labels = {}
        for partition in ("train", "val", "test"):
            subjects = []
            for subject in split[partition]:
                original = int(labels[subject])
                if original in selected:
                    subjects.append(subject)
                    task_labels[subject] = selected[original]
            task_split[partition] = subjects
        (task_dir / "split.json").write_text(
            json.dumps(task_split, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (task_dir / "labels.json").write_text(
            json.dumps(task_labels, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(task_name, {k: len(v) for k, v in task_split.items()})


if __name__ == "__main__":
    main()
