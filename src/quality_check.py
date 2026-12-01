#!/usr/bin/env python3
"""ADNI 批量 .pth 三模态只读质控：不修改、不删除任何数据。"""
import argparse
import csv
import gc
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch


PHASES = ("ADNI1", "ADNI2", "ADNI3")
CATEGORIES = ("CN", "MCI", "AD")
LABELS = {"CN": 0, "MCI": 1, "AD": 2}
MODALITIES = {
    "gm": ("graymatter.pth", "graymatter"),
    "wm": ("whitematter.pth", "whitematter"),
    "pet": ("pet.pth", "pet"),
}


def subject_file(folder, token):
    files = [f for f in os.listdir(folder)
             if f.lower().endswith(".npy") and "subject" in f.lower()
             and token in f.lower() and not f.startswith("._")
             and not f.startswith(".")]
    return os.path.join(folder, sorted(files)[0]) if files else None


def as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def stats(array):
    x = np.asarray(array, dtype=np.float32).reshape(-1)
    finite = np.isfinite(x)
    good = x[finite]
    nz = good[np.abs(good) > 1e-8]
    base = nz if nz.size else good
    result = {
        "n_voxels": int(x.size), "nan": int(np.isnan(x).sum()),
        "inf": int(np.isinf(x).sum()), "finite_fraction": float(finite.mean()),
        "coverage": float((np.abs(good) > 1e-8).mean()) if good.size else 0.0,
    }
    if base.size:
        result.update(mean=float(base.mean()), std=float(base.std()),
                      min=float(base.min()), max=float(base.max()),
                      p01=float(np.percentile(base, 1)),
                      p50=float(np.percentile(base, 50)),
                      p99=float(np.percentile(base, 99)))
    else:
        result.update(mean=0.0, std=0.0, min=0.0, max=0.0,
                      p01=0.0, p50=0.0, p99=0.0)
    return result


def robust_flags(records):
    """用全数据稳健 z 分数标记统计异常；仅作人工复核候选。"""
    for mod in MODALITIES:
        for metric in ("coverage", "mean", "std", "p99"):
            values = np.asarray([r[f"{mod}_{metric}"] for r in records], dtype=float)
            median = np.median(values)
            mad = np.median(np.abs(values - median))
            scale = 1.4826 * mad
            if scale < 1e-12:
                continue
            z = np.abs(values - median) / scale
            for record, score in zip(records, z):
                record[f"{mod}_{metric}_rz"] = float(score)
                if score > 5.0:
                    record["flags"].append(f"{mod}_{metric}_robust_z={score:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, required=True,
                    help="Path to the locally prepared ADNI-derived data")
    ap.add_argument("--out", default="./qc_pth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    labels = json.load(open(os.path.join(args.data, "labels.json")))
    split = json.load(open(os.path.join(args.data, "split.json")))
    structural_issues = []
    records = []

    split_sets = {k: set(v) for k, v in split.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(split_sets[a] & split_sets[b])
        if overlap:
            structural_issues.append({"type": "split_overlap", "parts": [a, b],
                                      "subjects": overlap})
    all_split = set().union(*split_sets.values())
    missing_in_split = sorted(set(labels) - all_split)
    unknown_in_split = sorted(all_split - set(labels))
    if missing_in_split:
        structural_issues.append({"type": "labels_not_in_split", "subjects": missing_in_split})
    if unknown_in_split:
        structural_issues.append({"type": "split_without_label", "subjects": unknown_in_split})

    for phase in PHASES:
        for category in CATEGORIES:
            folder = os.path.join(args.data, phase, category)
            if not os.path.isdir(folder):
                structural_issues.append({"type": "missing_folder", "path": folder})
                continue
            print(f"\n加载 {phase}/{category}...", flush=True)
            tensors, ids = {}, {}
            failed = False
            for mod, (tensor_name, token) in MODALITIES.items():
                tensor_path = os.path.join(folder, tensor_name)
                id_path = subject_file(folder, token)
                if not os.path.isfile(tensor_path) or not id_path:
                    structural_issues.append({"type": "missing_modality_file",
                                              "group": f"{phase}/{category}", "modality": mod})
                    failed = True
                    continue
                tensors[mod] = as_numpy(torch.load(tensor_path, map_location="cpu",
                                                   weights_only=False))
                ids[mod] = [str(x) for x in np.load(id_path, allow_pickle=True)]
                if len(tensors[mod]) != len(ids[mod]):
                    structural_issues.append({"type": "tensor_id_count_mismatch",
                                              "group": f"{phase}/{category}", "modality": mod,
                                              "tensor_n": len(tensors[mod]), "id_n": len(ids[mod])})
                    failed = True
            if failed or len(tensors) != 3:
                del tensors; gc.collect(); continue
            if not (ids["gm"] == ids["wm"] == ids["pet"]):
                structural_issues.append({"type": "modality_id_order_mismatch",
                                          "group": f"{phase}/{category}"})
                common = sorted(set(ids["gm"]) & set(ids["wm"]) & set(ids["pet"]))
                indices = {m: {sid: i for i, sid in enumerate(ids[m])} for m in ids}
            else:
                common = ids["gm"]
                indices = {m: {sid: i for i, sid in enumerate(common)} for m in ids}

            for n, sid in enumerate(common, 1):
                arrays = {m: np.squeeze(tensors[m][indices[m][sid]]) for m in MODALITIES}
                row = {"subject": sid, "phase": phase, "category": category,
                       "label": labels.get(sid), "flags": []}
                if labels.get(sid) != LABELS[category]:
                    row["flags"].append(f"label_mismatch={labels.get(sid)}")
                shapes = {m: tuple(a.shape) for m, a in arrays.items()}
                if len(set(shapes.values())) != 1:
                    row["flags"].append(f"shape_mismatch={shapes}")
                for mod, array in arrays.items():
                    s = stats(array)
                    for key, value in s.items(): row[f"{mod}_{key}"] = value
                    if s["nan"] or s["inf"]: row["flags"].append(f"{mod}_nonfinite")
                    if s["coverage"] == 0: row["flags"].append(f"{mod}_empty")
                    if s["std"] < 1e-6: row["flags"].append(f"{mod}_constant")
                gm_mask = np.abs(arrays["gm"]) > 1e-8
                wm_mask = np.abs(arrays["wm"]) > 1e-8
                pet_mask = np.abs(arrays["pet"]) > 1e-8
                for name, a, b in (("gm_wm", gm_mask, wm_mask),
                                   ("gm_pet", gm_mask, pet_mask),
                                   ("wm_pet", wm_mask, pet_mask)):
                    union = np.logical_or(a, b).sum()
                    iou = float(np.logical_and(a, b).sum() / union) if union else 0.0
                    row[f"iou_{name}"] = iou
                    if iou < 0.20: row["flags"].append(f"iou_{name}={iou:.3f}")
                records.append(row)
                if n % 25 == 0:
                    print(f"  {n}/{len(common)}", flush=True)
            del tensors
            gc.collect()

    robust_flags(records)
    candidates = [r for r in records if r["flags"]]
    fieldnames = sorted({k for r in records for k in r if k != "flags"}) + ["flags"]
    with open(os.path.join(args.out, "subject_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            item = dict(row); item["flags"] = ";".join(item["flags"]); writer.writerow(item)

    phase_summary = defaultdict(lambda: defaultdict(list))
    for r in records:
        for mod in MODALITIES:
            for metric in ("coverage", "mean", "std"):
                phase_summary[r["phase"]][f"{mod}_{metric}"].append(r[f"{mod}_{metric}"])
    summary = {}
    for phase, metrics in phase_summary.items():
        summary[phase] = {key: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
                          for key, vals in metrics.items()}

    report = {
        "data": args.data, "n_labels": len(labels), "n_scanned": len(records),
        "split_sizes": {k: len(v) for k, v in split.items()},
        "class_counts": dict(Counter(r["category"] for r in records)),
        "structural_issues": structural_issues, "n_candidates": len(candidates),
        "flag_counts": dict(Counter(flag.split("=")[0] for r in candidates for flag in r["flags"])),
        "phase_summary": summary,
        "candidates": [{"subject": r["subject"], "phase": r["phase"],
                        "category": r["category"], "flags": r["flags"]}
                       for r in candidates],
    }
    json.dump(report, open(os.path.join(args.out, "qc_report.json"), "w"),
              indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "candidate_ids.txt"), "w") as f:
        for r in candidates:
            f.write(f"{r['subject']}\t{r['phase']}\t{r['category']}\t"
                    + ";".join(r["flags"]) + "\n")
    print(f"\n质控完成: {len(records)} 人，候选异常 {len(candidates)} 人", flush=True)
    print(f"结构问题: {len(structural_issues)}", flush=True)
    print(f"报告: {args.out}/qc_report.json", flush=True)
    print(f"明细: {args.out}/subject_metrics.csv", flush=True)


if __name__ == "__main__":
    main()
