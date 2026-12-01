# TriModalHCAFNet

Official research code accompanying the manuscript **Multimodal Alzheimer’s Disease Stage Classification Based on a Hierarchical Cross-Attention Fusion Network**.

This repository contains the TriModalHCAFNet implementation, training and evaluation utilities, ablation experiments, controlled baseline comparisons, plotting scripts, and compact result summaries used in the study.

## Data and privacy notice

ADNI imaging data are **not included**. They must be obtained through the official ADNI data-use procedure and used according to its terms. No subject-level imaging files, personal identifiers, trained checkpoints, private credentials, or local machine paths are distributed here.

The three input streams are GM and WM probability maps derived from structural MRI and FDG-PET. Thus, the implementation uses three image representations from two acquisition modalities.

## Repository layout

```text
src/             Model, dataset, training, evaluation, ablation, and baseline code
tools/           Bootstrap confidence intervals and metric verification
figures/         Reproducible plotting scripts and selected derived figures
results/         Compact aggregate metrics and fixed-split summaries
third_party/     Third-party baseline implementations and source notices
data/            Placeholder for locally prepared ADNI data; intentionally empty
docs/            Additional reproduction notes
```

## Environment

Python 3.10 or 3.11 is recommended. Install dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Training the 3D models requires a CUDA-capable GPU. Small differences may arise from PyTorch, CUDA, hardware, and random-seed versions.

## Expected data layout

Prepare the ADNI-derived data locally and pass its location through `--data_root` or `--data`:

```text
DATA_ROOT/
├── ADNI1/{CN,MCI,AD}/
├── ADNI2/{CN,MCI,AD}/
├── ADNI3/{CN,MCI,AD}/
├── labels.json
└── split.json
```

Each subject entry should provide the preprocessed GM, WM, and PET tensors expected by `src/dataset.py`. The raw data and subject-level files remain outside this repository.

## Main experiments

From the repository root:

```bash
export DATA_ROOT=/path/to/your/prepared_ADNI_data
export PYTHONPATH=src

python src/prepare_data.py --data_root "$DATA_ROOT"
python src/train.py --data_root "$DATA_ROOT" --seed 42
python src/eval_three_class.py --data "$DATA_ROOT" --ckpt /path/to/best_model.pth
python src/ablation.py --data_root "$DATA_ROOT"
```

The main experiment uses a fixed subject-level split and seed 42. The three-class result is evaluated on 144 held-out subjects after model selection on the training/validation data.

## Supplementary binary analyses and baselines

The binary experiments retain only the relevant classes from the fixed split and evaluate CN vs AD, CN vs MCI, and AD vs MCI:

```bash
python src/prepare_binary_splits.py \
  --data_root "$DATA_ROOT" \
  --output_root /path/to/binary_splits

python src/eval_binary_tasks.py \
  --data "$DATA_ROOT" \
  --ckpt /path/to/best_model.pth
```

Controlled baseline scripts are provided in `src/run_same_data_baselines.py`, `src/run_binary_fair_comparison.py`, `src/run_multimodal_recent_comparison.py`, and `src/run_recent_binary_comparison.py`. These scripts use image inputs only; no age, sex, cognitive scores, genetic variables, or other clinical variables are used.

DiaMond and TransMF-AD adaptations are included for controlled comparison. They should be described as adaptations evaluated on the present data split, not as the original papers’ reported results. Retain the corresponding notices and licenses in `third_party/` when redistributing the repository.

## Results and figures

The `results/` directory contains aggregate metrics and compact summaries used to check the manuscript tables. It does not contain subject-level predictions or checkpoints. For example:

```bash
python tools/bootstrap_threeclass_ci.py \
  /path/to/three_class_predictions.npz \
  --output results/three_class_bootstrap_ci.json
```

## Reproducibility limitations

The study uses one fixed subject-level split and one primary random seed. Exact numerical reproduction requires the same prepared data, preprocessing, software environment, and hardware settings. This repository makes the implementation and evaluation protocol inspectable; it does not redistribute restricted ADNI data.

## Citation and licensing

Please cite the associated manuscript once its bibliographic information is available. No separate reuse license is asserted for the authors’ code in this review package. Third-party components remain subject to their original licenses and notices in `third_party/`. Before public redistribution beyond peer review, the authors should select and add an explicit license for the original code.
