# Reproduction checklist

1. Obtain ADNI access and prepare the image-derived inputs locally.
2. Confirm that subjects are split at the subject level, not at the slice level.
3. Generate the fixed split with `src/prepare_data.py` and use seed 42.
4. Train TriModalHCAFNet and select the checkpoint using the validation criterion.
5. Evaluate once on the held-out test set.
6. Run the binary and baseline scripts only after the corresponding split and label files are available.

The published results are based on a fixed split and a single primary seed. They should not be interpreted as estimates across all possible data splits.
