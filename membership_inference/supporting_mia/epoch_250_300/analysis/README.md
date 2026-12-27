# Analysis scripts and reproducibility limits

This directory has **two private-input reconstructed analysis scripts** and **two public-input scripts**. Code is disclosed for transparency; raw CT data, identifiers, per-scan scores, model checkpoints and non-public upstream training/attack code are not distributed.

## Fully executable from this repository

```bash
python -m pip install -r requirements.txt
python analysis/check_public_results.py
python analysis/make_figures.py --out-dir reproduced_figures
```

- `check_public_results.py` cross-checks 12 validation epochs for each split, both Epoch-250/300 rows, Epoch-300 attacks and paired bootstrap deltas/CI directions. It checks **internal consistency only**, not the raw experiment.
- `make_figures.py` redraws four descriptive charts solely from `results/*.csv`. Charts use published aggregates and can be regenerated without private access.

## Private-source verification — not runnable from this repository alone

The following reconstructed `.py` scripts reflect inline calculations used in the HPC terminal on **17 November 2026**. This does **not** mean the exact `.py` files existed when those calculations originally ran.

### Paired bootstrap on private score CSVs

```bash
# On an authorized compute environment with the original research files:
python analysis/paired_bootstrap.py --split 2 --root /path/to/private/experiment --verify
python analysis/paired_bootstrap.py --split 3 --root /path/to/private/experiment --verify
```

Inputs are two-epoch `per_scan_scores.csv` tables with `image_id`, `member`, `dice`, `a1_loss` and `a4_gradnorm`. The identifiers are **consumed locally only**, never printed or included in this repository. Per-split AUC deltas use stratified paired resampling (3,000 reps); Dice deltas use paired resampling (5,000 reps), seed `20261117`. The Split 2 source loop bootstrapped test non-member Dice, while Split 3 also bootstrapped member Dice. The scripts preserve that original difference and test numerical output against the original privately held logs to four decimals.

The **Split 1** paired AUC/Dice values are reported in `results/`, but their original comparison code is **not** represented by these two reconstructed scripts. Do not imply otherwise.

### Validate checkpoints and early-stop selection on private models

```bash
# Requires CUDA-capable PyTorch, private trained model files, labels,
# split protocol and the original model_utils.py, which is NOT in this repo:
python analysis/validate_checkpoints.py --split 2 --root /path/to/private/experiment --verify
python analysis/validate_checkpoints.py --split 3 --root /path/to/private/experiment --verify
```

Takes the private protocol's 10 validation scans at each of 12 epochs, computes mean foreground macro Dice, and re-applies the original strictly greater than threshold (`score > best_score + min_delta`) with `min_delta=0.005`, `patience_checks=3`. The default is **read-only comparison** against private archived CSV and JSON, allowing an absolute Dice tolerance of `1e-4` to accommodate numerical variance. Requires access to the original private project tree and the original research framework with appropriate authorization.

## Access conditions and limitations

The public CSVs and plots are **aggregate-level releases**, not a replacement for restricted data. Do not attempt to recreate missing patient images or membership assignments. Share the original project helper/training code only if its authorship and redistribution license permits it. These scripts are provided for methodological transparency, not as a complete standalone training pipeline. No formal differential privacy mechanism was implemented.
