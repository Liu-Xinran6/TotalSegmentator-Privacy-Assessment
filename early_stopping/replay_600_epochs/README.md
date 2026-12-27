# D1 — Extended training and early stopping

**Status:** aggregate results verified; exploratory proof-of-concept; team review before merge.
This directory supplements the original 300-epoch work and does not replace Hannah's experiments.

## Research question
Does training beyond 300 epochs increase membership distinguishability, and can a validation-only early-stopping rule reduce it without excessive segmentation utility loss?

Three 600-epoch runs were trained from scratch using the same underlying 102-scan dataset with three overlapping splits. Each split contains 51 training members, 10 validation scans and 41 held-out MIA non-members. Checkpoints occur every 25 epochs. The validation rule accepts an improvement strictly greater than 0.005 and triggers after three consecutive failed checks; the last accepted checkpoint is selected. All runs actually reached 600 epochs; the rule is replayed retrospectively, not an online stop. The 300- and 600-epoch runs have different learning-rate horizons.

## Main result
Selected epochs: **450 / 350 / 275**; simulated stop triggers: **525 / 425 / 350**.
Compared with epoch 600, selected models show lower loss and negative-gradient-norm MIA AUC in all three splits. Test Dice decreases as well, with variable magnitude. All six individual paired AUC intervals exclude zero; this is conditional, unadjusted, exploratory evidence.

![Four paired outcomes](figures/03_early_stopping_paired_effects.png)

See [Findings](docs/D1_Extended_Training_Findings.md) for full results, [PIA update](docs/PIA_update.md) for risk and mitigation, and [DP-SGD proposal](docs/DP_SGD_next_experiment.md) for the next stage (not executed).

## Reproduce the aggregate analysis

```
python -m pip install -r requirements.txt
python analysis/summarize_and_plot.py
```

The script independently replays the stopping rule and verifies row counts, unique keys, numeric ranges, AUC consistency between aggregate and paired files, and comparison epochs. It regenerates all five derived CSVs and six figures (PNG and SVG). It does not retrain models or recalculate bootstrap intervals from private data.

`source/` preserves the 15 submitted export files byte-for-byte, including the original validation and bootstrap scripts. Those scripts require authorized HPC access to model code, checkpoints, protocols and labeled scan scores. Those private inputs are not included. `results/` and `figures/` are derived entirely from the supplied aggregates.
The submitted ZIP SHA256 was `7881dacb7f5fd164623fbcf007179f53c92b6a70dad3a701e1d7fd5a8ca0536e` (matches the reported HPC checksum).
`MANIFEST_SHA256.txt` covers the packaged files at export time; use `sha256sum -c MANIFEST_SHA256.txt` before regeneration. Figure bytes may differ on regeneration across software versions.

## Sharing
Place this directory under a new `D1_extended_training/` folder on the existing team branch, preserving earlier experiments. Do not merge without team review. No scan identifiers, CT data, model weights, private protocols, per-scan scores or raw HPC logs are included. Aggregate output is not a formal privacy guarantee. Confirm team authorization and code/data sharing policy before committing, even in a private repository. Original code remains subject to its existing ownership/licensing; no new license is granted here.
