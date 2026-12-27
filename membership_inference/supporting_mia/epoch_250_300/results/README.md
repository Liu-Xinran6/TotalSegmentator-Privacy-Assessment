# Aggregate tables — definitions and provenance

All tables contain **aggregated study outcomes only**, not scan IDs, per-scan attack scores, membership assignments or image data. Values are reported to the precision shown by the saved experiment terminal output; they were **not independently recomputed from private HPC inputs** when assembling this repository.

| File | Description |
|:--|:--|
| `D1_validation_all_checkpoints.csv` | All 12 validation macro-Dice checkpoints for each of three internal splits (36 rows). |
| `D1_results_250_300.csv` | Validation/member/MIA-test non-member Dice and loss/negative gradient-norm MIA AUC at E250 and E300 (6 rows). |
| `D1_epoch300_all_attack_auc.csv` | Six attack AUCs per split at E300 (18 rows). |
| `D1_paired_bootstrap_250_300.csv` | Within-split E300–E250 differences with percentile bootstrap 95% CIs; includes only the Dice components actually reported in the recorded experiments (11 rows). |
| `early_stopping_summary.csv` | Predefined utility-based stopping parameters and selected checkpoint: all three splits selected E300, no trigger. |

## Column definitions

- `validation_mean_dice`: validation-set **mean per-scan foreground macro Dice** (not per-patient), used for early stopping.
- `member_mean_dice`: mean Dice on the scans that participated in training.
- `mia_test_nonmember_mean_dice`: mean Dice on the 41 nonmember scans reserved as the MIA test subset in each split.
- `a1_loss_auc`: ROC AUC from an attack score based on loss, **higher denotes more member-like** after the attack's score transformation.
- `a4_negative_grad_norm_auc`: ROC AUC from the **negative gradient norm** score, requiring **white-box parameters and true labels**.
- `delta_300_minus_250`: E300 minus E250, computed **within the same member/nonmember scans**.
- `bootstrap_95ci_lower` and `bootstrap_95ci_upper`: percentile 95% CI endpoints for paired bootstrap difference.
- `attack` in the all-attacks file records method names in the experimental summary; a method AUC may decline rather than increase.
- `triggered`: `false` means the rule did not meet its patience stopping criterion through E300; it does **not** mean privacy leakage was absent.

## Statistics caveats

The AUC difference intervals resampled the same member and nonmember scans across checkpoints (stratified by membership; 3,000 draws for the reconstructed Split 2/3 routines). Dice differences use 5,000 paired bootstrap draws. Split 1's difference intervals were provided from earlier recorded runs. The comparison was exploratory; confidence intervals are not multiplicity-adjusted. No independent external validation was performed. See `docs/D1_Findings.md`.
