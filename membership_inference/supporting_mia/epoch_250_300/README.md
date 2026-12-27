# Training-Data Membership Inference in 3D CT Segmentation

**D1 / D1.1 — Three-split proof-of-concept (PoC), 17 November 2026**  
**Status:** Research draft; aggregate figures and numerical analyses supplied. **Not a DP-SGD implementation.**

This repository presents **aggregate findings and analysis methods** from a small-scale study of training-data membership leakage in a lightweight 3D CT segmentation model. It evaluates whether membership inference attacks (MIAs) distinguish training scans from non-training scans and how the signals change between **epochs 250 and 300**.

> **Publication note:** The repository is prepared for review, not automatically cleared for public release. Obtain approval under applicable dataset-use agreements, institutional requirements and third-party code licenses before switching it from private to public. The raw dataset, models and scan-level membership records are **not** included.

## Key results

Each of three **internal splits of the same 102-scan dataset** contained 51 training-member scans, 10 non-member validation scans and 41 non-member MIA-test scans. Scans are not necessarily unique patients. Three models were trained to epoch 300, with 12 checkpoints each (36 in total, **not published**).

| Split | Validation Dice E300 | Loss MIA AUC E250 → E300 | Negative gradient-norm MIA AUC E250 → E300 |
|:--|--:|:--|:--|
| 1 | 0.7648 | 0.762 → 0.789 | 0.916 → 0.994 |
| 2 | 0.7368 | 0.699 → 0.736 | 0.793 → 0.925 |
| 3 | 0.7115 | 0.755 → 0.774 | 0.887 → 0.962 |

Both selected MIA AUC measures increased from epoch 250 to epoch 300 in all three internal splits; their **within-split paired bootstrap confidence intervals for the differences excluded zero**. The change in non-member test Dice over those 50 epochs was **+0.0098**, **+0.0043**, and **+0.0098** respectively. These are exploratory comparisons, not prospective privacy-optimal selections.

### What happened to early stopping?

The predefined checkpoint-selection rule monitored the 10-scan **validation Dice** every 25 epochs with `min_delta = 0.005` and `patience_checks = 3`. **It did not trigger in any split**, selecting epoch 300 each time. All runs were trained to epoch 300 and the rule was assessed retrospectively from the saved checkpoints.

This **does not demonstrate that early stopping mitigated privacy risk**. It shows that this utility-based rule did not select an earlier model despite increasing MIA distinguishability in the evaluated comparisons. An E250 model was a *post-hoc exploratory alternative*, not the model selected by the predefined rule.

The negative-gradient-norm attack is **white-box and label-aware**; these AUC values must not be generalized to ordinary black-box attackers. The experiments do not audit the official pretrained TotalSegmentator model. No DP-SGD training or formal `(ε, δ)` guarantee was performed.

## Figures

| Validation utility | Loss-based membership inference |
|:--:|:--:|
| ![Validation Dice across 12 checkpoints per split](figures/01_validation_dice.png) | ![Loss MIA AUC at E250 versus E300](figures/02_loss_mia_auc.png) |
| **Negative gradient-norm MIA** | **Exploratory privacy–utility relationship** |
| ![Gradient norm MIA AUC](figures/03_gradient_norm_mia_auc.png) | ![Test Dice versus gradient-norm AUC](figures/04_privacy_utility.png) |

All charts use aggregate study values rather than patient images or per-scan scores.

## Repository contents

```text
analysis/
  paired_bootstrap.py       # Private-input paired bootstrap: E300 minus E250
  validate_checkpoints.py   # Private-input GPU validation & stopping-rule check
  make_figures.py           # Public-input plots, runnable on this repository
  check_public_results.py  # Cross-check the public aggregate CSV tables
  README.md                 # Reproducibility notes and access requirements
results/
  D1_results_250_300.csv
  D1_validation_all_checkpoints.csv
  D1_paired_bootstrap_250_300.csv
  D1_epoch300_all_attack_auc.csv
  early_stopping_summary.csv
  README.md                 # Column definitions and provenance
figures/
  01_validation_dice.png
  02_loss_mia_auc.png
  03_gradient_norm_mia_auc.png
  04_privacy_utility.png
docs/
  D1_Findings.md            # Full English research draft
  PUBLICATION_CHECKLIST.md # Checks before any public release
  DATA_AVAILABILITY.md     # Why individual-level artifacts are withheld
  UPLOAD_GUIDE_中文.md      # Practical GitHub upload steps
README.md
.gitignore
requirements.txt
LICENSE_NOTICE.md
```

## Using the public summary package (no original medical data required)

With Python and its basic plotting dependencies installed:

```bash
python -m pip install -r requirements.txt
python analysis/check_public_results.py
python analysis/make_figures.py --out-dir reproduced_figures
```

These scripts check the published aggregate CSVs and regenerate figures from them; they **do not** independently recompute the original model outputs.

**Private-source reanalysis:** `analysis/paired_bootstrap.py` reads private per-scan MIA scores and archived logs. `analysis/validate_checkpoints.py` requires private CT arrays, split protocols, the original third-party segmentation helper code, saved model weights, and a GPU. Those inputs are intentionally absent. See [analysis documentation](analysis/README.md).

## Research report and data dictionary

- [Complete findings and limitations](docs/D1_Findings.md)
- [Result column definitions and provenance](results/README.md)
- [Data availability and restrictions](docs/DATA_AVAILABILITY.md)
- [Publication checklist](docs/PUBLICATION_CHECKLIST.md)
- [License/reuse status](LICENSE_NOTICE.md)

## Important limitations

- The three splits are partitions of the **same** 102 CT scans, not three external independent datasets. Split 1 had earlier diagnostic use of non-member data; its later MIA test subset is not fully untouched.
- The Epoch 250 versus Epoch 300 attack comparison was explored using the observed data; the paired bootstrap intervals are not corrected for multiple comparisons or post-hoc model choice.
- Gradient-norm MIA assumes parameter and ground-truth label access. Membership AUC is not a direct probability of real-world harm.
- The light 3D PoC is **not** the official pretrained TotalSegmentator model. Results should not be transferred to clinical deployment without new evidence.
- DP-SGD was **not** run. No privacy budget, epsilon or delta is claimed.
- The included summaries were transcribed from recorded terminal outputs and prior experiment summaries; the original restricted HPC records have **not** been independently re-accessed by this public package. Source values require final owner-side verification before public release.

## Provenance and credits

The training/attack workflow used an existing research segmentation framework associated with Hannah; its original code is **not** redistributed here. The two included analysis scripts are subsequent **reconstructions** of the executed inline analyses, not verbatim archives of historical `.py` source files. Before public release, check the original project's authorship, usage permissions and applicable citations.
