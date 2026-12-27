# D1 — Membership Leakage in 3D CT Segmentation

**Three-split evidence synthesis · Working draft · 17 November 2026**  
**Scope:** Internal proof-of-concept using a lightweight 3D segmentation model, not the official pretrained TotalSegmentator model.  
**Data sensitivity:** Public-facing aggregate results only. Source CT data, scan identifiers, and per-scan membership scores remain on the restricted HPC storage.

## Executive summary

We investigated training-data membership inference in a lightweight 3D CT segmentation model, then examined whether earlier training checkpoints reduce attack distinguishability while retaining segmentation accuracy. We trained three models, one for each internal split of the same 102-scan dataset, and saved 12 checkpoints per model at 25-epoch intervals up to epoch 300.

**Principal observation.** Across all three splits, moving from epoch 250 to 300 increased both loss-based and negative-gradient-norm membership inference AUC. Paired, within-split bootstrap confidence intervals for these AUC differences excluded zero. The corresponding gains in non-member test Dice were comparatively small in absolute terms, with one split's test-Dice interval including zero.

**Early-stopping outcome.** The predefined utility-based early-stopping rule did not trigger in any split: validation Dice kept improving sufficiently under the chosen rule and 300-epoch horizon. It selected epoch 300 in every case. Therefore, **the efficacy of the predefined early-stopping rule as a privacy mitigation was not demonstrated**. Comparing epochs 250 and 300 is exploratory, not evidence that early stopping actually selected 250.

**Scope limitation.** A4 gradient norm assumes white-box access to model parameters and ground-truth segmentation labels. These results do not establish the same risk level for ordinary black-box model users, do not provide a differential-privacy guarantee, and do not demonstrate leakage from the official pretrained TotalSegmentator model.

## 1. Research questions

1. Can selected membership inference attacks distinguish the scans used for training from scans not used for training?
2. How do segmentation utility and attack distinguishability vary over training checkpoints?
3. Does the predefined early-stopping rule select a checkpoint earlier than epoch 300 and thereby reduce membership inference risk?
4. Is a lower-risk, still-useful earlier checkpoint visible as an **exploratory** alternative?

## 2. Dataset, protocol, and training

- **Dataset:** 102 CT scans with segmentation labels; the count is of scans, not necessarily distinct patients.
- **Within each split:** 51 training members; of 51 non-members, 10 used exclusively for validation/checkpoint choice and 41 used for MIA testing. Thus each MIA evaluation used 92 scans (51 members + 41 held-out non-members).
- **Replicates:** Split 1, Split 2, Split 3 are different partitions of the **same** 102-scan collection; they are internal replication, not external independent datasets.
- **Model:** lightweight 3D segmentation PoC derived from Hannah's research framework; patch size 48; batch size 2; initial feature width 8; light augmentation; 26 iterations per epoch; training seed 0; no DP-SGD.
- **Training:** maximum 300 epochs per split; checkpoints at epochs 25, 50, ..., 300 (12 per split, 36 total). Training and attack code operated in the KU Leuven HPC environment using a CUDA-capable PyTorch setup.
- **Utility:** validation mean per-scan foreground macro Dice at all 12 checkpoints; scan-level member and MIA-test non-member Dice at epochs 250 and 300.
- **Primary displayed attacks:** A1 loss score and A4 negative gradient norm score, reported as membership ROC AUC. Other attack scores are in the associated CSV, but do not universally show the same trend.

### Predefined stopping rule

- Evaluation every 25 epochs on the 10-scan non-member validation set.
- Improvement requirement `min_delta = 0.005` (against the recorded best validation Dice).
- `patience_checks = 3` consecutive checks not clearing the improvement threshold.
- Maximum horizon 300 epochs.
- **Observed:** no trigger; selected epoch 300 in all splits. As all models were trained to 300, this was an **offline application of a stopping/checkpoint-selection rule**, not evidence that a running job actually stopped early.

## 3. Segmentation utility across training

![Validation Dice across all 12 checkpoints](../figures/01_validation_dice.png)

*Figure 1. Validation Dice improves throughout the checkpoint trajectory. These validation scans were reserved for checkpoint selection, not included as MIA test non-members.*

| Split | Validation Dice E250 | Validation Dice E300 | Early-stop selection |
|:--|--:|--:|:--|
| Split 1 | 0.7585 | 0.7648 | E300; no trigger |
| Split 2 | 0.7207 | 0.7368 | E300; no trigger |
| Split 3 | 0.6964 | 0.7115 | E300; no trigger |

## 4. Membership inference results

| Split | Loss AUC E250 | Loss AUC E300 | Negative grad-norm AUC E250 | Negative grad-norm AUC E300 |
|:--|--:|--:|--:|--:|
| Split 1 | 0.762 | 0.789 | 0.916 | 0.994 |
| Split 2 | 0.699 | 0.736 | 0.793 | 0.925 |
| Split 3 | 0.755 | 0.774 | 0.887 | 0.962 |

![A1 loss membership inference AUC](../figures/02_loss_mia_auc.png)

*Figure 2. Loss-based MIA increases from epoch 250 to 300 in each internal split.*

![A4 gradient-norm membership inference AUC](../figures/03_gradient_norm_mia_auc.png)

*Figure 3. The white-box negative-gradient-norm MIA also increases in each split, but requires parameter and true-label access.*

At epoch 300, A1 Loss AUC (95% CI as reported by the attack pipeline) was 0.789 [0.696, 0.879] for Split 1, 0.736 [0.625, 0.834] for Split 2, and 0.774 [0.670, 0.865] for Split 3. Negative-gradient-norm AUC at epoch 300 was 0.994 [0.983, 1.000], 0.925 [0.857, 0.975], and 0.962 [0.921, 0.991], respectively. The corresponding estimated true-positive rates at a 5% false-positive rate were 0.941, 0.510, and 0.843 for the gradient-norm attack. These estimates are sensitive to the finite test population and the threat model.

### Paired bootstrap: epoch 300 minus epoch 250

For AUC, paired stratified bootstrap resampling retained the within-scan epoch pairing and resampled members and non-members separately (3,000 repetitions, seed 20261117). For Dice, the within-scan difference was bootstrapped (5,000 repetitions).

| Split | Loss AUC delta [95% CI] | Negative grad-norm AUC delta [95% CI] | MIA-test non-member Dice delta [95% CI] |
|:--|:--|:--|:--|
| Split 1 | +0.0273 [+0.0096, +0.0502] | +0.0780 [+0.0301, +0.1358] | +0.0098 [+0.0052, +0.0153] |
| Split 2 | +0.0373 [+0.0172, +0.0607] | +0.1315 [+0.0727, +0.1980] | +0.0043 [−0.0002, +0.0090] |
| Split 3 | +0.0191 [+0.0010, +0.0407] | +0.0746 [+0.0320, +0.1210] | +0.0098 [+0.0052, +0.0151] |

The AUC differences are positive in all three within-split bootstrap intervals. This is supportive *within the explored comparison*, not a multiplicity-adjusted or independent external validation. Other attacks did not consistently increase; e.g., A4 momentum cosine AUC in Split 3 fell from 0.588 at epoch 250 to 0.419 at epoch 300.

## 5. Privacy–utility trade-off (exploratory)

| Split | MIA-test non-member Dice E250 | MIA-test non-member Dice E300 | Training member Dice E250 → E300 |
|:--|--:|--:|:--|
| Split 1 | 0.6735 | 0.6833 | 0.7957 → 0.8238 |
| Split 2 | 0.6894 | 0.6937 | 0.7784 → 0.7872 |
| Split 3 | 0.6396 | 0.6494 | 0.7927 → 0.8099 |

![Privacy utility tradeoff](../figures/04_privacy_utility.png)

*Figure 4. Moving from epoch 250 to 300 increases the test Dice and negative-gradient-norm MIA AUC. The arrows describe **observed model alternatives**, not an operationally validated stopping policy.*

An earlier checkpoint may reduce membership distinguishability for the tested attacks, but the utility tolerance has not been formally defined, and epoch 250 was not selected by the predefined early-stopping criterion. Its white-box MIA AUC was also substantially above chance in every split, so earlier stopping alone must not be portrayed as rendering the model private.

## 6. Why early stopping did not trigger

The stopping rule monitored only improvement in **validation Dice**, not the membership inference signal. Checkpoint-to-checkpoint validation changes still met the rule sufficiently often to prevent three consecutive unimproved checks within the 300-epoch horizon. Consequently, no early stop occurred and the selected checkpoint was epoch 300 for all three splits. This does **not** demonstrate an absence of overfitting, nor that the model is safe from membership inference; it shows a mismatch between this utility-based stopping criterion and the privacy-risk trend observed in these tests.

An alternative privacy-aware stopping criterion would require a separately specified development protocol, a justified utility-loss tolerance, a non-leaking privacy-risk proxy, and new held-out evaluation. Choosing epoch 250 in hindsight because its MIA AUC was lower would be post-hoc selection.

## 7. Evidence quality and limitations

1. The three splits reuse the same 102 scans, and may not represent distinct patients; the experiments provide **internal** replication only. The dataset and MIA-test sample sizes are limited.
2. Split 1 previously underwent preliminary diagnostic inspection on all 51 non-member scans, so its later 41 non-members should not be described as a fully untouched blind test set.
3. The gradient-norm attack is **white-box** and requires model parameters and true segmentation labels. Loss-based scoring also depends on knowledge sufficient to evaluate the loss. Attack results must be connected to explicit access assumptions.
4. The epoch-250-versus-300 comparison was exploratory, and multiple attack methods/comparisons were considered. The paired bootstrap intervals do not themselves correct for selection or multiplicity.
5. AUC characterizes distinguishability on the evaluated scans; it does not directly represent the probability of harm to any named patient or an expected deployment attack success rate.
6. The lightweight model and toy-sized preprocessed CT scans are **not** the official pretrained TotalSegmentator model and cannot establish privacy properties of that model or any production deployment.
7. No DP-SGD, formal privacy accounting, epsilon (ε), or delta (δ) has been implemented or measured.

## 8. Status against the research plan

| Work item | Status | Evidence / caveat |
|:--|:--|:--|
| D1 base: membership inference | Completed for the PoC | Three splits, multiple attacks, scan-level scores retained on HPC |
| D1.1: train/save checkpoints | Completed | 3 × 300 epochs, 36 checkpoint files |
| D1.1: epoch versus validation Dice | Completed | 12 validation checkpoints per split |
| D1.1: epoch versus MIA AUC | Partially covered | E250/E300 all splits; more late checkpoints in Split 1 only |
| D1.1: empirical privacy–utility comparison | Exploratory comparison complete | Paired bootstrap; no prospective utility threshold |
| D1.1: prove early-stopping mitigation | **Not demonstrated** | Rule never triggered; E300 selected all splits |
| D1.2: DP-SGD baseline comparison | **Not started** | Non-DP training baselines exist, but no DP-SGD model |
| D1.2: ε, δ guarantee | **Not available** | Must implement DP mechanism and accountant first |

## 9. Suggested PIA interpretation (copy-ready)

> Across three internal splits of a 102-scan CT dataset, loss-based and white-box negative-gradient-norm membership inference showed consistently higher ROC AUC at epoch 300 than at epoch 250. Paired bootstrap estimates supported the within-split increases, whereas the absolute improvements in non-member test Dice were modest. The predefined early-stopping criterion based on validation Dice did not trigger in any split and therefore did not establish a successful privacy mitigation. These findings indicate a possible privacy–utility trade-off in the lightweight research model under the specified attack assumptions, not a differential privacy guarantee or a claim about the official pretrained TotalSegmentator system.


## 10. Public evidence and provenance

The aggregate numeric outcomes have been organized under `results/` and their four descriptive figures under `figures/`. The reproducible private-input analyses for Split 2 and Split 3 were reconstructed as reusable scripts in `analysis/`; the original executed commands were entered inline at the terminal and are not claimed to have existed as these exact `.py` files at the time. The corresponding private study inputs and logs are intentionally withheld.

**Public release status:** Research working draft, based on the recorded terminal outputs and reported Split 1 results. These aggregate values should be checked by the data owner against the original authorized computing environment prior to public release. See `PUBLICATION_CHECKLIST.md` and `DATA_AVAILABILITY.md`. This report should not be interpreted as evidence of independent patient-level verification.
