# D1 — Membership leakage under extended training and retrospective early stopping

## Summary
In three overlapping splits of a lightweight medical segmentation proof-of-concept, loss-based and negative-gradient-norm attacks became stronger between epochs 300 and 600 of the same extended run. Validation-only early stopping selected earlier checkpoints with lower AUCs for both attacks. All six individual 95% paired bootstrap AUC difference intervals excluded zero, at the cost of lower non-member Dice. The results support a mitigation hypothesis, not a guarantee of privacy or clinical adequacy.

## Design and methods
The experiments used 102 scans per split: 51 training members, 10 validation scans, and 41 MIA non-members. The uploaded aggregates confirm the MIA group sizes; HPC logs previously reported that IDs matched the protocols and did not overlap validation within each split. Distinct patient identity per scan has not been independently established. The same data underlie all three splits.

The extended runs were trained from scratch for 600 epochs (seed 0, 26 updates/epoch, patch 48, batch 2, initial features 8, light augmentation, SGD initial learning rate 0.01, polynomial decay with exponent 0.9; settings from previously supplied training logs). A separate 300-epoch baseline uses a different learning-rate horizon. The 300-vs-600 comparisons here refer only to the 600-epoch run, not to that earlier baseline.

Validation was measured every 25 epochs using mean per-scan foreground macro Dice. A new accepted best must exceed the previous accepted best by more than 0.005. Three consecutive failures trigger stopping; the accepted best at that point is retained. The rule was replayed after all 600 epochs had completed. It is not a full-trajectory oracle maximum and does not actually save compute in the completed runs.

The planned attack checkpoints were 250, 300, 350, 400, 450, 500, 550 and 600, plus the selected checkpoint and trigger when different from the planned set. Split 1's trigger was added as a supplementary checkpoint before attack evaluation; Split 2 and 3 extended protocols were prepared before their runs, after the Split 1 extension. This is an exploratory analysis on an already studied dataset, not independent prospective confirmation.

Six score types were evaluated on 51 members and 41 non-members at nine checkpoints per split: negative loss; confidence; negative entropy; perturbation stability; momentum cosine; and negative gradient norm. Loss requires predictions and labels; gradient norm requires differentiable model access and labels but no optimizer state in principle. The actual implementation computes A4 scores with the checkpoint optimizer present; a weights-only execution was not separately demonstrated. Confidence, entropy and stability do not require labels; momentum cosine requires optimizer state as well. The primary contrasts focus on loss and gradient norm, previously strong attacks, with all scores retained.

AUC was calculated as the probability that a sampled member scores higher than a sampled non-member, counting ties as half. The original scripts apply stratified paired resampling of scan indices for AUC (3,000 replicates) and paired within-group Dice differences (5,000 replicates), with seed 20261117. Percentile intervals use 2.5th and 97.5th percentiles. All differences below are epoch 600 minus earlier. Intervals are individual, not multiplicity-adjusted, and conditional on the trained models, membership groups and selected epochs.

## Early-stopping selection
| Split | Selected epoch | Trigger | Validation Dice selected | Validation Dice 600 | Global maximum epoch | Hypothetical steps saved |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 450 | 525 | 0.7708 | 0.7675 | 450 | 12.5% |
| 2 | 350 | 425 | 0.7492 | 0.7442 | 350 | 29.2% |
| 3 | 275 | 350 | 0.7468 | 0.7664 | 475 | 41.7% |

![Validation curves](../figures/01_validation_trajectories.png)

Split 3 triggered after insufficient improvements at epochs 300, 325 and 350; its validation score later recovered and reached a global maximum at epoch 475. The stopping rule was not retuned after observing this outcome.

## Comparison A — selected checkpoint versus epoch 600
| Split | Comparison | Metric | Earlier | Epoch 600 | 600 − earlier | Individual 95% CI |
|---|---|---|---:|---:|---:|---|
| 1 | 450 → 600 | Loss MIA AUC | 0.8417 | 0.8852 | +0.0435 | [+0.0186, +0.0736] |
| 1 | 450 → 600 | Gradient-norm MIA AUC | 0.8116 | 0.9603 | +0.1487 | [+0.0607, +0.2496] |
| 1 | 450 → 600 | Member Dice | 0.8380 | 0.8655 | +0.0276 | [+0.0168, +0.0380] |
| 1 | 450 → 600 | Non-member Dice | 0.6773 | 0.6827 | +0.0054 | [-0.0005, +0.0110] |
| 2 | 350 → 600 | Loss MIA AUC | 0.7461 | 0.8178 | +0.0717 | [+0.0440, +0.1043] |
| 2 | 350 → 600 | Gradient-norm MIA AUC | 0.8431 | 0.9732 | +0.1301 | [+0.0502, +0.2162] |
| 2 | 350 → 600 | Member Dice | 0.8102 | 0.8568 | +0.0466 | [+0.0258, +0.0717] |
| 2 | 350 → 600 | Non-member Dice | 0.7008 | 0.7164 | +0.0157 | [+0.0092, +0.0226] |
| 3 | 275 → 600 | Loss MIA AUC | 0.7676 | 0.8451 | +0.0775 | [+0.0440, +0.1181] |
| 3 | 275 → 600 | Gradient-norm MIA AUC | 0.8580 | 0.9895 | +0.1315 | [+0.0641, +0.2114] |
| 3 | 275 → 600 | Member Dice | 0.8217 | 0.8778 | +0.0561 | [+0.0419, +0.0702] |
| 3 | 275 → 600 | Non-member Dice | 0.6662 | 0.6974 | +0.0311 | [+0.0206, +0.0412] |

![Paired differences](../figures/03_early_stopping_paired_effects.png)

Descriptive mean reductions across the three splits: loss AUC 0.0642; gradient-norm AUC 0.1368; member Dice 0.0434; non-member Dice 0.0174. These means are not independent-cohort estimates. The non-member Dice interval excludes zero in Splits 2 and 3; Split 1 is inconclusive, not evidence of equivalence. No clinically acceptable margin was defined. Member Dice decreases more than non-member Dice in all splits; the observed gap shrinks by an average of approximately 0.0260. This is consistent with less overfitting, not proof of memorization or improved absolute generalization. A separate paired interval for the gap change has not been estimated.

At reported 5% FPR, gradient-norm TPR falls from 92.2% to 49.0%, 92.2% to 37.3%, and 96.1% to 31.4%, respectively. Low-FPR estimates are coarse because only 41 non-members were tested; these are empirical operating points, not independently calibrated deployment thresholds. Residual selected-checkpoint AUC remains high (0.8116–0.8580 for gradient norm).

![Low FPR](../figures/04_low_fpr_attack.png)
![Trade-off and gap](../figures/05_tradeoff_and_generalization.png)

## Comparison B — epoch 300 versus 600 within each extended trajectory
| Split | Comparison | Metric | Earlier | Epoch 600 | 600 − earlier | Individual 95% CI |
|---|---|---|---:|---:|---:|---|
| 1 | 300 → 600 | Loss MIA AUC | 0.8140 | 0.8852 | +0.0713 | [+0.0263, +0.1234] |
| 1 | 300 → 600 | Gradient-norm MIA AUC | 0.8388 | 0.9603 | +0.1215 | [+0.0426, +0.2119] |
| 1 | 300 → 600 | Member Dice | 0.8061 | 0.8655 | +0.0595 | [+0.0479, +0.0707] |
| 1 | 300 → 600 | Non-member Dice | 0.6500 | 0.6827 | +0.0327 | [+0.0221, +0.0459] |
| 2 | 300 → 600 | Loss MIA AUC | 0.7370 | 0.8178 | +0.0808 | [+0.0454, +0.1229] |
| 2 | 300 → 600 | Gradient-norm MIA AUC | 0.8269 | 0.9732 | +0.1463 | [+0.0598, +0.2410] |
| 2 | 300 → 600 | Member Dice | 0.7525 | 0.8568 | +0.1042 | [+0.0766, +0.1392] |
| 2 | 300 → 600 | Non-member Dice | 0.6791 | 0.7164 | +0.0373 | [+0.0248, +0.0508] |
| 3 | 300 → 600 | Loss MIA AUC | 0.7681 | 0.8451 | +0.0770 | [+0.0416, +0.1186] |
| 3 | 300 → 600 | Gradient-norm MIA AUC | 0.8149 | 0.9895 | +0.1746 | [+0.0942, +0.2688] |
| 3 | 300 → 600 | Member Dice | 0.8182 | 0.8778 | +0.0596 | [+0.0462, +0.0746] |
| 3 | 300 → 600 | Non-member Dice | 0.6631 | 0.6974 | +0.0342 | [+0.0241, +0.0465] |

![Attack trajectories](../figures/02_primary_attack_trajectories.png)

Both member and non-member Dice improve, but member Dice improves more in each split. Both main attack AUCs also increase; all individual paired intervals for these comparisons exclude zero. The trajectories are not monotonically increasing. The observations are consistent with increased membership distinguishability during extended training, not proof that additional training only memorizes individual patients.

## Other attacks and momentum direction
![All attack scores](../figures/06_all_attack_trajectories.png)

| Split | Raw AUC selected → 600 | Symmetric AUC selected → 600 |
|---|---|---|
| 1 | 0.225 → 0.563 | 0.775 → 0.563 |
| 2 | 0.248 → 0.415 | 0.752 → 0.585 |
| 3 | 0.506 → 0.822 | 0.506 → 0.822 |

Symmetric AUC = max(AUC, 1 − AUC), a descriptive direction-sensitivity diagnostic using test information, not a validated calibrated attack. The raw momentum score is the cosine between the scan gradient and stored momentum. Low raw AUC is not proof of no leakage. The optimizer state may encode additional information, but comparing momentum cosine against gradient norm alone does not establish its incremental contribution; an independently calibrated combined or controlled attack would be required. Early stopping does not consistently reduce every attack.

## PIA interpretation and limitations
Restricting training duration is a feasible empirical mitigation candidate, with variable utility cost. It is not differential privacy and cannot guarantee absence of membership leakage. The experiment uses a lightweight proof-of-concept, not the production TotalSegmentator model. The same underlying dataset is reused across splits; confidence intervals do not capture independent cohort variation, training-seed variability, checkpoint selection uncertainty, or multiple comparisons. Small non-member samples limit precision, especially at low FPR. No claim of clinical non-inferiority or patient-level privacy guarantee is made.

Prefer minimal inference-only release artifacts and restrict access to private checkpoints and optimizer state. Removing optimizer state cannot remove the gradient-norm threat from released weights. Test DP-SGD with an explicit privacy unit, matched control, clipping/noise and an appropriate accountant before asserting formal guarantees.

## Reproducibility
The source archive's 15 files are preserved in `../source/`. `../analysis/summarize_and_plot.py` regenerated all derived tables and charts, replayed early stopping and checked CSV agreement. No private scans, memberships or per-scan scores were available in the uploaded export, so training, individual AUC and bootstrap resampling were not independently rerun here.
