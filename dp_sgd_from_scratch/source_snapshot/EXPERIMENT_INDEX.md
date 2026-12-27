# Experiment history (internal team review)

All original code snapshots are retained to make changes traceable; no need to review all in parallel. Original per-version README files contain entry points and assumptions. Test counts overlap across versions.

| Version directory (under experiments/) | Role | Review priority | CPU tests rerun |
|---|---|---|---:|
| D1_dp_multipatch_v1 | Latest N200 K4 training; key implementation | P0 | 28 |
| D1_gradient_diagnostic_v1 | Static gradient diagnosis, 6 conditions | P1 | 7 |
| D1_dp_scaling_train_v1 | N200 K1 reference and fixed protocol | P1 | 21 |
| D1_scaling_prepare_v1 | Data extension, QC, frozen selection | P1 | 4 |
| D1_dp_optimizer_ablation_v1 | Low LR and low momentum | P2 | 20 |
| D1_dp_batch8_explore_v1 | B8 matched exposure/budget comparison | P2 | 19 |
| D1_dp_explore_100ep_v1 | N51, 2600 steps reference | P2 | 17 |
| D1_dp_pilot_v1 | N51, 650-step pilot | P2 | 15 |
| D1_dp_integration_v1 | Synthetic 3D integration / unused param fix | Historical | 10 |
| D1_dp_core_v1 | First core mechanism | Historical | 9 |

## Results provenance

`experiment_summary.csv` transcribes final validation Dice and single-arm accounted epsilon from the recorded HPC experiment results in the conversation, not a newly rerun clinical-data benchmark. N200 K1 and K4 completion were confirmed (jobs 62755421 and 62756430; 3m11s and 7m59s); the restricted diagnostic job 62756864 completed in 44s. The current archive does not include the raw HPC logs, so the reviewer should verify these figures against authorized internal records. The epsilon values refer to the noisy arm only; control is non-private. These are internal aggregate results, not public release clearance.

Pilot: 650 optimizer updates, sigma calibrated originally for 7800 steps. B8: same expected scan contributions as the N51 2600-step comparison, not the same update count; sigma/q/LR horizon change. N200: fixed 2600 updates, expected scan contributions 5200 and expected passes 26; K4 uses four times the patch contributions. Configurations were explored sequentially, not independent confirmatory runs. No final DP-model MIA results. No N500/N1000 training or clipping-norm ablation completed as of this snapshot.

## Dataset provenance and scope

Official TotalSegmentator V2.0.1 archive (Zenodo record 10047292), 1228 scans, original 102 scans verified present, original preprocessing compatibility checked on 3 scans. Original train/validation/reserved MIA nonmembers = 51/10/41. Expanded = 200/10/41; 149 accepted of 160 additional candidates from official training set only. Scan IDs disjoint; no patient-ID mapping. Original preprocessed data and new preprocessed scans remain in the approved HPC storage. No clinical data, record identities or individual QC statistics included. Aggregate numbers are reported for internal review only.
