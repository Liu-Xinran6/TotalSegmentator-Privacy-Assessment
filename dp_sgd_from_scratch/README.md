# DP-SGD from scratch — Section 5.3 / Appendix D.4

## Source links

- [Base snapshot README](source_snapshot/README.md)
- [Experiment history](source_snapshot/EXPERIMENT_INDEX.md)
- [Main scan-level mechanism](source_snapshot/experiments/D1_dp_multipatch_v1/dp_optimizer.py)
- [Multi-patch aggregation](source_snapshot/experiments/D1_dp_multipatch_v1/multipatch.py)
- [Main N200/K4 training entry point](source_snapshot/experiments/D1_dp_multipatch_v1/train_dp_multipatch.py)
- [Mechanism tests](source_snapshot/experiments/D1_dp_multipatch_v1/tests/)
- [Historical synthetic test log](source_snapshot/verification/local_unit_tests.txt)
- [Initial/expanded summary](source_snapshot/experiment_summary.csv)
- [Incremental experiment README](source_snapshot/updates/2026-12-02/README.md)
- [Reduced noise](source_snapshot/updates/2026-12-02/experiments/D1_dp_noise_diagnostic_v1/)
- [Liver-only](source_snapshot/updates/2026-12-02/experiments/D1_dp_liver_only_diagnostic_v1/)
- [Auto-S](source_snapshot/updates/2026-12-02/experiments/D1_dp_liver_autos_v1/)
- [C=0.25 ablation](source_snapshot/updates/2026-12-02/experiments/D1_DP_Final_Experiments_v1/)
- [Incremental aggregate summary; C=0.25 provenance pending](source_snapshot/updates/2026-12-02/experiment_summary_update.csv)

## Synthetic tests

Use a compatible isolated Python environment with PyTorch and NumPy as specified in
the original README. The snapshots intentionally repeat module names; do not combine
their PYTHONPATHs. On the historical archive's recorded CPU test environment Python
3.13.5, torch 2.10.0+cpu, numpy 2.3.5 were used; HPC used PyTorch 2.1.2, Opacus
1.4.0, NumPy 1.25.1 and nnU-Net 2.4.2 (recorded in README, not reinstalled here).

From this dp_sgd_from_scratch directory:

    cd source_snapshot
    sha256sum -c SHA256SUMS.txt
    python run_synthetic_tests.py D1_dp_multipatch_v1 D1_gradient_diagnostic_v1
    # Optional: all original ten versions in isolated subprocesses:
    python run_synthetic_tests.py

    cd updates/2026-12-02
    sha256sum -c SHA256SUMS.txt
    cd experiments/D1_DP_Final_Experiments_v1
    sha256sum -c MANIFEST_SHA256.txt
    python -m unittest discover -s tests -v

Repeat the final unittest command separately in the reduced-noise, liver-only and
Auto-S directories. The supplied final-version CPU test record reported 39 tests;
this packaging step does not rerun those tests or validate a formal DP guarantee.

## Scope of the results

The N200 main setting uses fixed q=.01, expected batch size 2, K=4, C=1, sigma
approximately .885, delta 1e-5, 2,600 updates, initial LR .01, momentum .99; the
accounted single-run epsilon is approximately 4.257. The control and DP Dice are
0.6029 and 0.000726. Liver-only Dice is a different endpoint; Auto-S uses the flat
control as reference. The two C=.25 rows in the original incremental CSV are
reported aggregates with original HPC summary/source reconciliation still required.
Do not infer that the independent public-liver-transfer code proves Hannah's results.

The supplied [shared model dependency source](../early_stopping/online_early_stopping_v2/code_torch21/)
contains common.py, model_utils.py and train.py. All three SHA-256 hashes match
the [expected hashes](source_snapshot/updates/2026-12-02/experiments/D1_DP_Final_Experiments_v1/MODEL_DEPENDENCIES_SHA256.txt).
On an authorized HPC workspace, verify these expected hashes from the D1 experiment
root with the historical dependency manifest. Do not overwrite an existing
code_torch21 directory. The full original preprocessing and attack sources, frozen
split protocols and datasets are not included.
See the archived per-version instructions for actual training; historical Slurm
scripts are not portable launchers. Never bypass source/protocol hash checks.
The private-data experiments are exploratory single runs. Privacy accounting covers
one fixed preprocessed-scan mechanism under add/remove adjacency, not patient-level
grouping, adaptive selection, released evaluation data or cumulative releases.
No final MIA evaluation for scratch-DP models is supplied.
