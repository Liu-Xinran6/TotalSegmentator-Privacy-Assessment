# D1.2 — DP-SGD | Internal team code review

**Purpose:** help a teammate review the actual DP-SGD implementation and investigate why validation Dice remains near zero. This is a review snapshot of experiments completed on 18 November 2026, not a new training implementation, a final release or certified differential privacy. Share only with authorized project teammates; obtain approval before forwarding or publishing. Code contains experimental protocol fingerprints and project-relative HPC paths. No data, split lists, actual protocol JSON, weights, optimizer checkpoints, raw logs, per-scan scores or restricted gradient metrics are included.

## Start here (recommended order)

1. `REVIEW_CHECKLIST.md` — targeted questions, including DP correctness and utility failure.
2. `experiments/D1_dp_multipatch_v1/dp_optimizer.py` — `sample_poisson`, `clip_scan_gradient`, `noisy_average`, `private_step`.
3. In the same directory, `train_dp.py` — `make_loss_for_scan`, `check_model`, `run_steps`; `multipatch.py` — `mean_scan_loss`; `train_dp_multipatch.py` — real-data entry point, calibration, optimizer, validation and checkpoint.
4. In the same directory, `scaling_protocol.py`, `multipatch_protocol.py`, `tests/`, `smoke_k4.py` — frozen data, configuration and synthetic checks.
5. `experiments/D1_gradient_diagnostic_v1/diagnose.py` — inspect metric definitions and possible explanations; restricted measured values intentionally excluded.
6. `EXPERIMENT_INDEX.md` and `experiment_summary.csv` — history and final validation results (internal discussion only; not cleared for public release).

## What the training experiment does

A lightweight 3D PlainConvUNet (8 initial features, 11 classes including background, 48³ patches) is trained from scratch on a fixed cohort. Individual preprocessed scans are independently Bernoulli/Poisson sampled at a public rate q. Each contributes a scalar Dice+CE loss (mean of four patch losses in K4), one joint L2-clipped gradient with bound C, and at most one contribution per logical update. Sum clipped gradients, add coordinate-wise Gaussian noise with SD sigma*C, divide by the fixed expected batch size, then update SGD and the RDP accountant. Empty batches are not resampled or skipped. Fixed HU normalisation avoids private cohort-wide intensity statistics. The control uses clipping but no noise and is not DP.

The latest experiment uses N=200, q=.01, expected batch=2, K=4, C=1, sigma=.885009765625, 2600 updates, LR=.01 (polynomial horizon 7800 updates), momentum=.99, delta=1e-5. The single-mechanism accounted epsilon is 4.2572610194. Control Dice=0.602887; noisy-arm Dice=0.000726. The fixed update count is 26 expected dataset passes, not 100 full epochs. Random streams are independent across arms; there is one run per configuration. Final DP-model MIA evaluation is pending.

## What is included / what is not

All ten original versions are retained as separate directories in `experiments/`; their files have not been edited. Earlier files with the same names are intentional snapshots; never put multiple versions on PYTHONPATH together. Original per-version manifests are preserved where present (the earliest core package had none). The package-level `SHA256SUMS.txt` covers all included files except itself. The wrapper documents and CSV were created for this review. `verification/local_unit_tests.txt` records newly rerun CPU synthetic tests for all versions (overlapping tests, not independent guarantees).

The real-data entry points depend on the team's original `code_torch21/common.py`, `train.py`, `model_utils.py`, and in the HPC verification step `attacks.py`; scaling preparation also needs the existing verified `preprocess.py` and `common.py`. These upstream files are not bundled. Review them from the authorized team repository/HPC alongside this code. Frozen input files, source-hash manifests and data paths must match the actual HPC workspace, and some K4/diagnostic code pins hashes of the completed earlier runs. No external reviewer can reproduce the original clinical-data runs from this archive alone. Do not bypass the hash checks just to make it run. Existing Slurm scripts are kept as historical run instructions, not portable launchers.

## Local synthetic review (no GPU or patient data)

Use an isolated Python environment with PyTorch and NumPy. Recorded rerun: Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5. Actual HPC environment recorded in experiment history: nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1 module, PyTorch 2.1.2, Opacus 1.4.0, NumPy 1.25.1. Local tests do not need Opacus; many use a mock accountant. Use authorized compute for GPU integration or clinical-data runs.

From the extracted review root:

```bash
sha256sum -c SHA256SUMS.txt
python run_synthetic_tests.py D1_dp_multipatch_v1 D1_gradient_diagnostic_v1
# Optional: all versions, run separately
python run_synthetic_tests.py
```

## Privacy scope

Accounting applies only to an idealized fixed-parameter add/remove-one-preprocessed-scan training mechanism. Patient-level uniqueness, data-dependent preprocessing/selection, validation/abort/release, ordinary PRNG/floating-point Gaussian sampling, and adaptive tuning/composition remain outside the demonstrated guarantee. Do not release internal checkpoints, membership labels or non-DP diagnostic aggregates. The original dataset contains real CT data even though publicly distributed. Check project permissions for any additional access. No claim of a successful empirical privacy mitigation for DP-SGD yet.


## Private Git repository hygiene (review package v2)

The root `.gitignore` applies to this review directory and its descendants, including all ten experiment snapshots. It excludes common weights and checkpoints, medical data, membership lists, frozen runtime protocols, restricted diagnostics, raw logs, output directories, archives, and local environments. It intentionally retains the source files, synthetic tests, review documents, original manifests, `experiment_summary.csv` and `verification/local_unit_tests.txt`. No experiment source files were changed for this update.

Extract the ZIP first and place the review directory (including the hidden `.gitignore`) inside the authorized private repository. Do not commit the ZIP itself. Before committing, inspect the staged file list from the repository root:

```bash
git status --short --untracked-files=all
git add -- D1_2_DP_SGD_Team_Review/
git diff --cached --name-status
```

Adjust the directory argument if your checkout uses a different path. Do not use `git add -f` for ignored research artifacts. Review the entire staged list and content before committing; avoid committing unrelated staged changes. A private repository and `.gitignore` do not establish authorization to share research data. Ignore rules do not remove tracked files or previously committed history, and cannot detect sensitive information embedded in otherwise allowed files. Review any additional summary for authorization and disclosure risk. Keep actual checkpoints and `restricted_metrics.json` in approved research storage unless explicitly cleared for sharing.
