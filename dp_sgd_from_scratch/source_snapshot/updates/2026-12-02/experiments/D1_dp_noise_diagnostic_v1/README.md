# D1 N200 K1 Noise/Privacy-Budget Diagnostic v1

Purpose: change **only the DP gradient noise multiplier** at a fixed N=200,
K=1, 2600-step, scan-level mechanism. Compare with the already completed
N200 K1 reference run (`dp_scale200_dp_v1`, epsilon about 4.2573).

**Do not change the original source or frozen protocol.** This package is a
separate code directory. It checks the SHA256 of the historical code (in the
Slurm wrapper), frozen N200 split, preprocessed NPZ input hashes, and the
reference privacy protocol. It then creates a separate frozen diagnostic
protocol and writes fresh results to a unique path, refusing overwrites.

## Install on wICE via OnDemand Files

1. Upload `D1_dp_noise_diagnostic_v1.zip` into the data directory
   `$VSC_DATA/d1_training_privacy/dataset_scaling_v1/code/`.
2. In OnDemand `Clusters` -> login shell (NOT for training) use:

```bash
D1="$VSC_DATA/d1_training_privacy"
cd "$D1/dataset_scaling_v1/code"
unzip -n D1_dp_noise_diagnostic_v1.zip
cd D1_dp_noise_diagnostic_v1
sha256sum -c MANIFEST_SHA256.txt
```

3. Submit the supplied `train_noise_diag.slurm` to an approved **GPU** queue;
   use the same resource settings/account that worked for your previous N200
   experiments. Example on supported wICE environments (adapt account/time):

```bash
sbatch --clusters=wice --partition=gpu_a100 --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --gpus-per-node=1 --time=06:00:00 \
  train_noise_diag.slurm
```

4. Read `$VSC_DATA/d1_training_privacy/dataset_scaling_v1/logs/dp_scale200_noise_eps8_k1_v1.log`
   after the job starts. `validation_curve.json` and `pilot_summary.json` are in
   `$VSC_DATA/d1_training_privacy/dataset_scaling_v1/results/dp_scale200_noise_eps8_k1_v1/`.
   No CT, scan IDs, or checkpoints should be sent to chat/GitHub.

To test epsilon=20 **only if justified after epsilon=8**, submit a new job:

```bash
sbatch --export=ALL,TARGET_EPS_DIAG=20 --clusters=wice --partition=gpu_a100 \
 --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-node=1 \
 --time=06:00:00 train_noise_diag.slurm
```

## What's held constant

N=200; identical frozen training/validation split; K=1 patch per scan;
patch=48^3; feature base=8; expected Poisson batch=2; q=.01;
2,600 fixed steps; clipping C=1; LR=.01 momentum=.99; original 7,800-step
LR horizon; identical validation checkpoints at 650/1300/1950/2600.

Noise is recalibrated using Opacus RDP accounting for target epsilon 8 or 20
at delta=1e-5. Noise is added to clipped gradients, **not input CT**.
The original training run must be present on the HPC before using this package.

## Interpretation and caveats

A run with a larger epsilon is *weaker* DP (not a recommended final privacy
setting). This is a causal diagnostic of noise intensity, not proof that noise
alone causes low Dice; the original and new runs use fresh random streams.
The accountant gives a conditional **scan-level** theoretical bound on one
idealized fixed-data run. It is not patient-level DP; end-to-end privacy through
all preprocessing/tuning/releases is NOT certified. Standard RNGs are not
cryptographically audited. DO NOT publish weights, optimizer state, or
scan-level diagnostics without permission. The saved checkpoint contains
optimizer momentum.

## Debugging

- If the original historical source manifest does not match, inspect before
  proceeding; don't overwrite historical code.
- If `Input hashes ... mismatch` occurs, data or protocol differs; stop.
- If `Output exists`, this is intentional protection against overwrites.
- If `CUDA unavailable`, you're on a login node or wrong resource request.
- If Slurm reports an invalid GPU partition or account, use the job settings
  that worked in your existing environment; do not run on the login node.
