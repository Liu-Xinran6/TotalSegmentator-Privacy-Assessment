# D1 N200 K1 Liver-only Diagnosis v1 (restricted HPC)

## Goal and comparison

Test whether binary **liver/background** segmentation can learn under the exact
N200 scan-level clipping/noise mechanism used for the ten-organ baseline.

Two new, independent runs:

| Mode | Samples | Class labels | C | Sigma | Privacy |
| --- | --- | --- | --- | --- | --- |
| control | 200 CT; K1 | 2 | 1 | 0 | non-private clipped control |
| dp | same | 2 | 1 | frozen ≈0.88501 | RDP epsilon≈4.257, delta=1e-5 |

Both retain the original split, normalized CT values, architecture feature base 8,
patch 48³, SGD lr .01 momentum .99, Poisson q=.01, expected batch size 2,
2600 training steps, learning-rate horizon 7800 and evaluation steps.

**Important difference:** only pixels originally labelled `liver` are foreground,
and the patch sampler now chooses *liver foreground* when it requests a foreground
patch. This changes sampling relative to the ten-organ baseline as well as the
loss target/output channels. The two liver arms share this policy. Accordingly,
this is a diagnosis of a **simplified task plus targeted sampling**, NOT a clean
causal estimate of class-count reduction alone. Binary liver Dice and 10-organ
macro-Dice are on different metrics; compare conclusions qualitatively.

The `liver` integer is inferred from `$D1/code_torch21/common.py`'s `ORGANS`
mapping at runtime, **not assumed to be 5**. Training will abort if it cannot
identify exactly one liver label. Binary masks are generated in memory from the
existing preprocessed NPZ labels; it does not modify source data.

## Installation (no GPU or CT needed)

Upload ZIP to `$VSC_DATA/d1_training_privacy/dataset_scaling_v1/code/` via OnDemand.
Then, on a login shell (unit tests only):

```bash
D1="$VSC_DATA/d1_training_privacy"; cd "$D1/dataset_scaling_v1/code"
unzip -n D1_dp_liver_only_diagnostic_v1.zip
cd D1_dp_liver_only_diagnostic_v1
sha256sum -c MANIFEST_SHA256.txt
python -m unittest discover -s tests -v
```

**Do not submit liver experiments while the epsilon=8 noise ablation is running**
if you want to avoid overlapping GPU usage/credit costs. No need to queue now.

## Batch submission (only after checks and available budget review)

Start with control before DP. The account below is the one the user has verified
in this conversation; ensure it still has sufficient project credit.

```bash
sbatch --account=intro_vsc38790 --clusters=wice --partition=gpu_a100 --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-node=1 --time=06:00:00 --export=ALL,LIVER_RUN_MODE=control train_liver.slurm
```

When control finishes and has nonzero liver Dice, run the DP arm:

```bash
sbatch --account=intro_vsc38790 --clusters=wice --partition=gpu_a100 --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-node=1 --time=06:00:00 --export=ALL,LIVER_RUN_MODE=dp train_liver.slurm
```

Each arm writes a unique directory under
`$D1/dataset_scaling_v1/results/liver200_k1_<mode>_v1/` and log under
`$D1/dataset_scaling_v1/logs/liver200_k1_<mode>_v1.log`.
Files are never overwritten. The model checkpoint contains weights and
optimizer momentum: **restricted, never push to GitHub or upload to chat**.

To inspect aggregate results without scan names:

```bash
python - <<'PY_SUMMARY'
import os,json
from pathlib import Path
r=Path(os.environ['VSC_DATA'])/'d1_training_privacy/dataset_scaling_v1/results'
for mode in ('control','dp'):
  p=r/f'liver200_k1_{mode}_v1/pilot_summary.json'
  if p.exists():
    a=json.loads(p.read_text());print(mode,{k:a.get(k) for k in ('sigma','accounted_epsilon','validation_liver_dice_positive_scan_mean','validation_liver_dice_micro','validation_liver_recall','validation_foreground_prediction_fraction','validation_positive_scans')})
  else: print(mode,'not available')
PY_SUMMARY
```

## Security, privacy, reproducibility

This research prototype's RDP number is **conditional scan-level accounting**
for the *single fixed training run* with independent Poisson-sampled scans,
per-scan joint-L2 clipping, fixed noise calibration and no intermediate
release. It is not a patient-level, cryptographically audited or end-to-end
privacy guarantee. Validation metrics and private hyperparameter search have
no included end-to-end DP analysis. Source code is not an official product.

All experiments are exploratory; the original 10-organ model and the existing
epsilon=8 experiment remain unchanged. Unit tests cover local code logic only;
**full GPU execution has not yet been tested**.
