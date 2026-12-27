# D1 N=200, K=1 Liver-only Auto-S DP-SGD (experimental candidate)

This is an **independent** Auto-S candidate. It does NOT modify the existing
Flat liver control/DP source, protocol, results or Slurm job `63020820`.

## Mechanism and comparison

- Exact same liver binary task, N=200 split, 2600 steps, q=0.01, C=1,
  noise multiplier/epsilon as the frozen N200 flat clipping protocol,
  optimizer settings, `make_loss_for_scan`, and validation metrics.
- Replaces only the per-scan joint-L2 **Flat** transform
  `g * min(1, C/||g||)` with **Auto-S** `C*g/(||g|| + gamma)` where
  fixed/public `gamma=0.01`.
- All trainable parameters (including unused heads) receive Gaussian
  noise with std = sigma*C per logical step, divided by fixed denominator=2.
- Retains Poisson scan sampling, record-level gradient accumulation,
  empty-batch accounting, exact same RDP accountant calibration.
- Auto-S transformation has joint L2 bound <= C. Gaussian accounting at the
  same C and sigma gives an *analysis under identical mechanism assumptions*.
  This is **not** a certified privacy implementation: cryptographically secure
  random generators, finite precision and full pipeline composition have not
  been audited; only *scan-level*, not patient-level, is considered.
- This implementation is an **experimental approximation** of the paper's
  Auto-S. Verify conventions and hyperparameters before making claims.

## Testing (no GPU required)

On the HPC login node, in this folder:

```bash
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$VSC_DATA/d1_training_privacy/venvs/dp_sgd_v1/bin/activate"
sha256sum -c MANIFEST_SHA256.txt
python -m unittest discover -s tests -v
```

Tests use **synthetic tensors only** and validate the joint norm bound,
non-finite guards, fixed denominator and empty-batch noise/accounting.
They do not certify DP or validate utility on real CT scans.

## Before any GPU job

1. Check the existing flat liver DP Slurm job and its metrics:
   `sacct --clusters=wice -j 63020820 --format=JobID,State,ExitCode,Elapsed`.
2. Compare its final Dice and foreground recall with the liver control Dice
   0.9037337. If the flat liver DP already trains well, a new Auto-S run may be
   optional. If it is degenerate, Auto-S is a reasonable mechanism hypothesis.
3. Obtain independent code review and ensure compute credits are appropriate.
   Do **not** run two candidate jobs until baseline status is known.

## Submission after review (credit-charging)

Place ZIP in
`$VSC_DATA/d1_training_privacy/dataset_scaling_v1/code/`, extract without
changing the original folder. Then from this extracted folder:

```bash
sbatch --account=intro_vsc38790 --clusters=wice --partition=gpu_a100 --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-node=1 --time=06:00:00 train_autos.slurm
```

The job refuses existing results and logs. Output names:
`dataset_scaling_v1/results/liver200_k1_dp_autos_gamma001_v1`
`dataset_scaling_v1/logs/liver200_k1_dp_autos_gamma001_v1.log`

Log retains only aggregate validation metrics and conditional accounting.
Checkpoints are restricted research artifacts: do NOT share publicly.
The input split IDs, raw CT, weights and optimizer states never belong in GitHub.

## Interpreting results

Same initial model seed as the other liver code, but independent patch/data
sampling, Gaussian and augmentation RNG streams. One run does not establish
statistical superiority. The output will be comparable by *task, architecture,
step count and conditional budget*, not paired exact data trajectories.
