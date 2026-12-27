# D1 — Reproducible Analysis Scripts (Splits 2 & 3)

**Reconstructed on 17 November 2026 from terminal commands and logged experiment outputs.**
These reusable `.py` files are faithful reconstructions of the previously
pasted inline Python analyses, **not byte-for-byte copies of independently
archived original script files** (no such `.py` files were originally saved).

## Contents

- `validate_checkpoints.py` — recompute validation Dice on the 10 held-out
  validation scans for each of 12 checkpoints, apply the frozen early-stopping
  rule and compare with saved CSV and JSON (GPU required).
- `paired_bootstrap.py` — reproduce epoch 300 minus 250 AUC and Dice paired
  bootstrap confidence intervals from private per-scan score CSVs (CPU only).

## Original experimental root on KU Leuven wICE

`$VSC_DATA/d1_training_privacy`

Existing directories (`bundle`, `code_torch21`, `protocol_split2_v1`,
`protocol_split3_v1`, `results`, `logs`, `evidence`) are required. This package
contains **no patient images, membership IDs, per-scan scores or trained
weights**. All private experiment data remain on the HPC.

## Installation

Upload the ZIP through OnDemand **Files**, preferably into `$VSC_DATA/d1_training_privacy`
(not the login-node home). From the HPC shell:

```bash
D1="$VSC_DATA/d1_training_privacy"
cd "$D1"
umask 077
unzip -n d1_reproducibility_scripts.zip
ls -l analysis_code/*.py
```

If the ZIP is elsewhere, specify its full path to `unzip` and retain `-d "$D1"`.
`unzip -n` skips existing files. Do not replace existing experiment scripts.

## Run the paired bootstrap now (no GPU required)

Any HPC node with Python, NumPy and Pandas available:

```bash
D1="$VSC_DATA/d1_training_privacy"
module purge
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
python "$D1/analysis_code/paired_bootstrap.py" --split 2 --verify
python "$D1/analysis_code/paired_bootstrap.py" --split 3 --verify
```

The program uses 3000 AUC bootstrap replicates, 5000 Dice replicates and
`numpy.random.default_rng(20261117)`. Pairing is by `(member, image_id)`.
Bootstrap samples are stratified by membership. The original loop ordering and
RNG sequence are reproduced separately for Split 2 and Split 3. A successful
`--verify` run checks that all printed result lines match the archived
`logs/d1_split{2,3}_paired_comparison.log` **at four decimal places**.

The original Split 2 terminal analysis bootstrapped only **non-member test Dice**;
Split 3 also bootstrapped **member Dice**. We preserve this difference instead of
silently claiming identical original routines.

## Recompute checkpoint validation (GPU required)

Request a new GPU if you are back on the login node:

```bash
srun --account=YOUR_APPROVED_HPC_ACCOUNT --clusters=wice --partition=interactive \
  --nodes=1 --ntasks=1 --cpus-per-task=2 --gpus-per-node=1 \
  --mem=8G --time=01:00:00 --pty bash -l
module purge
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
D1="$VSC_DATA/d1_training_privacy"
python "$D1/analysis_code/validate_checkpoints.py" --split 2 --verify
python "$D1/analysis_code/validate_checkpoints.py" --split 3 --verify
```

`--verify` re-runs model inference on the original 10 **validation** scans,
checks the split protocol's SHA-256 and membership separation, and compares
recomputed checkpoint Dice and the original early-stopping selection.
The selected epoch uses `score > best_score + min_delta`, with
`min_delta=0.005` and `patience_checks=3`; the comparison uses the exact
logical rule used in the original terminal analysis.

Allowable absolute Dice numeric difference defaults to `1e-4` to accommodate
minor machine/runtime differences; use `--tolerance` to change it.
This is a numerical reproducibility check, not a cryptographic check.

## Export new results without changing the originals

To write fresh validation results to a **new** directory:

```bash
python "$D1/analysis_code/validate_checkpoints.py" --split 2 \
  --output-dir "$D1/results/reproduced_validation_split2"
```

To export a **summary only**, with no per-scan identifiers:

```bash
python "$D1/analysis_code/paired_bootstrap.py" --split 3 \
  --output "$D1/results/reproduced_split3_bootstrap.json"
```

The scripts refuse to replace existing generated files. By default they do
not modify experiment outputs at all. For auditability, collect a new SHA-256
manifest covering these **reconstructed** scripts:

```bash
cd "$D1"
sha256sum analysis_code/*.py analysis_code/README.md \
  > evidence/analysis_code_sha256.txt
sha256sum -c evidence/analysis_code_sha256.txt
```

## Scientific interpretation and limits

- Each split has 51 members, 10 validation non-members and 41 MIA test
  non-members. The three splits reuse a common 102-scan data pool, so this is
  internal replication, **not external validation**.
- The original validation-Dice-based early-stopping rule did **not** trigger in
  any split; it selected epoch 300. An exploratory epoch-250 contrast does not
  establish a successful early-stopping privacy mitigation.
- Gradient-norm MIA is a **white-box, label-aware** attack; do not generalize
  its AUC to arbitrary black-box attackers.
- Bootstrap confidence intervals describe sampling uncertainty conditional
  on this dataset and protocol; they do not solve multiple-testing or
  selection-bias concerns.
- This is a lightweight CT segmentation research PoC, not a privacy audit of
  the official pretrained TotalSegmentator model; no DP-SGD was used.

## Provenance caveat

Saving these scripts today makes the computations reproducible going forward.
It **does not retroactively prove that identical script files were present**
when the original terminal commands ran. Retain archived training, validation,
MIA and bootstrap logs, original output files, and their SHA-256 manifests.
