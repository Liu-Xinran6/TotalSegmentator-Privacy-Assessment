#!/bin/bash -l
set -euo pipefail
umask 077
D1="$VSC_DATA/d1_training_privacy"
W="$D1/dataset_scaling_v1"
P="$W/code/D1_gradient_diagnostic_v1"
SCALE="$VSC_SCRATCH_LUSTRE1/d1_dataset_scaling"
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$D1/venvs/dp_sgd_v1/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$D1"
sha256sum -c evidence/split1_600ep_protocol_sha256.txt
cd "$W/code/D1_dp_multipatch_v1"
sha256sum -c MANIFEST_SHA256.txt
cd "$P"
sha256sum -c MANIFEST_SHA256.txt
exec 9>"$W/protocols/prepare.lock"
flock -n 9
python -m unittest -v test_diagnostic
python -u diagnose.py --root "$D1" --scale "$SCALE" --output "$W/results/gradient_diagnostic_${SLURM_JOB_ID}"
