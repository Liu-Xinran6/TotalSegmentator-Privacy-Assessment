#!/bin/bash -l
set -euo pipefail
umask 077
D1="$VSC_DATA/d1_training_privacy"
SCALE="$VSC_SCRATCH_LUSTRE1/d1_dataset_scaling"
P="$D1/dataset_scaling_v1/code/D1_scaling_prepare_v1"
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$D1/venvs/dp_sgd_v1/bin/activate"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$D1"
sha256sum -c evidence/split1_600ep_protocol_sha256.txt
cd "$P"
sha256sum -c MANIFEST_SHA256.txt
flock -n "$D1/dataset_scaling_v1/protocols/prepare.lock" python -u prepare_scaling.py --root "$D1" --scale "$SCALE" --target "${1:-200}"
