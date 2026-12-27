#!/bin/bash -l
# Submit only using the approved GPU allocation flags/account for your wICE project.
set -euo pipefail
umask 077
D1="$VSC_DATA/d1_training_privacy"
SCALE="$VSC_SCRATCH_LUSTRE1/d1_dataset_scaling"
P="$D1/dataset_scaling_v1/code/D1_dp_noise_diagnostic_v1"
W="$D1/dataset_scaling_v1"
EPS="${TARGET_EPS_DIAG:-8}"
if [[ "$EPS" != "8" && "$EPS" != "20" ]]; then echo "Only EPS 8 or 20 allowed" >&2; exit 2; fi
NAME="dp_scale200_noise_eps${EPS}_k1_v1"
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$D1/venvs/dp_sgd_v1/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# Preserve the original experiment and verify the diagnostic source.
cd "$D1/dataset_scaling_v1/code/D1_dp_scaling_train_v1"
sha256sum -c MANIFEST_SHA256.txt
cd "$P"
sha256sum -c MANIFEST_SHA256.txt
# Do not train without a GPU allocation.
python - <<'PY_GPU'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable: request a GPU allocation before running')
print('GPU ready:', torch.cuda.get_device_name(0))
PY_GPU
exec 9>"$W/protocols/prepare.lock"
flock -n 9
if [[ -e "$W/results/$NAME" || -e "$W/logs/$NAME.log" ]]; then
  echo "Output exists: refusing to overwrite $NAME" >&2
  exit 3
fi
mkdir -p "$W/logs" "$W/results"
python -u train_dp_noise_diag.py \
   --root "$D1" --scale "$SCALE" --mode dp --target-epsilon "$EPS" \
   --output "$W/results/$NAME" 2>&1 | tee "$W/logs/$NAME.log"
echo "N200 NOISE DIAGNOSTIC EPS=$EPS COMPLETE"
