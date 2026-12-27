#!/bin/bash -l
# Example: sbatch --account=intro_vsc38790 --clusters=wice --partition=gpu_a100 \
# --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-node=1 --time=06:00:00 \
# --export=ALL,LIVER_RUN_MODE=control train_liver.slurm
set -euo pipefail
umask 077
D1="$VSC_DATA/d1_training_privacy"
SCALE="$VSC_SCRATCH_LUSTRE1/d1_dataset_scaling"
CODE="$D1/dataset_scaling_v1/code/D1_dp_liver_only_diagnostic_v1"
W="$D1/dataset_scaling_v1"
MODE="${LIVER_RUN_MODE:-}"
if [[ "$MODE" != "control" && "$MODE" != "dp" ]]; then
  echo 'Set --export=ALL,LIVER_RUN_MODE=control or dp' >&2; exit 2
fi
NAME="liver200_k1_${MODE}_v1"
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$D1/venvs/dp_sgd_v1/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$D1/dataset_scaling_v1/code/D1_dp_scaling_train_v1"
sha256sum -c MANIFEST_SHA256.txt
cd "$CODE"
sha256sum -c MANIFEST_SHA256.txt
python - <<'PY_GPU'
import torch
if not torch.cuda.is_available():
  raise SystemExit('CUDA unavailable: run on a GPU node')
print('GPU ready:', torch.cuda.get_device_name(0), flush=True)
PY_GPU
if [[ -e "$W/results/$NAME" || -e "$W/logs/$NAME.log" ]]; then
  echo "Output exists: refusing to overwrite $NAME" >&2; exit 3
fi
mkdir -p "$W/logs" "$W/results"
python -u train_liver.py --root "$D1" --scale "$SCALE" --mode "$MODE" \
    --output "$W/results/$NAME" 2>&1 | tee "$W/logs/$NAME.log"
echo "LIVER ONLY $MODE COMPLETE"
