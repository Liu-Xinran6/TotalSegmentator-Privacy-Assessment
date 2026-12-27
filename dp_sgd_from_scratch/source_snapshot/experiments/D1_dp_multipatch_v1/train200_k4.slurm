#!/bin/bash -l
set -euo pipefail
umask 077
D1="$VSC_DATA/d1_training_privacy"
SCALE="$VSC_SCRATCH_LUSTRE1/d1_dataset_scaling"
P="$D1/dataset_scaling_v1/code/D1_dp_multipatch_v1"
W="$D1/dataset_scaling_v1"
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$D1/venvs/dp_sgd_v1/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$D1"
sha256sum -c evidence/split1_600ep_protocol_sha256.txt
cd "$P"
sha256sum -c MANIFEST_SHA256.txt
# No simultaneous preparation or training for this workspace.
exec 9>"$W/protocols/prepare.lock"
flock -n 9
python -m unittest discover -s tests -v
python -u smoke_k4.py --root "$D1"
for mode in control dp; do
  NAME="dp_scale200_k4_${mode}_v1"
  test ! -e "$W/results/$NAME"
  test ! -e "$W/logs/$NAME.log"
done
for mode in control dp; do
  NAME="dp_scale200_k4_${mode}_v1"
  echo "=== $NAME ==="
  python -u train_dp_multipatch.py --root "$D1" --scale "$SCALE" --mode "$mode" \
    --output "$W/results/$NAME" 2>&1 | tee "$W/logs/$NAME.log"
done
echo 'N200 K4 BOTH ARMS COMPLETE'
