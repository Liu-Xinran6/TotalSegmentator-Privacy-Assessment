#!/bin/bash -l
set -euo pipefail
source "$VSC_DATA/d1_training_privacy/dataset_scaling_v1/code/D1_DP_Final_Experiments_v1/env.sh"
python -m unittest discover -s tests -v
python -u smoke_k4.py --root "$D1"
for mode in control dp; do
  name="dp_scale200_k4_c025_${mode}_v1"
  test ! -e "$W/results/$name"
  test ! -e "$W/logs/$name.log"
done
for mode in control dp; do
  name="dp_scale200_k4_c025_${mode}_v1"
  python -u train_clip025.py --root "$D1" --scale "$SCALE" --mode "$mode" --output "$W/results/$name" > "$W/logs/$name.log" 2>&1
  echo "$name: EXECUTION PASS (internal)"
done
