#!/bin/bash -l
set -euo pipefail
source "$VSC_DATA/d1_training_privacy/dataset_scaling_v1/code/D1_DP_Final_Experiments_v1/env.sh"
python -m unittest discover -s tests -v
for mode in pretrain public_only control dp; do
  name="liver_public_transfer_${mode}_v1"
  test ! -e "$W/results/$name"
  test ! -e "$W/logs/$name.log"
done
for mode in pretrain public_only control dp; do
  name="liver_public_transfer_${mode}_v1"
  args=()
  if [[ "$mode" != pretrain ]]; then args=(--pretrained "$W/results/liver_public_transfer_pretrain_v1/weights.pth"); fi
  python -u train_transfer.py --root "$D1" --scale "$SCALE" --mode "$mode" --output "$W/results/$name" "${args[@]}" > "$W/logs/$name.log" 2>&1
  echo "$name: EXECUTION PASS (internal)"
done
