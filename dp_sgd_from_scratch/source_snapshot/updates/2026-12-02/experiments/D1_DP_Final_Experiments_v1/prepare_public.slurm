#!/bin/bash -l
set -euo pipefail
source "$VSC_DATA/d1_training_privacy/dataset_scaling_v1/code/D1_DP_Final_Experiments_v1/env.sh"
python -u prepare_public.py --root "$D1" --scale "$SCALE"
