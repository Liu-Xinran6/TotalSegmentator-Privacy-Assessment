# Source from a Slurm batch job.
set -euo pipefail
umask 077
D1="$VSC_DATA/d1_training_privacy"
SCALE="$VSC_SCRATCH_LUSTRE1/d1_dataset_scaling"
CODE="$D1/dataset_scaling_v1/code/D1_DP_Final_Experiments_v1"
W="$D1/dataset_scaling_v1"
module load nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1
source "$D1/venvs/dp_sgd_v1/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$D1"
sha256sum -c evidence/split1_600ep_protocol_sha256.txt
sha256sum -c "$CODE/MODEL_DEPENDENCIES_SHA256.txt"
cd "$CODE"
sha256sum -c MANIFEST_SHA256.txt
exec 9>"$W/protocols/prepare.lock"
flock -n 9
