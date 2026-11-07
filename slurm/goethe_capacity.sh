#!/bin/bash
# Capacity sweep on Goethe (AMD GPUs, ROCm torch).
#
# gpu_test allows 2 running jobs per user and 4 GPUs per job, so each job takes 4 GPUs and runs a
# list of sweep points, one per GPU at a time (the next point starts on the GPU that frees up):
#
#   sbatch slurm/goethe_capacity.sh 0 1 2 3 4
#   sbatch slurm/goethe_capacity.sh 5 6 7 8 9
#   sbatch slurm/goethe_capacity.sh 10 11 12 13                # latent-size knee (z = 6, 12, 16)
#   python -m src.eval.capacity_sweep --summarize $OUT        # afterwards
#
# Training checkpoints every 50 epochs and resumes (resume: auto), so resubmitting the same
# points after a time-out continues where it stopped, and resubmitting a finished point only
# scores it again (e.g. after the evaluation changed). Never run one point in two jobs at once.
#
# GPUS="1 2 3" restricts the workers to those GPU slots, e.g. to use the GPUs a running job has
# left idle (one long point still on GPU 0) from a login node:
#   GPUS="1 2 3" nohup srun --jobid=<job> --overlap -N1 -n1 bash slurm/goethe_capacity.sh 10 11 12 &
#SBATCH --job-name=nn-capacity
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/capacity-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-v2}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
OUT=${OUT:-/work/astro/miler/neutron_net/capacity}
EPOCHS=${EPOCHS:-400}
NGPU=${NGPU:-4}

# index: name hidden layers freqs latent
POINTS=(
  "S_f4_z4    128 4 4 4"
  "S_f4_z8    128 4 4 8"
  "M_f4_z8    256 6 4 8"
  "M_f8_z4    256 6 8 4"
  "M_f8_z8    256 6 8 8"
  "M_f8_z16   256 6 8 16"
  "L_f8_z8    512 6 8 8"
  "L_f8_z16   512 6 8 16"
  "L_f16_z8   512 6 16 8"
  "XL_f8_z16  1024 8 8 16"
  "S_f4_z6    128 4 4 6"
  "S_f4_z12   128 4 4 12"
  "S_f4_z16   128 4 4 16"
  "M_f8_z6    256 6 8 6"
)

cd "$REPO"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
mkdir -p "$OUT"
python -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)"
echo "host=$(hostname) points=$* epochs=$EPOCHS"

run_point() {   # $1 = GPU slot, $2 = point index
  read -r NAME H L F Z <<< "${POINTS[$2]}"
  echo "[gpu $1] start $NAME (hidden=$H layers=$L freqs=$F latent=$Z) $(date +%T)"
  HIP_VISIBLE_DEVICES=$1 python -u -m src.eval.capacity_sweep --config configs/capacity.yaml \
      --hidden "$H" --layers "$L" --freqs "$F" --latent "$Z" --epochs "$EPOCHS" --out "$OUT/$NAME" \
      > "$OUT/$NAME.log" 2>&1
  echo "[gpu $1] done  $NAME exit=$? $(date +%T)"
}

# one worker per GPU slot; worker s takes points s, s + n_slots, ... of the list
LIST=("$@")
read -r -a SLOTS <<< "${GPUS:-$(seq -s ' ' 0 $((NGPU - 1)))}"
for s in "${!SLOTS[@]}"; do
  (
    for ((k = s; k < ${#LIST[@]}; k += ${#SLOTS[@]})); do run_point "${SLOTS[$s]}" "${LIST[$k]}"; done
  ) &
done
wait
echo "all points of this job finished $(date +%T)"
