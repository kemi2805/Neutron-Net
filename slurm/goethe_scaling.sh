#!/bin/bash
# Scaling with the number of training EOS (SCALING.md): the Phase 6 z = 16 model on nested random
# subsets of the 800 train EOS, same 100 test EOS, same normalisation (fitted on all 800 train EOS).
#
#   sbatch slurm/goethe_scaling.sh 0 1 2 3 4 5 6 7
#
# Each point trains on N EOS (subset seed = run seed; for one seed the subsets are nested) with as
# many optimiser steps as the 800-EOS run (epochs x 800/N), then is scored like Phase 6
# (src.eval.capacity_sweep: held-out stars of the test EOS, PCA-16 on the same N EOS) and by the
# decoder's critical line (src.eval.critical_decoder). N = 800 is Phase 6's M_z16, _s1, _s2.
# N100_s0_e400 is a diagnostic: N = 100 with 400 epochs (8x fewer steps). Finished points are
# re-scored, not retrained. gpu_test allows 2 running jobs per user and 4 GPUs per job.
#SBATCH --job-name=nn-scaling
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/scaling-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-scaling}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
DATA=${DATA:-/work/astro/miler/neutron_net/data/frames_eos106_64x32.h5}
PHASE5=${PHASE5:-/work/astro/miler/neutron_net/data/phase5_eos.csv}
OUT=${OUT:-/work/astro/miler/neutron_net/scaling}
EPOCHS=${EPOCHS:-400}
NGPU=${NGPU:-4}

# index: name n_train seed mode      (mode: steps = as many steps as on 800 EOS; epochs = 400 epochs)
POINTS=(
  "N50_s0        50  0 steps"
  "N100_s0      100  0 steps"
  "N100_s1      100  1 steps"
  "N200_s0      200  0 steps"
  "N200_s1      200  1 steps"
  "N400_s0      400  0 steps"
  "N400_s1      400  1 steps"
  "N100_s0_e400 100  0 epochs"
)

cd "$REPO"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
# MIOpen kernel cache on node-local disk (the shared home cache is slow and can lock up)
export MIOPEN_USER_DB_PATH=/tmp/miopen-$USER-$SLURM_JOB_ID MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-$USER-$SLURM_JOB_ID
export MIOPEN_FIND_MODE=2
mkdir -p "$OUT" "$MIOPEN_USER_DB_PATH"
python -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count(), flush=True)"
echo "host=$(hostname) repo=$(git describe --always --dirty) points=$* epochs=$EPOCHS data=$DATA"

run_point() {   # $1 = GPU slot, $2 = point index
  read -r NAME N SEED MODE <<< "${POINTS[$2]}"
  EXTRA=()
  [ "$MODE" = epochs ] && EXTRA=(--equal-epochs)
  echo "[gpu $1] start $NAME (n=$N seed=$SEED $MODE) $(date +%T)"
  HIP_VISIBLE_DEVICES=$1 python -u -m src.eval.capacity_sweep --config configs/phase6.yaml --data "$DATA" \
      --latent 16 --seed "$SEED" --epochs "$EPOCHS" --train-subset "$N" "${EXTRA[@]}" --out "$OUT/$NAME" \
      > "$OUT/$NAME.log" 2>&1 \
  && HIP_VISIBLE_DEVICES=$1 python -u -m src.eval.critical_decoder "$OUT/$NAME" --phase5 "$PHASE5" \
      >> "$OUT/$NAME.log" 2>&1
  echo "[gpu $1] done  $NAME exit=$? $(date +%T)"
}

LIST=("$@")
read -r -a SLOTS <<< "${GPUS:-$(seq -s ' ' 0 $((NGPU - 1)))}"
for s in "${!SLOTS[@]}"; do
  (
    for ((k = s; k < ${#LIST[@]}; k += ${#SLOTS[@]})); do run_point "${SLOTS[$s]}" "${LIST[$k]}"; done
  ) &
done
wait
echo "all points of this job finished $(date +%T)"
