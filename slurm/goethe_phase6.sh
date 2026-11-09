#!/bin/bash
# Phase 6 on Goethe (AMD GPUs, ROCm torch): the latent model on the final EOS/106 frames.
#
#   sbatch slurm/goethe_phase6.sh 0 1 2 3 4 5 6        # dim(z) sweep, seed 0
#   sbatch slurm/goethe_phase6.sh 7 8 9 10 11 12       # seeds 1, 2 for z = 8, 16; physics latents
#
# On another training set, e.g. the two pQCD families merged (rns_driver.dataset.merge), z = 16 x 3 seeds:
#   NGPU=3 DATA=$D/frames_pqcd_v1v2_64x32.h5 PHASE5=$D/phase5_pqcd_v1v2.csv OUT=/work/astro/miler/neutron_net/phase6_pqcd \
#       sbatch --gres=gpu:3 slurm/goethe_phase6.sh 5 7 8
#
# Each point is one decoder size (M: 256 x 6, 8 Fourier frequencies, film 128; the capacity sweep's
# choice) at one latent size and seed, scored against PCA-k on held-out stars of the test EOS
# (src.eval.capacity_sweep), followed by the decoder's own critical line against the Phase 5 truth
# (src.eval.critical_decoder). Physics-latent points train the same decoder with codes fixed to EOS
# features (src.baselines.physics_latent). Finished points are re-scored, not retrained
# (resume: auto). gpu_test allows 2 running jobs per user and 4 GPUs per job.
#SBATCH --job-name=nn-phase6
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/phase6-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
DATA=${DATA:-/work/astro/miler/neutron_net/data/frames_eos106_64x32.h5}
PHASE5=${PHASE5:-/work/astro/miler/neutron_net/data/phase5_eos.csv}
OUT=${OUT:-/work/astro/miler/neutron_net/phase6}
EPOCHS=${EPOCHS:-400}
NGPU=${NGPU:-4}

# index: name kind latent seed     (kind: ad = auto-decoder; physics feature set otherwise)
POINTS=(
  "M_z2       ad 2  0"
  "M_z4       ad 4  0"
  "M_z6       ad 6  0"
  "M_z8       ad 8  0"
  "M_z12      ad 12 0"
  "M_z16      ad 16 0"
  "M_z24      ad 24 0"
  "M_z16_s1   ad 16 1"
  "M_z16_s2   ad 16 2"
  "M_z8_s1    ad 8  1"
  "M_z8_s2    ad 8  2"
  "phys4      phys4 0 0"
  "phys_all   all   0 0"
)

cd "$REPO"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
mkdir -p "$OUT"
python -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count(), flush=True)"
echo "host=$(hostname) repo=$(git describe --always --dirty) points=$* epochs=$EPOCHS data=$DATA"

run_point() {   # $1 = GPU slot, $2 = point index
  read -r NAME KIND Z SEED <<< "${POINTS[$2]}"
  echo "[gpu $1] start $NAME ($KIND z=$Z seed=$SEED) $(date +%T)"
  if [ "$KIND" = ad ]; then
    HIP_VISIBLE_DEVICES=$1 python -u -m src.eval.capacity_sweep --config configs/phase6.yaml --data "$DATA" \
        --latent "$Z" --seed "$SEED" --epochs "$EPOCHS" --out "$OUT/$NAME" > "$OUT/$NAME.log" 2>&1 \
    && HIP_VISIBLE_DEVICES=$1 python -u -m src.eval.critical_decoder "$OUT/$NAME" --phase5 "$PHASE5" \
        >> "$OUT/$NAME.log" 2>&1
  else
    HIP_VISIBLE_DEVICES=$1 python -u -m src.baselines.physics_latent --config configs/phase6.yaml --data "$DATA" \
        --features "$KIND" --seed "$SEED" --epochs "$EPOCHS" --out "$OUT/$NAME" > "$OUT/$NAME.log" 2>&1
  fi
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
