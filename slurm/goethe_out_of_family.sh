#!/bin/bash
# Out of family on Goethe: the decoders of trained runs on another EOS family (src.eval.out_of_family),
# one run per GPU, then optionally the search on that family with the inferred codes
# (src.discovery.search --oof-codes, on CPU in a separate job; see below).
#
#   sbatch --gres=gpu:3 slurm/goethe_out_of_family.sh FRAMES TAG RUN_DIR...
#   e.g. sbatch --gres=gpu:3 slurm/goethe_out_of_family.sh $DATA/frames_pqcd_v1_64x32.h5 pqcd_v1 \
#            $P6/M_z16 $P6/M_z16_s1 $P6/M_z16_s2
#
# Writes RUN_DIR/oof_TAG/{out_of_family.json,md, codes.npz} and RUN_DIR/oof_TAG.log. The search:
#   python -m src.discovery.search RUN_DIR --frames FRAMES --oof-codes RUN_DIR/oof_TAG/codes.npz \
#       --deg-triple 12 --deg-pair 12 --out RUN_DIR/oof_TAG/search_deg12
#SBATCH --job-name=nn-oof
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/oof-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
FRAMES=${1:?frames file of the other family}
TAG=${2:?tag, e.g. pqcd_v1}
shift 2

cd "$REPO"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-24} / $# ))
python -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count(), flush=True)"
echo "host=$(hostname) repo=$(git describe --always --dirty) frames=$FRAMES tag=$TAG runs=$*"
i=0
for RUN in "$@"; do
  (
    echo "[gpu $i] start $RUN $(date +%T)"
    HIP_VISIBLE_DEVICES=$i python -u -m src.eval.out_of_family "$RUN" --frames "$FRAMES" --out "$RUN/oof_$TAG" \
        > "$RUN/oof_$TAG.log" 2>&1
    echo "[gpu $i] done  $RUN exit=$? $(date +%T)"
  ) &
  i=$((i + 1))
done
wait
echo "all runs finished $(date +%T)"
