#!/bin/bash
# Decoders with C_TOV as an output channel (PHASE7 §20.6), both populations on one GPU node, one GPU per run:
# frames with the channel (scripts/add_ctov_channel.py) -> z = 16 x 3 seeds (src.eval.capacity_sweep, as Phase 6)
# -> restart codes (src.eval.reinfer) -> the latent ranking of the quadruples (src.discovery.quad_search latent).
#   sbatch slurm/goethe_ctov.sh
# The gpu partition gives a whole node with 8 GPUs to a job without --gres (6 are used here).
#SBATCH --job-name=nn-ctov
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/ctov-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
D=/work/astro/miler/neutron_net/data
W=/work/astro/miler/neutron_net
N=${N:-$W/phase7_round3/quad_search_ctov}
EPOCHS=${EPOCHS:-400}
U_MIN=${U_MIN:-0.45}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=10
echo "host=$(hostname) repo=$(git describe --always --dirty) epochs=$EPOCHS $(date +%F_%T)"
python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), flush=True)" 2>&1 | grep -v "(null)"

declare -A SRC=([pqcd]=$D/frames_pqcd_v1v2_64x32.h5 [eos106]=$D/frames_eos106_64x32.h5)
declare -A OUT=([pqcd]=$W/phase6_pqcd_ctov [eos106]=$W/phase6_ctov)
for pop in pqcd eos106; do
  f=${SRC[$pop]%.h5}_ctov.h5
  [ -f "$f" ] || python scripts/add_ctov_channel.py "${SRC[$pop]}" "$f"
  mkdir -p "${OUT[$pop]}"
done

run_one() {   # $1 = GPU, $2 = population, $3 = run name, $4 = seed
  local g=$1 pop=$2 name=$3 seed=$4
  local data=${SRC[$pop]%.h5}_ctov.h5 out=${OUT[$pop]}
  echo "[gpu $g] $pop $name start $(date +%T)"
  HIP_VISIBLE_DEVICES=$g python -u -m src.eval.capacity_sweep --config configs/phase6.yaml --data "$data" \
      --latent 16 --seed "$seed" --epochs "$EPOCHS" --out "$out/$name" > "$out/$name.log" 2>&1 \
  && HIP_VISIBLE_DEVICES=$g python -u -m src.eval.reinfer "$out/$name" --out "$out/${name}_ms4" --starts 4 \
      > "$out/${name}_ms4.log" 2>&1 \
  && HIP_VISIBLE_DEVICES=$g python -u -m src.discovery.quad_search latent "$out/${name}_ms4" --frames "$data" \
      --u-min "$U_MIN" --device cuda --out "$N/$pop/${name}_ms4" > "$out/${name}_ms4.quad.log" 2>&1
  echo "[gpu $g] $pop $name exit=$? $(date +%T)"
}
g=0
for pop in pqcd eos106; do
  for spec in "M_z16 0" "M_z16_s1 1" "M_z16_s2 2"; do
    read -r name seed <<< "$spec"
    run_one $g $pop $name $seed &
    g=$((g + 1))
  done
done
wait
echo "all finished $(date +%T)"
