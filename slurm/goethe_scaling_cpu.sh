#!/bin/bash
# Scaling (SCALING.md), CPU part: the Phase 7 score of each run of slurm/goethe_scaling.sh.
#
#   TASKS="search ctlall" sbatch slurm/goethe_scaling_cpu.sh N100_s0 N100_s1 ...
#   TASKS=critpairs       sbatch slurm/goethe_scaling_cpu.sh N100_s0 ...
#
# search    src.discovery.search, degree-12 model-free control fitted on the run's own N train EOS
# ctlall    the same with the control fitted on all 800 train EOS (fixed reference for every N)
# critpairs src.discovery.critical_pairs (R, M_crit and R_p/R_e at fixed y on the critical line)
# N800_s0/1/2 are Phase 6's M_z16, M_z16_s1, M_z16_s2 (read only; output goes to OUT/N800_s*).
#SBATCH --job-name=nn-scaling-cpu
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/scaling-cpu-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-scaling}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
DATA=${DATA:-/work/astro/miler/neutron_net/data}
PHASE6=${PHASE6:-/work/astro/miler/neutron_net/phase6}
OUT=${OUT:-/work/astro/miler/neutron_net/scaling}
TASKS=${TASKS:-search ctlall}
WORKERS=${WORKERS:-40}

cd "$REPO"
source "$VENV/bin/activate"
echo "host=$(hostname) repo=$(git describe --always --dirty) tasks=$TASKS runs=$*"

for NAME in "$@"; do
  case "$NAME" in
    N800_s0) RUN=$PHASE6/M_z16 ;;
    N800_s*) RUN=$PHASE6/M_z16_${NAME#N800_} ;;
    *)       RUN=$OUT/$NAME ;;
  esac
  mkdir -p "$OUT/$NAME"
  for T in $TASKS; do
    echo "start $NAME $T $(date +%T)"
    case "$T" in
      search) python -u -m src.discovery.search "$RUN" --device cpu --deg-triple 12 --deg-pair 12 \
                --out "$OUT/$NAME/search_deg12" > "$OUT/$NAME.search.log" 2>&1 ;;
      ctlall) python -u -m src.discovery.search "$RUN" --device cpu --deg-triple 12 --deg-pair 12 \
                --control-train all --out "$OUT/$NAME/search_deg12_ctlall" > "$OUT/$NAME.ctlall.log" 2>&1 ;;
      critpairs) python -u -m src.discovery.critical_pairs "$RUN" --rns-lines "$DATA/rns_critical_lines.npz" \
                --phase5 "$DATA/phase5_eos.csv" --workers "$WORKERS" --out "$OUT/$NAME/critical_pairs" \
                > "$OUT/$NAME.critpairs.log" 2>&1 ;;
    esac
    echo "done  $NAME $T exit=$? $(date +%T)"
  done
done
echo "all done $(date +%T)"
