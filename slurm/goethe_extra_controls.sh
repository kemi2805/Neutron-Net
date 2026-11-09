#!/bin/bash
# src.discovery.extra_controls (dependence, twins, hgs) on several runs, all in parallel on one CPU node:
#   sbatch slurm/goethe_extra_controls.sh RUN_DIR...       -> RUN_DIR/extra_<kind>/
#SBATCH --job-name=nn-extra
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/extra-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
KINDS=${KINDS:-dependence twins hgs}
[ $# -ge 1 ] || { echo "give RUN_DIR..."; exit 2; }
cd "$REPO" && source "$VENV/bin/activate"
NJOBS=$(( $# * $(echo $KINDS | wc -w) ))
export PYTHONPATH=. OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-80} / NJOBS > 0 ? ${SLURM_CPUS_PER_TASK:-80} / NJOBS : 1 ))
echo "host=$(hostname) repo=$(git describe --always --dirty) kinds=$KINDS runs=$*"
for RUN in "$@"; do
  for K in $KINDS; do
    ( python -u -m src.discovery.extra_controls "$K" "$RUN" > "$RUN/extra_$K.log" 2>&1; echo "[$RUN $K] exit=$? $(date +%T)" ) &
  done
done
wait
echo "all finished $(date +%T)"
