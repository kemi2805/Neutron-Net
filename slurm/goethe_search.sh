#!/bin/bash
# The Phase 7 search (src.discovery.search, degree-12 control) on several trained runs, in parallel on one
# CPU node of the test partition:
#   TAG=search_deg12_cheb [DEG=12] [FAMILY=eos106] sbatch slurm/goethe_search.sh RUN_DIR...      -> RUN_DIR/$TAG/
# FAMILY scores one family of a multi-family decoder (search --family).
#SBATCH --job-name=nn-search
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/search-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
TAG=${TAG:-search_deg12}
DEG=${DEG:-12}
FAM_ARGS=()
[ -n "${FAMILY:-}" ] && FAM_ARGS=(--family "$FAMILY")
[ $# -ge 1 ] || { echo "give RUN_DIR..."; exit 2; }

cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-80} / $# ))
echo "host=$(hostname) repo=$(git describe --always --dirty) tag=$TAG runs=$*"
for RUN in "$@"; do
  ( python -u -m src.discovery.search "$RUN" --deg-triple "$DEG" --deg-pair "$DEG" --device cpu "${FAM_ARGS[@]}" --out "$RUN/$TAG" \
        > "$RUN/$TAG.log" 2>&1
    echo "[$RUN] exit=$? $(date +%T)" ) &
done
wait
echo "all finished $(date +%T)"
