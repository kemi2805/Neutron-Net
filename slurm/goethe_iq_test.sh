#!/bin/bash
# src.discovery.iq_test on several runs (frames with Q_bar), in parallel on one CPU node:
#   sbatch slurm/goethe_iq_test.sh RUN_DIR...        -> RUN_DIR/iq_test/
#SBATCH --job-name=nn-iq
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/iq-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
[ $# -ge 1 ] || { echo "give RUN_DIR..."; exit 2; }
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-80} / $# ))
echo "host=$(hostname) repo=$(git describe --always --dirty) runs=$*"
for RUN in "$@"; do
  ( python -u -m src.discovery.iq_test "$RUN" --device cpu > "$RUN/iq_test.log" 2>&1; echo "[$RUN] exit=$? $(date +%T)" ) &
done
wait
echo "all finished $(date +%T)"
