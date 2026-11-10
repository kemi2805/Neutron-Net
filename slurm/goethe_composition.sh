#!/bin/bash
# src.discovery.composition: is chi(T/W, Qbar) more than W/M(Ibar, chi) composed with Ibar(Qbar, chi)?
# Model-free on FRAMES (all EOS, and each family in FAMILIES), latent on each RUN_DIR:
#   FRAMES=$D/frames_pqcd_v1v2_64x32.h5 FAMILIES="pqcd_v1 pqcd_v2" OUT=$N/composition sbatch slurm/goethe_composition.sh RUN_DIR...
#SBATCH --job-name=nn-compose
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/compose-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
FRAMES=${FRAMES:?set FRAMES}
OUT=${OUT:?set OUT}
FAMILIES=${FAMILIES:-}
DEG=${DEG:-12}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-80}
echo "host=$(hostname) repo=$(git describe --always --dirty) frames=$FRAMES families=$FAMILIES runs=$*"
python -u -m src.discovery.composition --frames "$FRAMES" --family $FAMILIES --runs "$@" --deg "$DEG" --device cpu --out "$OUT"
echo "exit=$? $(date +%T)"
