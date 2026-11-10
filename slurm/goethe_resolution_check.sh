#!/bin/bash
# src.discovery.resolution_check: the four-observable relations on pQCD EOSs rerun at other RNS resolutions.
# Variant frames (10 EOSs per family and variant) come from iota (Something_with_rns, iboga_phase45.sh):
#   FRAMES=$D/frames_pqcd_v1v2_64x32.h5 V=$D/rescheck OUT=$N/resolution_check sbatch slurm/goethe_resolution_check.sh
# expects $V/frames_rescheck_pqcd_v{1,2}_{r201,r101,d3000}.h5
#SBATCH --job-name=nn-rescheck
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/rescheck-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
FRAMES=${FRAMES:?set FRAMES}
V=${V:?set V}
OUT=${OUT:?set OUT}
U_MIN=${U_MIN:-0.45}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-40}
echo "host=$(hostname) repo=$(git describe --always --dirty) frames=$FRAMES variants=$V u_min=$U_MIN"
args=()
for v in r201 r101 d3000; do
  args+=(--variant "$v=$V/frames_rescheck_pqcd_v1_$v.h5:pqcd_v1_,$V/frames_rescheck_pqcd_v2_$v.h5:pqcd_v2_")
done
python -u -m src.discovery.resolution_check --frames "$FRAMES" "${args[@]}" --sequence r101:101 r201:201 \
    --mid 151 --u-min "$U_MIN" --out "$OUT"
echo "exit=$? $(date +%T)"
