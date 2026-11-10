#!/bin/bash
# src.discovery.quad_search: does the latent predict the tightest sets of four observables before any fit?
#   STEP=latent  POP=pqcd|eos106 sbatch slurm/goethe_quad_search.sh     # decoders only; commit the output first
#   STEP=measure POP=pqcd|eos106 sbatch slurm/goethe_quad_search.sh     # then the fits on the RNS frames
#   STEP=compare POP=pqcd|eos106 sbatch slurm/goethe_quad_search.sh
#SBATCH --job-name=nn-quadsearch
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/quadsearch-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
D=/work/astro/miler/neutron_net/data
N=${N:-/work/astro/miler/neutron_net/phase7_round3/quad_search}
STEP=${STEP:?latent, measure or compare}
POP=${POP:?pqcd or eos106}
U_MIN=${U_MIN:-0.45}
case $POP in
  pqcd)   FRAMES=$D/frames_pqcd_v1v2_64x32.h5; RUNS=/work/astro/miler/neutron_net/phase6_pqcd ;;
  eos106) FRAMES=$D/frames_eos106_64x32.h5;    RUNS=/work/astro/miler/neutron_net/phase6 ;;
  *) echo "POP=$POP?"; exit 2 ;;
esac
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
echo "host=$(hostname) repo=$(git describe --always --dirty) step=$STEP pop=$POP frames=$FRAMES u_min=$U_MIN $(date +%F_%T)"
case $STEP in
  latent)
    for s in M_z16_ms4 M_z16_s1_ms4 M_z16_s2_ms4; do
      python -u -m src.discovery.quad_search latent "$RUNS/$s" --frames "$FRAMES" --u-min "$U_MIN" --device cpu \
          --out "$N/$POP/$s" 2>&1 | grep --line-buffered -v "(null): No such file"
    done ;;
  measure)
    python -u -m src.discovery.quad_search measure --frames "$FRAMES" --u-min "$U_MIN" --deg "${DEG:-8}" \
        --out "$N/$POP" 2>&1 | grep --line-buffered -v "(null): No such file" ;;
  compare)
    python -u -m src.discovery.quad_search compare --measured "$N/$POP/measured.json" \
        --latent "$N/$POP"/M_z16*_ms4/latent.json --out "$N/$POP" 2>&1 | grep --line-buffered -v "(null): No such file" ;;
esac
echo "exit=$? $(date +%T)"
