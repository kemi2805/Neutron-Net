#!/bin/bash
# Network-free analyses (fits on the RNS frames: quad_scan, resolution_check, closed_form_quad, quad_search
# measure / compare, closed_forms) on one iboga node; submit from iota:
#   sbatch slurm/iboga_cpu.sh src.discovery.quad_scan --frames $DS/frames_pqcd_v1v2_64x32.h5 --out $N/quad_scan/x
# Environment: rns-qur (numpy, scipy, h5py, pandas). It has no PyTorch: anything that evaluates a decoder
# (search, quad_search latent, composition's latent part) cannot run here.
#SBATCH --job-name=nn-cpu
#SBATCH --partition=iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/nn-cpu-%j.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/rns-qur}
cd "$REPO" && source "$VENV/bin/activate"
T=${THREADS:-${SLURM_CPUS_PER_TASK:-20}}   # THREADS=1 for modules that run their own worker processes (engine)
export PYTHONPATH=. OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
echo "host=$(hostname) repo=$(git describe --always --dirty) python=$(python -V 2>&1) $(date +%F_%T)"
echo "cmd: python -m $*"
/usr/bin/time -v python -u -m "$@" 2> >(grep -E "Elapsed|Maximum resident|Traceback|Error|error" >&2)
rc=$?; echo "exit=$rc $(date +%T)"; exit $rc      # so that a job chained with afterok stops on a failure
