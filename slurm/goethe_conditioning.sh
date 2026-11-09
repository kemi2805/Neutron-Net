#!/bin/bash
# scripts/control_conditioning.py on one CPU node:  sbatch slurm/goethe_conditioning.sh
#SBATCH --job-name=nn-cond
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/conditioning-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
D=${D:-/work/astro/miler/neutron_net/data}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-40}
echo "host=$(hostname) repo=$(git describe --always --dirty)"
python -u scripts/control_conditioning.py --ref $D/frames_eos106_64x32.h5 --pqcd $D/frames_pqcd_v1v2_64x32.h5 \
    --old-v1 $D/frames_pqcd_v1_64x32.h5 2>&1 | grep -v kfd
