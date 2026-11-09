#!/bin/bash
# src.eval.reinfer (multi-start code inference) for several runs, one GPU each:
#   STARTS=4 sbatch --gres=gpu:N slurm/goethe_reinfer.sh RUN_DIR...     -> RUN_DIR_ms<STARTS>/
#SBATCH --job-name=nn-reinfer
#SBATCH --partition=gpu_test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/reinfer-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
STARTS=${STARTS:-4}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=.
echo "host=$(hostname) repo=$(git describe --always --dirty) starts=$STARTS runs=$*"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null)
i=0
for RUN in "$@"; do
  ( HIP_VISIBLE_DEVICES=$(( i % NGPU )) python -u -m src.eval.reinfer "$RUN" --out "${RUN}_ms${STARTS}" --starts "$STARTS" \
        > "${RUN}_ms${STARTS}.log" 2>&1; echo "[$RUN] exit=$? $(date +%T)" ) &
  i=$((i + 1))
  if [ $(( i % NGPU )) -eq 0 ]; then wait; fi
done
wait
echo "all finished $(date +%T)"
