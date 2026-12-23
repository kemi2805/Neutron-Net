#!/bin/bash
# Decoders with R_pc and C_TOV as output channels, trained on CPU nodes of iota (the latent check of
# R_pc(C, Ibar, chi), i.e. P023 of QURS_measurable.md). Same pipeline and settings as slurm/goethe_ctov.sh
# (configs/phase6_cpu.yaml, z = 16, 400 epochs, seeds 0-2, restart codes, latent score), one run per node:
#   sbatch --array=0-5 slurm/iota_cpu_train.sh          0-2: pQCD seeds 0-2, 3-5: EOS/106 seeds 0-2
#   STAGE=fit sbatch --array=0-5 slurm/iota_cpu_train.sh   after the training: test codes and the latent score
#   BENCH=1 sbatch --array=0 --time=00:20:00 slurm/iota_cpu_train.sh     only times training steps
# A run that hits the time limit continues from its last checkpoint (every 50 epochs) when submitted again.
# Frames: scripts/add_ctov_channel.py on the *_rpcirc_64x32.h5 files. Environment: a venv with CPU PyTorch.
#SBATCH --job-name=nn-rpc-train
#SBATCH --partition=itp,iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/rpc-train-%A_%a.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/neutron-net-cpu}
D=${D:-/mnt/rafast/miler/rns_grid/datasets}
W=${W:-/mnt/rafast/miler/neutron_net/phase7_round3/rpc_latent}
EPOCHS=${EPOCHS:-400}
U_MIN=${U_MIN:-0.45}
NAMES="M R Rp_Re chi Ibar TW M0_M C Qbar Rpc"
i=${SLURM_ARRAY_TASK_ID:-0}
pop=$([ "$i" -lt 3 ] && echo pqcd || echo eos106)
seed=$((i % 3))
data=$([ "$pop" = pqcd ] && echo "$D/frames_pqcd_v1v2_rpcirc_64x32_ctov.h5" || echo "$D/frames_eos106_rpcirc_64x32_ctov.h5")
run=$W/$pop/M_z16_s$seed
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20} CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES=
mkdir -p "$W/$pop"
echo "host=$(hostname) repo=$(git describe --always --dirty) $pop seed=$seed epochs=$EPOCHS $(date +%F_%T)"
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads(), flush=True)"
if [ -n "${BENCH:-}" ]; then
  python -u scripts/bench_train_step.py --config configs/phase6_cpu.yaml --data "$data" --latent 16
  exit $?
fi
# src.train with the sweep's settings (z = 16 is the config's). The sweep's own single-start code fits are left out:
# reinfer repeats them (start z = 0) next to the four restarts.
case "${STAGE:-train}" in
train)
  python -u -m src.train --config configs/phase6_cpu.yaml --data "$data" --seed "$seed" --epochs "$EPOCHS" \
      --device cpu --resume auto --out-dir "$run" ;;
fit)
  python -u -m src.eval.reinfer "$run" --out "${run}_ms4" --starts 4 --device cpu --workers ${SLURM_CPUS_PER_TASK:-20} \
  && python -u -m src.discovery.quad_search latent "${run}_ms4" --frames "$data" --u-min "$U_MIN" --names $NAMES \
      --device cpu --out "$W/quad_search/$pop/M_z16_s${seed}_ms4" ;;
esac
echo "exit=$? $(date +%F_%T)"
