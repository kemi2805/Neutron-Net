#!/bin/bash
# Checks 2 of the engine's new candidates (PHASE7 §23), network-free, one iboga/itp node; submit from iota:
#   sbatch -p iboga,itp slurm/iboga_candidates_check.sh
#   1. between populations: fitted on one of EOS/106, pqcd_v1, pqcd_v2 (or all), scored on another,
#   2. RNS resolution: the 20 pQCD check EOSs at 201x401, 101x201 and with 3000-row tables; the 20 EOS/106 ones at 201x401.
# Candidates: M0/M(C, chi, Ibar, T/W) and R_p/R_e(C, Ibar, chi, Qbar); references M0/M(C, Ibar, T/W) and R_p/R_e(C, Ibar, T/W).
#SBATCH --job-name=nn-cand
#SBATCH --partition=iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/nn-cand-%j.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/rns-qur}
DS=/mnt/rafast/miler/rns_grid/datasets
RC=$DS/rescheck
M3=$DS/frames_eos106rp_pqcd_v1v2_64x32.h5
N=${OUT:-/mnt/rafast/miler/neutron_net/phase7_round3/candidates}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
echo "host=$(hostname) repo=$(git describe --always --dirty) python=$(python -V 2>&1) $(date +%F_%T)"
mkdir -p "$N"
run() { echo "== $(date +%T) python -m $*"; python -u -m "$@" || echo "FAILED: $*"; }
PAIRS="ALL:eos106 ALL:pqcd_v1 ALL:pqcd_v2 eos106:pqcd pqcd:eos106 pqcd_v1:pqcd_v2 pqcd_v2:pqcd_v1"

# 1. between populations
run src.discovery.shape_relations transfer --frames $M3 \
    --rel M0_M:C,chi,Ibar,TW@6 --rel Rp_Re:C,Ibar,chi,Qbar@6 --rel M0_M:C,Ibar,TW@8 --rel Rp_Re:C,Ibar,TW@8 \
    --pair $PAIRS --out $N/transfer_deg6
run src.discovery.shape_relations transfer --frames $M3 --rel M0_M:C,chi,Ibar,TW@8 \
    --pair ALL:eos106 ALL:pqcd_v1 eos106:pqcd pqcd:eos106 --out $N/transfer_deg8
run src.discovery.shape_relations transfer --frames $M3 --u-min 0.2 --rel M0_M:C,chi,Ibar,TW@6 \
    --pair ALL:eos106 ALL:pqcd_v1 ALL:pqcd_v2 eos106:pqcd pqcd:eos106 --out $N/transfer_deg6_u02

# 2. RNS resolution
REL="--rel M0_M:C,chi,Ibar,TW@6 --rel M0_M:C,chi,Ibar,TW@8 --rel M0_M:C,Ibar,TW@8 --rel Rp_Re:C,Ibar,TW@8"
run src.discovery.resolution_check --frames $DS/frames_pqcd_v1v2_64x32.h5 $REL \
    --rel Rp_Re:C,Ibar,chi,Qbar@6 --rel Rp_Re:C,Ibar,chi,Qbar@8 \
    --variant r201=$RC/frames_rescheck_pqcd_v1_r201.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_r201.h5:pqcd_v2_ \
    --variant r101=$RC/frames_rescheck_pqcd_v1_r101.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_r101.h5:pqcd_v2_ \
    --variant d3000=$RC/frames_rescheck_pqcd_v1_d3000.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_d3000.h5:pqcd_v2_ \
    --sequence r101:101 r201:201 --out $N/resolution_pqcd
run src.discovery.resolution_check --frames $DS/frames_eos106_64x32.h5 $REL \
    --variant r201=$RC/frames_rescheck_eos106_r201.h5 --out $N/resolution_eos106
echo "done $(date +%T)"
