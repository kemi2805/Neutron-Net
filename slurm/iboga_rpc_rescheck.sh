#!/bin/bash
# RNS resolution check of the circumferential-type axis-ratio relations R_pc(...) (PHASE7 §25.2), one iboga/itp node.
# The variant runs and their frames come from slurm/submit_rpc_rescheck.sh, which also submits this job:
#   the 20 pQCD check EOSs of §20.2 (10 per family) with the RNS that prints column 37 (R_p_circ) at 101x201 and
#   201x401, and at 151x301 with 3000-row tables; the 20 EOS/106 check EOSs at 101x201 and 201x401.
# Every relation is fitted once on the production train EOSs (151x301, 1500 rows) and evaluated on the same stars
# of each run (src/discovery/resolution_check.py).
#SBATCH --job-name=nn-rpc-res
#SBATCH --partition=iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/nn-rpc-res-%j.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/rns-qur}
DS=/mnt/rafast/miler/rns_grid/datasets
RC=$DS/rescheck
N=${OUT:-/mnt/rafast/miler/neutron_net/phase7_round3/rpc_resolution}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
echo "host=$(hostname) repo=$(git describe --always --dirty) python=$(python -V 2>&1) $(date +%F_%T)"
mkdir -p "$N"
run() { echo "== $(date +%T) python -m $*"; python -u -m "$@" || echo "FAILED: $*"; }

# the catalog's R_pc relations with measurable inputs (QURS_measurable.md), the conversion from the proper ratio,
# the sharpest non-measurable one, and R_p/R_e(C, Ibar, T/W) as the reference checked before (§20.5)
REL="--rel Rpc:C,sigma@12 --rel Rpc:chi,C,sigma@8 --rel Rpc:C,Ibar,chi@8 --rel Rpc:Ibar,C,sigma@8
     --rel Rpc:chi,C,Qbar@8 --rel Rpc:chi,Qbar,sigma@8 --rel Rpc:chi,C,Qbar,sigma@6
     --rel Rpc:C,Ibar,chi,WM@8 --rel Rpc:Rp_Re,C@8 --rel Rp_Re:C,Ibar,TW@8"

v() { echo "$RC/frames_rescheck_rpc_$1.h5${2:+:$2}"; }
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $DS/frames_pqcd_v1v2_rpcirc_64x32.h5 $REL \
    --variant "r201=$(v pqcd_v1_r201 pqcd_v1_),$(v pqcd_v2_r201 pqcd_v2_)" \
    --variant "r101=$(v pqcd_v1_r101 pqcd_v1_),$(v pqcd_v2_r101 pqcd_v2_)" \
    --variant "d3000=$(v pqcd_v1_d3000 pqcd_v1_),$(v pqcd_v2_d3000 pqcd_v2_)" \
    --sequence r101:101 r201:201 --out $N/pqcd
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $DS/frames_eos106_rpcirc_64x32.h5 $REL \
    --variant "r201=$(v eos106_r201)" --variant "r101=$(v eos106_r101)" \
    --sequence r101:101 r201:201 --out $N/eos106
echo "done $(date +%T)"
