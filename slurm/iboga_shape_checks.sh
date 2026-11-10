#!/bin/bash
# Second and third checks of the shape relations of PHASE7 §20.7 (network-free, one iboga node; submit from iota,
# `-p itp` when iboga is full): r_p/r_e(C, Ibar, chi) and R_p/R_e(C, Ibar, chi, W/M), with R_p/R_e(C, Ibar, T/W)
# as the reference.
#   1. coordinate radii (aux files) for the three-family frames and for the resolution variants,
#   2. one fit across EOS/106, pqcd_v1 and pqcd_v2, and fits of one family scored on another,
#   3. the RNS resolution check (151x301 against 201x401 and 101x201, and 1500 against 3000 table rows).
#SBATCH --job-name=nn-shape
#SBATCH --partition=iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/nn-shape-%j.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/rns-qur}
G=${G:-/mnt/rafast/miler/rns_grid}
DS=$G/datasets
AX=$DS/shape_aux
RC=$DS/rescheck
N=${OUT:-/mnt/rafast/miler/neutron_net/phase7_round3/shape}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
echo "host=$(hostname) repo=$(git describe --always --dirty) python=$(python -V 2>&1) $(date +%F_%T)"
mkdir -p "$AX" "$N"
run() { echo "== $(date +%T) python -m $*"; python -u -m "$@" || echo "FAILED: $*"; }

# 1. coordinate radii
F3=$DS/frames_eos106_pqcd_v1v2_64x32.h5
run src.discovery.shape_relations aux --frames $F3 --out $AX/aux_eos106_pqcd_v1v2_64x32.h5 \
    --run eos106=$G/eos106_64x32_dense pqcd_v1=$G/pqcd_v1_qbar_64x32_dense pqcd_v2=$G/pqcd_v2_64x32_dense
AUXARGS="--aux $DS/frames_pqcd_v1v2_64x32.h5=$AX/aux_pqcd_v1v2_64x32.h5 --aux $DS/frames_eos106_64x32.h5=$AX/aux_eos106_64x32.h5"
for f in pqcd_v1 pqcd_v2; do
    for v in r201 r101 d3000; do
        run src.discovery.shape_relations aux --frames $RC/frames_rescheck_${f}_$v.h5 --run $G/rescheck_${f}_$v \
            --out $AX/aux_rescheck_${f}_$v.h5
        AUXARGS="$AUXARGS --aux $RC/frames_rescheck_${f}_$v.h5=$AX/aux_rescheck_${f}_$v.h5"
    done
done
run src.discovery.shape_relations aux --frames $RC/frames_rescheck_eos106_r201.h5 --run $G/check_rns201x401 \
    --out $AX/aux_rescheck_eos106_r201.h5
AUXARGS="$AUXARGS --aux $RC/frames_rescheck_eos106_r201.h5=$AX/aux_rescheck_eos106_r201.h5"

# 2. between families
RELS="--rel rr:C,Ibar,chi@8 --rel rr:Ci,Ibar,chi@8 --rel Rp_Re:C,Ibar,chi,WM@8 --rel Rp_Re:C,Ibar,chi,WM@6 --rel Rp_Re:C,Ibar,TW@8"
PAIRS="--pair ALL:eos106 ALL:pqcd_v1 ALL:pqcd_v2 eos106:pqcd pqcd:eos106 pqcd_v1:pqcd_v2 pqcd_v2:pqcd_v1"
run src.discovery.shape_relations transfer --frames $F3 --aux $AX/aux_eos106_pqcd_v1v2_64x32.h5 --c-min 0.088 \
    $RELS $PAIRS --out $N/transfer_u045_c088
run src.discovery.shape_relations transfer --frames $F3 --aux $AX/aux_eos106_pqcd_v1v2_64x32.h5 \
    $RELS $PAIRS --out $N/transfer_u045

# 3. RNS resolution
RES="--rel rr:C,Ibar,chi@8 --rel rr:Ci,Ibar,chi@8 --rel Rp_Re:C,Ibar,chi,WM@8 --rel Rp_Re:C,Ibar,chi,WM@6 --rel Rp_Re:C,Ibar,TW@8"
run src.discovery.resolution_check --frames $DS/frames_pqcd_v1v2_64x32.h5 $AUXARGS $RES \
    --variant r201=$RC/frames_rescheck_pqcd_v1_r201.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_r201.h5:pqcd_v2_ \
    --variant r101=$RC/frames_rescheck_pqcd_v1_r101.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_r101.h5:pqcd_v2_ \
    --variant d3000=$RC/frames_rescheck_pqcd_v1_d3000.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_d3000.h5:pqcd_v2_ \
    --sequence r101:101 r201:201 --out $N/resolution_pqcd
run src.discovery.resolution_check --frames $DS/frames_eos106_64x32.h5 $AUXARGS $RES \
    --variant r201=$RC/frames_rescheck_eos106_r201.h5 --out $N/resolution_eos106
echo "done $(date +%T)"
