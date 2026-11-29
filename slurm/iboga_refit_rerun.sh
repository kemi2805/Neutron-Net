#!/bin/bash
# The RNS resolution checks of PHASE7 §20.2, §20.5 and §20.8 rerun with the refit of resolution_check (each relation
# fitted anew in each run on the check EOSs; §25.2), one iboga node, network-free; submit from iota.
#   A. the same inputs as before (production frames, variant runs, aux files and relations of the three sections):
#      the fixed-fit tables must come out as in the reports, the refit tables are new;
#   B. EOS/106 on the quadrupole-fixed production frames (§20.10) against the 101x201 and 201x401 runs of the same
#      20 EOS/106 check EOSs from the R_pc check (§25.2): the second side of the sequence for EOS/106, which the
#      §20.5 and §20.8 checks did not have, and the first resolution check of the Qbar relations of §20.2 outside pQCD.
#SBATCH --job-name=nn-refit
#SBATCH --partition=iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/nn-refit-%j.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/rns-qur}
G=/mnt/rafast/miler/rns_grid
DS=$G/datasets
RC=$DS/rescheck
AX=$DS/shape_aux
N=${OUT:-/mnt/rafast/miler/neutron_net/phase7_round3/refit_rerun}
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
echo "host=$(hostname) repo=$(git describe --always --dirty) python=$(python -V 2>&1) $(date +%F_%T)"
mkdir -p "$N"
run() { echo "== $(date +%T) python -m $*"; python -u -m "$@" || echo "FAILED: $*"; }

FOUR="--rel chi:Ibar,TW,Qbar@10 --rel WM:Ibar,chi,Qbar@10 --rel Ibar:chi,TW,Qbar@10 --rel chi:Ibar,TW@12
      --rel WM:Ibar,chi@12 --rel Ibar:Qbar,chi@12 --rel chi:TW,Qbar@12 --rel WMQ:Ibar,chi@5 --rel WMQ:Ibar,chi@6"
RPRE="--rel Rp_Re:C,Ibar,TW@8 --rel M0_M:C,Ibar,Rp_Re@8 --rel M0_M:Rp_Re,Ibar,TW@8 --rel M0_M:Rp_Re,TW,Qbar@8
      --rel Rp_Re:C,Qbar,TW@8 --rel chi:Ibar,TW,Qbar@10 --rel Rp_Re:C,TW@12"
SHAPE="--rel rr:C,Ibar,chi@8 --rel rr:Ci,Ibar,chi@8 --rel Rp_Re:C,Ibar,chi,WM@8 --rel Rp_Re:C,Ibar,chi,WM@6
       --rel Rp_Re:C,Ibar,TW@8"

# A. pQCD: the 20 check EOSs of §20.2 at 101x201, 201x401 and with 3000-row tables
PQ="$DS/frames_pqcd_v1v2_64x32.h5"
PV=""
AUXP="--aux $PQ=$AX/aux_pqcd_v1v2_64x32.h5"
for v in r201 r101 d3000; do
    PV="$PV --variant $v=$RC/frames_rescheck_pqcd_v1_$v.h5:pqcd_v1_,$RC/frames_rescheck_pqcd_v2_$v.h5:pqcd_v2_"
    for f in pqcd_v1 pqcd_v2; do AUXP="$AUXP --aux $RC/frames_rescheck_${f}_$v.h5=$AX/aux_rescheck_${f}_$v.h5"; done
done
SEQ="--sequence r101:101 r201:201"
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $PQ $FOUR $PV $SEQ --out $N/s20_2_pqcd
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $PQ $RPRE $PV $SEQ --out $N/s20_5_pqcd
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $PQ $AUXP $SHAPE $PV $SEQ --out $N/s20_8_pqcd

# A. EOS/106 as before (201x401 only, no extrapolation)
EQ="$DS/frames_eos106_64x32.h5"
AUXE="--aux $EQ=$AX/aux_eos106_64x32.h5 --aux $RC/frames_rescheck_eos106_r201.h5=$AX/aux_rescheck_eos106_r201.h5"
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $EQ $RPRE --variant r201=$RC/frames_rescheck_eos106_r201.h5 \
    --out $N/s20_5_eos106
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $EQ $AUXE $SHAPE --variant r201=$RC/frames_rescheck_eos106_r201.h5 \
    --out $N/s20_8_eos106

# B. EOS/106 with both sides of the sequence (quadrupole-fixed RNS with column 37)
ER="$DS/frames_eos106_rpcirc_64x32.h5"
AUXR="--aux $ER=$AX/aux_eos106_rpcirc_64x32.h5"
for v in r101 r201; do
    run src.discovery.shape_relations aux --frames $RC/frames_rescheck_rpc_eos106_$v.h5 \
        --run $G/rescheck_rpc_eos106_$v --out $AX/aux_rescheck_rpc_eos106_$v.h5
    AUXR="$AUXR --aux $RC/frames_rescheck_rpc_eos106_$v.h5=$AX/aux_rescheck_rpc_eos106_$v.h5"
done
EV="--variant r201=$RC/frames_rescheck_rpc_eos106_r201.h5 --variant r101=$RC/frames_rescheck_rpc_eos106_r101.h5"
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $ER $FOUR $EV $SEQ --out $N/s20_2_eos106_seq
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $ER $RPRE $EV $SEQ --out $N/s20_5_eos106_seq
# shellcheck disable=SC2086
run src.discovery.resolution_check --frames $ER $AUXR $SHAPE $EV $SEQ --out $N/s20_8_eos106_seq
echo "done $(date +%T)"
