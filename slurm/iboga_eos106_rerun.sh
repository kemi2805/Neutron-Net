#!/bin/bash
# The EOS/106 rerun with the column-37 RNS (eos106_rpcirc_64x32_dense: Q_bar and the circumferential-type polar
# radius), network-free, on one iboga/itp node; submit from iota after its frames and the three-family merge exist:
#   sbatch -p iboga,itp --dependency=afterok:<merge job> slurm/iboga_eos106_rerun.sh
#   1. coordinate radii of the new run (aux file),
#   2. the new frames against the old EOS/106 run (same EOSs and nodes; resolution_check machinery),
#   3. Test A: the four-observable relations with Qbar on EOS/106, and between EOS/106 and pQCD,
#   4. Test B: the circumferential-type axis ratio: input sets, published shape functions with their coefficients.
#SBATCH --job-name=nn-eos106-rerun
#SBATCH --partition=iboga
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=56G
#SBATCH --time=10:00:00
#SBATCH --output=/mnt/rafast/miler/neutron_net/logs/nn-eos106-rerun-%j.out
set -uo pipefail
REPO=${REPO:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
VENV=${VENV:-/mnt/rafast/miler/python-env/rns-qur}
G=${G:-/mnt/rafast/miler/rns_grid}
DS=$G/datasets
AX=$DS/shape_aux
N=${OUT:-/mnt/rafast/miler/neutron_net/phase7_round3/eos106_rerun}
RUN=$G/eos106_rpcirc_64x32_dense
NEW=$DS/frames_eos106_rpcirc_64x32.h5
OLD=$DS/frames_eos106_64x32.h5
M3=$DS/frames_eos106rp_pqcd_v1v2_64x32.h5
cd "$REPO" && source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
echo "host=$(hostname) repo=$(git describe --always --dirty) python=$(python -V 2>&1) $(date +%F_%T)"
mkdir -p "$AX" "$N"
run() { echo "== $(date +%T) python -m $*"; python -u -m "$@" || echo "FAILED: $*"; }

# 1. coordinate radii
run src.discovery.shape_relations aux --frames $NEW --run $RUN --out $AX/aux_eos106_rpcirc_64x32.h5

# 2. new against old, the same stars
run src.discovery.resolution_check --frames $OLD --variant new=$NEW \
    --rel chi:Ibar,TW@12 --rel WM:Ibar,chi@12 --rel Rp_Re:C,Ibar,TW@8 --rel M0_M:C,Ibar,Rp_Re@8 --rel chi:Ibar,TW,M0_M@8 \
    --out $N/compare_old_new

# 3. Test A
REL_A="--rel chi:Ibar,TW,Qbar --rel WM:Ibar,chi,Qbar --rel Ibar:chi,TW,Qbar --rel Ibar:chi,Qbar --rel Qbar:chi,Ibar --rel chi:Ibar,TW --rel WMQ:Ibar,chi"
run src.discovery.quad_scan --frames $NEW --deg 8 10 $REL_A --out $N/testA_eos106_own
run src.discovery.quad_scan --frames $M3 --deg 8 10 $REL_A \
    --transfer ALL:eos106 ALL:pqcd_v1 ALL:pqcd_v2 eos106:pqcd pqcd:eos106 pqcd_v1:pqcd_v2 pqcd_v2:pqcd_v1 \
    --out $N/testA_three_families
run src.discovery.closed_form_quad --frames $M3 --charts --families eos106 pqcd pqcd_v1 pqcd_v2 --mono-deg 5 \
    --out $N/testA_closed_form

# 4. Test B
run src.discovery.shape_relations fit --frames $NEW --aux $AX/aux_eos106_rpcirc_64x32.h5 --c-min 0.088 --out $N/testB_u045_c088
run src.discovery.shape_relations fit --frames $NEW --aux $AX/aux_eos106_rpcirc_64x32.h5 --u-min 0.2 --c-min 0.088 --out $N/testB_u02_c088
run src.discovery.shape_relations fit --frames $NEW --aux $AX/aux_eos106_rpcirc_64x32.h5 --out $N/testB_u045
echo "done $(date +%T)"
