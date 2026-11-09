#!/bin/bash
# Check 3 of the triple-check rule on Goethe (CPU): decoders trained on one family, scored with the
# same tools as the RNS data.
#
#   REF=$D/frames_eos106_64x32.h5 sbatch --dependency=afterok:<training job> slurm/goethe_check3.sh RUN_DIR...
#
# For every RUN_DIR (a trained auto-decoder from slurm/goethe_phase6.sh):
#   1. the search with the converged model-free control (src.discovery.search, degree 12)
#      -> RUN_DIR/search_deg12/;
#   2. the held-out test predictions as frames, with the RNS frames of the same stars
#      (src.eval.decoded_frames) -> RUN_DIR/decoded/{decoded,rns}_heldout.h5;
#   3. the closed forms fitted on REF (the other family) and evaluated on both files
#      (src.discovery.closed_forms --eval-frames) -> RUN_DIR/closed_forms_vs_ref/:
#      transfer bias and scatter, decoder against RNS on identical stars.
# Once, on the first RUN_DIR's training frames: the closed forms fitted on that family itself and
# evaluated on REF -> $(dirname RUN_DIR)/closed_forms_own/.
#SBATCH --job-name=nn-check3
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/check3-%j.out
set -uo pipefail

REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
REF=${REF:?set REF, the frames file of the other family (e.g. frames_eos106_64x32.h5)}
[ $# -ge 1 ] || { echo "give RUN_DIR..."; exit 2; }

cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH=. OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-80} / $# ))
echo "host=$(hostname) repo=$(git describe --always --dirty) ref=$REF runs=$*"

for RUN in "$@"; do
  (
    echo "[$RUN] start $(date +%T)"
    python -u -m src.discovery.search "$RUN" --deg-triple 12 --deg-pair 12 --device cpu \
        --out "$RUN/search_deg12" > "$RUN/search_deg12.log" 2>&1
    echo "[$RUN] search exit=$? $(date +%T)"
    python -u -m src.eval.decoded_frames "$RUN" --out-dir "$RUN/decoded" > "$RUN/decoded.log" 2>&1 \
    && python -u -m src.discovery.closed_forms --frames "$REF" \
        --eval-frames "$RUN/decoded/decoded_heldout.h5" "$RUN/decoded/rns_heldout.h5" \
        --out "$RUN/closed_forms_vs_ref" > "$RUN/closed_forms_vs_ref.log" 2>&1
    echo "[$RUN] closed forms exit=$? $(date +%T)"
  ) &
done
FIRST=$1
OWN=$(python -c "import sys; from src.train import load_model; print(load_model(sys.argv[1] + '/last.pt')[1]['config']['data']['path'])" "$FIRST")
python -u -m src.discovery.closed_forms --frames "$OWN" --eval-frames "$REF" \
    --out "$(dirname "$FIRST")/closed_forms_own" > "$(dirname "$FIRST")/closed_forms_own.log" 2>&1
echo "closed forms on $OWN exit=$? $(date +%T)"
wait
echo "all finished $(date +%T)"
