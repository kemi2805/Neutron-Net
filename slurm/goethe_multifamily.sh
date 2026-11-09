#!/bin/bash
# Score a decoder trained on several families, family by family (ids FAMILY_...), on one CPU node:
#   FAMILIES="eos106 pqcd" REF=$D/frames_eos106_64x32.h5 sbatch slurm/goethe_multifamily.sh RUN_DIR...
# Per RUN and FAMILY (a prefix: "pqcd" takes pqcd_v1 and pqcd_v2 together):
#   search --family (degree 12)                          -> RUN/search_deg12_FAMILY/
#   decoded_frames --family; closed_forms fitted on REF, evaluated on decoded and RNS held-out stars
#                                                        -> RUN/decoded/, RUN/closed_forms_vs_ref_FAMILY/
# and, for families with Q_bar (IQ_FAMILY, default pqcd), iq_test --family -> RUN/iq_test_FAMILY/.
#SBATCH --job-name=nn-multifam
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/multifam-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
FAMILIES=${FAMILIES:-eos106 pqcd}
IQ_FAMILY=${IQ_FAMILY:-pqcd}
REF=${REF:?set REF, the frames file the closed forms are fitted on}
[ $# -ge 1 ] || { echo "give RUN_DIR..."; exit 2; }
cd "$REPO" && source "$VENV/bin/activate"
NJ=$(( $# * $(echo $FAMILIES | wc -w) ))
export PYTHONPATH=. OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-80} / NJ > 0 ? ${SLURM_CPUS_PER_TASK:-80} / NJ : 1 ))
echo "host=$(hostname) repo=$(git describe --always --dirty) families=$FAMILIES ref=$REF runs=$*"
for RUN in "$@"; do
  for F in $FAMILIES; do
    ( python -u -m src.discovery.search "$RUN" --family "$F" --deg-triple 12 --deg-pair 12 --device cpu \
          --out "$RUN/search_deg12_$F" > "$RUN/search_deg12_$F.log" 2>&1
      echo "[$RUN $F] search exit=$? $(date +%T)"
      python -u -m src.eval.decoded_frames "$RUN" --out-dir "$RUN/decoded" --family "$F" > "$RUN/decoded_$F.log" 2>&1 \
      && python -u -m src.discovery.closed_forms --frames "$REF" \
            --eval-frames "$RUN/decoded/decoded_heldout_$F.h5" "$RUN/decoded/rns_heldout_$F.h5" \
            --out "$RUN/closed_forms_vs_ref_$F" > "$RUN/closed_forms_vs_ref_$F.log" 2>&1
      echo "[$RUN $F] closed forms exit=$? $(date +%T)"
      if [ "$F" = "$IQ_FAMILY" ]; then
        python -u -m src.discovery.iq_test "$RUN" --family "$F" --device cpu > "$RUN/iq_test_$F.log" 2>&1
        echo "[$RUN $F] iq_test exit=$? $(date +%T)"
      fi ) &
  done
done
wait
echo "all finished $(date +%T)"
