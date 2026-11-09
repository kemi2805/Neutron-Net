#!/bin/bash
# The round-2 analyses on several runs, all in parallel on one CPU node of the test partition:
#   critical_pairs (relations on the critical line, R, j_Kep(C_TOV)), sequences (Krueger-Celato),
#   breaking (maps, spectra, EOS directions of the top triples of RUN/$SEARCH/search.json).
#   LINES=data/rns_critical_lines_pqcd_v1v2.npz PHASE5=data/phase5_pqcd_v1v2.csv \
#       [KINDS="critpairs sequences breaking"] [SEARCH=search_deg12_cheb] sbatch slurm/goethe_boundary.sh RUN_DIR...
#SBATCH --job-name=nn-boundary
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/work/astro/miler/neutron_net/logs/boundary-%j.out
set -uo pipefail
REPO=${REPO:-/work/astro/miler/codes/Neutron-Net-phase6}
VENV=${VENV:-/work/astro/miler/python-env/neutron-net-rocm}
D=/work/astro/miler/neutron_net
LINES=${LINES:?give LINES=rns_critical_lines.npz}
PHASE5=${PHASE5:?give PHASE5=phase5.csv}
KINDS=${KINDS:-critpairs sequences breaking}
SEARCH=${SEARCH:-search_deg12_cheb}
[ $# -ge 1 ] || { echo "give RUN_DIR..."; exit 2; }
case $LINES in /*) ;; *) LINES=$D/$LINES ;; esac
case $PHASE5 in /*) ;; *) PHASE5=$D/$PHASE5 ;; esac
cd "$REPO" && source "$VENV/bin/activate"
NCPU=${SLURM_CPUS_PER_TASK:-80}
NJOBS=$(( $# * $(echo $KINDS | wc -w) ))
PER=$(( NCPU / NJOBS > 0 ? NCPU / NJOBS : 1 ))
export PYTHONPATH=. OMP_NUM_THREADS=$PER
echo "host=$(hostname) repo=$(git describe --always --dirty) kinds=$KINDS lines=$LINES phase5=$PHASE5 runs=$*"
for RUN in "$@"; do
  for K in $KINDS; do
    case $K in
      critpairs) CMD=(python -u -m src.discovery.critical_pairs "$RUN" --rns-lines "$LINES" --phase5 "$PHASE5"
                      --workers "$PER") ;;
      sequences) CMD=(python -u -m src.discovery.sequences "$RUN" --device cpu) ;;
      breaking)  CMD=(python -u -m src.discovery.breaking "$RUN" --search "$RUN/$SEARCH/search.json" --device cpu) ;;
      *) echo "unknown kind $K"; continue ;;
    esac
    ( OMP_NUM_THREADS=$([ "$K" = critpairs ] && echo 1 || echo "$PER") "${CMD[@]}" > "$RUN/$K.log" 2>&1
      echo "[$RUN $K] exit=$? $(date +%T)" ) &
  done
done
wait
echo "all finished $(date +%T)"
