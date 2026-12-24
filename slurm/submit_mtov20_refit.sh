#!/bin/bash
# The catalogue of QURs with measurable inputs (QURS_measurable.md, PHASE7 §25) refitted on every pQCD EOS with
# M_TOV >= 2.0 Msun, and the errors of the old and the new fits by M_TOV (§31). Run on iota from the repository, after
# Something_with_rns/slurm/submit_low_families.sh:      bash slurm/submit_mtov20_refit.sh MERGE_JOB
# Same settings as jobs 106210 / 106211 and the short formulas of meas_rpc_v2; EOS/106 keeps its engine run.
set -euo pipefail
M=${1:?job id of the merge}
D=/mnt/rafast/miler/rns_grid/datasets; N=/mnt/rafast/miler/neutron_net/phase7_round3
Q=$D/frames_pqcd_mtov20_rpcirc_64x32.h5; A=$D/frames_eos106rp_pqcd_mtov20_64x32.h5
export THREADS=1
sub() { sbatch --parsable -p iboga,itp --nice=1000 -c 12 --mem=56G -t "$1" -J "$2" -d "afterok:$3" slurm/iboga_cpu.sh "${@:4}"; }
e=$(sub 06:00:00 nn-m20-eng "$M" src.discovery.engine --frames $Q --names M R Rp_Re chi Ibar TW M0_M C Qbar Rpc sigma --inputs measurable \
    --sizes 3 4 5 --m-max 2 --pair pqcd_v1:pqcd_v2 pqcd_v2:pqcd_v1 pqcd_v1:pqcd_low1 pqcd_v2:pqcd_low2 --workers 12 --out $N/engine/meas_pqcd_mtov20)
f=$(sub 03:00:00 nn-m20-form "$e" src.discovery.formulas --frames $A --catalog pqcd=$N/engine/meas_pqcd_mtov20 eos106=$N/engine/meas_eos106 \
    --workers 12 --out $N/formulas/meas_mtov20_v1)
s=$(sub 03:00:00 nn-m20-short "$f" src.discovery.short_formulas --frames $A --v1 $N/formulas/meas_mtov20_v1/formulas.json --workers 12 \
    --max-train 80000 --out $N/formulas/meas_mtov20_v2)
g=$(sub 02:00:00 nn-m20-grp "$s" src.discovery.mtov_groups --frames $A --old $N/formulas/meas_rpc_v2/short_formulas.json \
    --new $N/formulas/meas_mtov20_v2/short_formulas.json --workers 12 --out $N/mtov20/groups)
echo "engine $e, formulas $f, short formulas $s, groups $g"
