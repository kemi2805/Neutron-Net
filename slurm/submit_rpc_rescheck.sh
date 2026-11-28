#!/bin/bash
# Submit the whole R_pc resolution check from iota (PHASE7 §25.2):
#   bash slurm/submit_rpc_rescheck.sh
# 1. build RNS (source with column 37, Something_with_rns d2ad4c5) at 101x201 and 201x401 with the production
#    flags, plus 151x301 once more: its binary must be identical to the production build_iboga/rns;
# 2. one grid run per family and variant (rns_driver.grid.run --only, as in §20.2), finalize, frames and Phase 5;
# 3. slurm/iboga_rpc_rescheck.sh on the frames.
# Nothing existing is overwritten: new build_iboga_rpc_* directories, rescheck_rpc_* runs and frames.
set -euo pipefail
SR=${SR:-/mnt/rafast/miler/codes/Something_with_rns-prod}
NN=${NN:-/mnt/rafast/miler/codes/Neutron-Net-v2latent}
RG=/mnt/rafast/miler/rns_grid
DS=$RG/datasets/rescheck
EOS=/mnt/rafast/miler/EOS
LOG=$RG/slurm_logs
P=${PART:-iboga}

V1="SMP00014 SMP00161 SMP00375 SMP00485 SMP00677 SMP00860 SMP00866 SMP00877 SMP00926 SMP00995"
V2="SMP00014 SMP00200 SMP00417 SMP00581 SMP00612 SMP00822 SMP00969 SMP00973 SMP00992 SMP00995"
G106="EOS10202 EOS4597 EOS78743 EOS79202 EOS79622 EOS80130 EOS80542 EOS81000 EOS81405 EOS81793
      EOS82237 EOS82648 EOS83048 EOS83518 EOS84047 EOS84477 EOS84864 EOS85339 EOS85753 EOS86175"

for d in build_iboga_rpc_101x201 build_iboga_rpc_201x401 build_iboga_rpc_151x301; do
  if [ -e "$SR/$d" ]; then echo "$SR/$d exists: stopping"; exit 1; fi
done

build=$(sbatch --parsable -p "$P" -c 2 --mem=4G --time=00:30:00 -J rns-build-rpc -o "$LOG/rns-build-rpc-%j.out" --wrap "
set -euo pipefail; cd $SR; export OPT='-O3 -march=broadwell'
OUT=build_iboga_rpc_101x201 scripts/build_rns.sh 101 201
OUT=build_iboga_rpc_201x401 scripts/build_rns.sh 201 401
OUT=build_iboga_rpc_151x301 scripts/build_rns.sh 151 301
a=\$(sed -n 's/^PATCHED_BINARY_SHA256=//p' build_iboga/rns.meta); b=\$(sed -n 's/^PATCHED_BINARY_SHA256=//p' build_iboga_rpc_151x301/rns.meta)
echo \"production 151x301 \$a\"; echo \"rebuilt    151x301 \$b\"
[ \"\$a\" = \"\$b\" ] || { echo 'rebuild differs from the production binary: stopping'; exit 1; }
for b in build_iboga build_iboga_rpc_101x201 build_iboga_rpc_201x401; do
  echo \"== \$b\"; \$b/rns -f source/rns.v1.1d/eos/eosC -t model -e 2e15 -r 0.7 -p 5 | tail -1 | wc -w || true
  \$b/rns -f source/rns.v1.1d/eos/eosC -t model -e 2e15 -r 0.7 -p 5 | tail -1 | awk '{print \"M\", \$2, \"col37\", \$37}' || true
done")
echo "build $build"

frames_jobs=()
submit() {  # name eos_dir build cpus extra-args... -- eos list
  local name=$1 dir=$2 bld=$3 c=$4; shift 4
  local extra=(); while [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
  local out=$RG/rescheck_rpc_$name
  if [ -e "$out" ]; then echo "$out exists: stopping"; exit 1; fi
  local g f p
  g=$(cd "$SR" && EOS_DIR=$dir OUT=$out RNS_BUILD=$bld sbatch --parsable -p "$P" -c "$c" --mem=$((c * 28 / 10))G \
      --array=0 -J "rns-rpc-$name" --dependency=afterok:$build slurm/iboga_grid_array.sh --only "$@" "${extra[@]}")
  f=$(cd "$SR" && REPO=$SR OUT=$out sbatch --parsable -p "$P" -c "$c" --mem=$((c * 28 / 10))G -J "rns-fin-$name" \
      -o "$LOG/rns-fin-rpc-$name-%j.out" --dependency=afterok:$g slurm/calea_finalize.sh)
  p=$(cd "$SR" && RUN=$out NAME=rescheck_rpc_$name DS=$DS sbatch --parsable -p "$P" -c "$c" \
      --mem=$((c * 28 / 10))G -J "rns-p45-$name" --dependency=afterok:$f slurm/iboga_phase45.sh)
  echo "$name: grid $g finalize $f frames $p"
  frames_jobs+=("$p")
}
# shellcheck disable=SC2086
{
submit pqcd_v1_r101  $EOS/pqcd_v1/tables build_iboga_rpc_101x201 10 -- $V1
submit pqcd_v1_r201  $EOS/pqcd_v1/tables build_iboga_rpc_201x401 10 -- $V1
submit pqcd_v1_d3000 $EOS/pqcd_v1/tables build_iboga 10 --densify 3000 -- $V1
submit pqcd_v2_r101  $EOS/pqcd_v2/tables build_iboga_rpc_101x201 10 -- $V2
submit pqcd_v2_r201  $EOS/pqcd_v2/tables build_iboga_rpc_201x401 10 -- $V2
submit pqcd_v2_d3000 $EOS/pqcd_v2/tables build_iboga 10 --densify 3000 -- $V2
submit eos106_r101   $EOS/106 build_iboga_rpc_101x201 20 -- $G106
submit eos106_r201   $EOS/106 build_iboga_rpc_201x401 20 -- $G106
}
dep=$(IFS=:; echo "${frames_jobs[*]}")
a=$(cd "$NN" && sbatch --parsable -p "$P" --dependency=afterok:$dep slurm/iboga_rpc_rescheck.sh)
echo "analysis $a"
