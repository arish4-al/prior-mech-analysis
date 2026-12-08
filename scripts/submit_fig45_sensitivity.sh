#!/bin/bash
# Fig 4.5 stim / choice / act-prior sensitivity chain on ORCD:
#   stage A shards -> stack A + select (afterok) -> stage B shards -> stack B + compare
#
#   bash scripts/submit_fig45_sensitivity.sh
#
# Needs: data/fig45/cell_types.npy in the repo (fig45_define_cell_types.py save,
# with stimint / rm22-rm28 / integrator / move_all), manifold/insertion_cache
# and bwm_tables/trials.pqt under ONE_CACHE_DIR.
#
# Default partition mit_preemptable with --requeue (compute shards resume from their acc checkpoint).
# Override: N_SHARDS=8 MEM_SHARD=8G PARTITION=pi_fiete Q=0.05 \
#   bash scripts/submit_fig45_sensitivity.sh
#
# One extra stage only (no A / select), with its cell-type file:
#   ONLY_STAGE=BS OUT=<new dir> CELL_TYPES_B=<select output> bash scripts/submit_fig45_sensitivity.sh
#   ONLY_STAGE=CS OUT=<new dir> CELL_TYPES_B=data/fig45/cell_types_cm_choice_p01.npy
#   ONLY_STAGE=CL OUT=<new dir> CELL_TYPES_B=data/fig45/cell_types_cm_clusters.npy \
#     bash scripts/submit_fig45_sensitivity.sh
#   ONLY_STAGE=RM N_SHARDS_B=20 OUT=<new dir> CELL_TYPES_B=data/fig45/cell_types_rm100.npy \
#     bash scripts/submit_fig45_sensitivity.sh
#   (all 100 rastermap clusters as regions; shards split the clusters; stack runs select-rm)
#   ONLY_STAGE=SP N_SHARDS_B=8 OUT=<new dir> CELL_TYPES_B=data/fig45/cell_types_seq_pass.npy  (pass-types first)
#   ONLY_STAGE=SO N_SHARDS_B=8 OUT=<new dir> CELL_TYPES_B=data/fig45/cell_types_oddeven_pass.npy  (pass-types --stage SO first)
#   ONLY_STAGE=RS N_SHARDS_B=20 OUT=<the RM dir> CELL_TYPES_B=data/fig45/cell_types_rm100.npy \
#     bash scripts/submit_fig45_sensitivity.sh
#   (S_stim_cb per cluster, stim L vs R within choice x act prior, 0-150 ms; then
#    select-rm / fig45-rm --s-test S_stim_cb locally)
# (S_ONLY=1 is ONLY_STAGE=BS.)

set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/int-brain-lab/prior-mech-analysis}"
cd "$REPO_DIR"

ONE_CACHE_DIR="${ONE_CACHE_DIR:-/orcd/data/fiete/001/om2/arily/int-brain-lab/ONE/alyx}"
OUT="${OUT:-$ONE_CACHE_DIR/dmn/res/fig45/cvTrue/sensitivity}"
CELL_TYPES="${CELL_TYPES:-$REPO_DIR/data/fig45/cell_types.npy}"
N_SHARDS="${N_SHARDS:-8}"
N_SHARDS_B="${N_SHARDS_B:-4}"
MEM_SHARD="${MEM_SHARD:-8G}"
MEM_STACK="${MEM_STACK:-16G}"
CPUS_SHARD="${CPUS_SHARD:-2}"
NRAND="${NRAND:-2000}"
PRIOR="${PRIOR:-act}"
Q="${Q:-0.05}"
PARTITION="${PARTITION:-mit_preemptable}"  # sbatch_defaults.sh adds --requeue
# shellcheck disable=SC1091
source "$REPO_DIR/scripts/sbatch_defaults.sh"

[[ -f "$CELL_TYPES" ]] || { echo "missing $CELL_TYPES" >&2; exit 1; }
[[ -f "$ONE_CACHE_DIR/bwm_tables/trials.pqt" ]] || {
  echo "missing $ONE_CACHE_DIR/bwm_tables/trials.pqt" >&2; exit 1; }

COMMON="ALL,ONE_CACHE_DIR=$ONE_CACHE_DIR,OUT=$OUT,CELL_TYPES=$CELL_TYPES,NRAND=$NRAND,PRIOR=$PRIOR,Q=$Q"
[[ -n "${CELL_TYPES_B:-}" ]] && COMMON="$COMMON,CELL_TYPES_B=$CELL_TYPES_B"
echo "PARTITION=$PARTITION N_SHARDS=$N_SHARDS/$N_SHARDS_B NRAND=$NRAND PRIOR=$PRIOR Q=$Q OUT=$OUT"

submit_shards() {  # $1 stage, $2 n_shards, $3 dependency ("" for none)
  local ids=() dep_arg=()
  [[ -n "$3" ]] && dep_arg=(--dependency=afterok:"$3")
  for ((k=0; k<$2; k++)); do
    # shellcheck disable=SC2086
    ids+=("$(sbatch --parsable $SBATCH_EXTRA --partition="$PARTITION" \
      --mem="$MEM_SHARD" --cpus-per-task="$CPUS_SHARD" ${dep_arg[@]+"${dep_arg[@]}"} \
      --job-name="f45s_$1_s${k}" \
      --export="$COMMON,STEP=compute,STAGE=$1,SHARD_IDX=$k,N_SHARDS=$2" \
      scripts/run_fig45_sensitivity_slurm.sh)")
  done
  (IFS=:; echo "${ids[*]}")
}

submit_one() {  # $1 job name, $2 dependency, $3 export extras
  # shellcheck disable=SC2086
  sbatch --parsable $SBATCH_EXTRA --partition="$PARTITION" \
    --mem="$MEM_STACK" --cpus-per-task=2 --dependency=afterok:"$2" \
    --job-name="$1" --export="$COMMON,$3" scripts/run_fig45_sensitivity_slurm.sh
}

[[ "${S_ONLY:-0}" == 1 ]] && ONLY_STAGE=BS
if [[ -n "${ONLY_STAGE:-}" ]]; then
  [[ -f "${CELL_TYPES_B:?ONLY_STAGE needs CELL_TYPES_B}" ]] || {
    echo "missing $CELL_TYPES_B" >&2; exit 1; }
  X=$(submit_shards "$ONLY_STAGE" "$N_SHARDS_B" "")
  echo "stage $ONLY_STAGE shards: $X"
  echo "stack $ONLY_STAGE: $(submit_one "f45s_stack$ONLY_STAGE" "$X" "STEP=stack,STAGE=$ONLY_STAGE")"
  exit 0
fi

A=$(submit_shards A "$N_SHARDS" "")
echo "stage A shards: $A"
SA=$(submit_one f45s_stackA "$A" "STEP=stack,STAGE=A")
SEL=$(submit_one f45s_select "$SA" "STEP=select")
echo "stack A: $SA  select: $SEL"
B=$(submit_shards B "$N_SHARDS_B" "$SEL")
echo "stage B shards: $B"
SB=$(submit_one f45s_stackB "$B" "STEP=stack,STAGE=B")
echo "stack B + compare: $SB"
