#!/bin/bash
# P3: interleaved re-test of the halo-overlap optimisation (plain vs --overlap) in ONE allocation.
# Why: the first comparison (jobs 31601 vs 31603) used two separate jobs, and chiplet placement /
# node load can differ between jobs. Here plain and overlap alternate in every repeat, with the
# order flipped each repeat (A B, B A, ...) so neither version always runs first.
#   sbatch -w haskell slurm/p3_overlap_interleaved.sh                      (32 ranks, 1 node)
#   sbatch -w haskell --export=ALL,RANKS="16 32" slurm/p3_overlap_interleaved.sh
# Results: rows tagged overlap_il_plain / overlap_il_overlap in results/runs.csv.
#SBATCH --job-name=overlap_il
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:25:00
#SBATCH --output=results/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/modules.sh cpu
export OMP_NUM_THREADS=1

NX=${NX:-4096}
STEPS=${STEPS:-2000}
RANKS=${RANKS:-"32"}
REPS=${REPS:-10}
CSV=${CSV:-results/runs.csv}

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
echo "=== git commit: $(git rev-parse --short HEAD)  ($(git status --porcelain -- . ':(exclude)results' | wc -l) uncommitted files outside results/)"
echo "=== nx=$NX steps=$STEPS ranks='$RANKS' reps=$REPS"
uptime

BUILD=build/$SLURM_JOB_ID
make mpi BUILD=$BUILD
[ -x "$BUILD/heat_mpi" ] || { echo "=== ERROR: heat_mpi was not built"; exit 1; }

run() {  # $1 = ranks, $2 = plain|overlap
  local extra="" ; [ "$2" = overlap ] && extra="--overlap"
  srun --mpi=pmix -n "$1" --cpus-per-task=1 --cpu-bind=verbose,cores "$BUILD/heat_mpi" \
    --nx "$NX" --ny "$NX" --steps "$STEPS" --city synthetic --seed 42 \
    --timing "$CSV" --tag "overlap_il_$2" $extra
}

for r in $RANKS; do
  for rep in $(seq 1 "$REPS"); do
    if [ $((rep % 2)) -eq 1 ]; then order="plain overlap"; else order="overlap plain"; fi
    for v in $order; do
      echo "=== ranks=$r repeat $rep version=$v"
      run "$r" "$v"
    done
  done
done
echo "=== done $(date -Is)"
