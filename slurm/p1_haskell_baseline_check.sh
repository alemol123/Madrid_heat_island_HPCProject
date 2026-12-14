#!/bin/bash
# P1/P3: why did the serial baseline on haskell (job 41969) give 81, 110 and 198 s at 4096^2,
# when 1 MPI rank on the same node took 11.6 s (job 31601) and the serial AVX-512 kernel took 8.9 s on fortran?
# This job alternates the serial binary and 1 MPI rank in ONE allocation, same node, and records
# the node load before every run, so the cause (noisy node vs. code) is visible in one log.
#   sbatch -w haskell slurm/p1_haskell_baseline_check.sh
# Rows are tagged hb_check_serial / hb_check_mpi1 in results/runs.csv.
#SBATCH --job-name=hb_check
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/modules.sh cpu
export OMP_NUM_THREADS=1
NX=${NX:-4096}; STEPS=${STEPS:-2000}; REPS=${REPS:-3}; CSV=${CSV:-results/runs.csv}

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
echo "=== git commit: $(git rev-parse --short HEAD)  ($(git status --porcelain -- . ':(exclude)results' | wc -l) uncommitted files outside results/)"
BUILD=build/$SLURM_JOB_ID
make serial mpi BUILD=$BUILD

for rep in $(seq 1 "$REPS"); do
  echo "=== repeat $rep  node load: $(cat /proc/loadavg)  cpu we run on: $(taskset -cp $$ | sed 's/.*: //')"
  "$BUILD/heat_serial" --nx $NX --ny $NX --steps $STEPS --city synthetic --seed 42 --timing "$CSV" --tag hb_check_serial
  echo "=== repeat $rep  node load: $(cat /proc/loadavg)"
  srun --mpi=pmix -n 1 --cpus-per-task=1 "$BUILD/heat_mpi" --nx $NX --ny $NX --steps $STEPS --city synthetic --seed 42 --timing "$CSV" --tag hb_check_mpi1
done
echo "=== done $(date -Is)"
