#!/bin/bash
#SBATCH --job-name=cancel_watch
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --output=./jobs/cancel_watch_%j.out
# Cancels job $1 once every directory in $2.. holds a results.json (polls every 5 min). Used to stop a lane job
# after the items still worth finishing are done, before it starts items that are run elsewhere.
#   sbatch reeval_bs1/cancel_after_results.sh <jobid> <dir> [<dir> ...]
JOB=$1; shift
while true; do
  done_all=1
  for d in "$@"; do [ -n "$(find "$d" -name results.json 2>/dev/null | head -1)" ] || done_all=0; done
  [ $done_all -eq 1 ] && { echo "all results present $(date), cancelling $JOB"; scancel "$JOB"; exit 0; }
  squeue -h -j "$JOB" | grep -q . || { echo "job $JOB already gone $(date)"; exit 0; }
  sleep 300
done
