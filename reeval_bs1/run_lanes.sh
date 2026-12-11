#!/bin/bash
#SBATCH --job-name=bs1_lanes
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=10:00:00
#SBATCH --output=./jobs/bs1_lanes_%j.out
# Batch-1 ScienceQA + MME re-evaluation. Runs a list of eval items on every GPU of the node in parallel
# ("lanes"); each lane runs its items one after another. Item format (one per line in the items file):
#     <launcher.sh> <array index> <checkpoint path>
# The launchers are the normal eval scripts; they read SLURM_ARRAY_TASK_ID, BATCH_SIZE, TASKS and OUTROOT.
# CUDA: cuda12.6/toolkit/12.6 (matryoshka-mm env, torch +cu12x), loaded by each launcher.
#   sbatch --gres=gpu:A10:2 --cpus-per-task=64 --nodelist=node208 reeval_bs1/run_lanes.sh <items_file>
set -uo pipefail
ITEMS=$1
cd /home/skalra/FlexLLaVA
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6   # without it the GPU nodes look driverless (no nvidia-smi)
export TASKS=mme,scienceqa_img BATCH_SIZE=1 OUTROOT=/var/scratch/skalra/flexllava/eval_logs_bs1
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || { echo "no GPU visible"; exit 4; }
mapfile -t LINES < <(grep -v '^\s*#' "$ITEMS" | grep -v '^\s*$')
echo "node $(hostname), $NGPU GPU(s), ${#LINES[@]} items, $(date)"
lane() {
  local g=$1 i=0
  for line in "${LINES[@]}"; do
    if [ $((i % NGPU)) -eq "$g" ]; then
      read -r launcher idx ckpt <<< "$line"
      local log="jobs/bs1_item_${SLURM_JOB_ID}_g${g}_$(basename "$ckpt")_${launcher%.sh}_${idx}.log"
      echo "[gpu$g] start $launcher $idx $ckpt $(date +%T) -> $log"
      CUDA_VISIBLE_DEVICES=$g SLURM_ARRAY_TASK_ID=$idx bash "$launcher" "$ckpt" > "$log" 2>&1
      echo "[gpu$g] exit $? $launcher $idx $(basename "$ckpt") $(date +%T)"
    fi
    i=$((i + 1))
  done
}
for g in $(seq 0 $((NGPU - 1))); do lane "$g" & done
wait
echo "all lanes done $(date)"
