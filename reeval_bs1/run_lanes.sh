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
#   VQAv2 (2026-12-13): LANE_TASKS=vqav2_val LANE_BATCH=2 (batch of the existing M3/MQT VQAv2 rows)
#   LANES_PER_GPU=2 runs two lanes on each GPU (e.g. the 46 GB A40 of node206).
#   MMBench: LANE_TASKS=mmbench_en_dev LANE_OUTROOT=.../eval_logs_mmbench sbatch --export=ALL ... (answers rescored offline)
set -uo pipefail
ITEMS=$1
cd /home/skalra/FlexLLaVA
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6   # without it the GPU nodes look driverless (no nvidia-smi)
export TASKS=${LANE_TASKS:-mme,scienceqa_img} BATCH_SIZE=${LANE_BATCH:-1} OUTROOT=${LANE_OUTROOT:-/var/scratch/skalra/flexllava/eval_logs_bs1}
echo "tasks=$TASKS batch=$BATCH_SIZE outroot=$OUTROOT"
unset OPENAI_API_KEY AZURE_API_KEY   # MMBench: rule-based parsing only, nothing sent to an external API
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || { echo "no GPU visible"; exit 4; }
NLANE=$((NGPU * ${LANES_PER_GPU:-1}))
mapfile -t LINES < <(grep -v '^\s*#' "$ITEMS" | grep -v '^\s*$')
echo "node $(hostname), $NGPU GPU(s), $NLANE lane(s), ${#LINES[@]} items, $(date)"
lane() {
  local g=$1 i=0
  for line in "${LINES[@]}"; do
    if [ $((i % NLANE)) -eq "$g" ]; then
      read -r launcher idx ckpt <<< "$line"
      local log="jobs/bs1_item_${SLURM_JOB_ID}_g${g}_$(basename "$ckpt")_${launcher%.sh}_${idx}.log"
      echo "[gpu$g] start $launcher $idx $ckpt $(date +%T) -> $log"
      CUDA_VISIBLE_DEVICES=$((g % NGPU)) SLURM_ARRAY_TASK_ID=$idx bash "$launcher" "$ckpt" > "$log" 2>&1
      echo "[gpu$g] exit $? $launcher $idx $(basename "$ckpt") $(date +%T)"
    fi
    i=$((i + 1))
  done
}
for g in $(seq 0 $((NLANE - 1))); do lane "$g" & done
wait
echo "all lanes done $(date)"
