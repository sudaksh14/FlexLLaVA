#!/bin/bash
#SBATCH --job-name=dl_surf_ckpts
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=./jobs/dl_surf_ckpts_%j.out
# CPU-only: pull the checkpoints needed for the batch-1 ScienceQA/MME re-evaluation from the public SURFdrive share.
#   SURF_TOKEN=<token> sbatch --export=ALL reeval_bs1/download_ckpts.sh
set -euo pipefail
[ -n "${SURF_TOKEN:-}" ] || { echo "SURF_TOKEN not set"; exit 2; }
DEST=/var/scratch/skalra/flexllava/checkpoints
eval "$(conda shell.bash hook)"
conda activate matryoshka-mm
cd /home/skalra/FlexLLaVA
python reeval_bs1/download_surfdrive.py "$DEST" \
  baseline-tinyllama-576tok-finetune \
  baseline-tinyllama-mqt-finetune \
  elastic-finetune-tinyllama-parcel-exact-nolora \
  elastic-finetune-tinyllama-parcel-exact-lora \
  elastic-finetune-tinyllama-v8-parcel \
  elastic-finetune-tinyllama-m3-pool-lora \
  elastic-finetune-tinyllama-m3-pool-nolora
du -sh "$DEST"/* | sort -k2
