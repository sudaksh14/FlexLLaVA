#!/bin/bash
#SBATCH --job-name=bs1_extract
#SBATCH -p fatq
#SBATCH --nodelist=node201
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/home/skalra/FlexLLaVA/jobs/bs1_extract_%j.out
# CPU-only: compact extract of batch-1 SQA/MME + MMBench results for offline rescoring.
eval "$(conda shell.bash hook)"
conda activate matryoshka-mm
OUT=/var/scratch/skalra/flexllava/bs1_extract
python /home/skalra/FlexLLaVA/reeval_bs1/extract_bs1.py "$OUT" && tar czf "$OUT.tgz" -C "$(dirname $OUT)" "$(basename $OUT)" && ls -la "$OUT.tgz"
