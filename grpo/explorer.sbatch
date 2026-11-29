#!/usr/bin/env bash
#SBATCH --job-name=text2sql
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${TEXT2SQL_VENV:?Set TEXT2SQL_VENV to the venv path}/bin/activate"
nvidia-smi
exec python -u -m "$@"
