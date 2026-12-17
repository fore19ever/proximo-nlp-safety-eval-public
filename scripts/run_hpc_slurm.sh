#!/usr/bin/env bash
#SBATCH --job-name=proximo_safety_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00

set -euo pipefail
mkdir -p logs

echo "Host: $(hostname) | Job ID: ${SLURM_JOB_ID:-local} | Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if command -v module >/dev/null 2>&1; then
  module purge
  module load python/3.11 || true
fi
if [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
fi

export PYTHONHASHSEED=42
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

python -m unittest discover -s tests -v
python -m src.evaluate
echo "Completed cleanly at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
