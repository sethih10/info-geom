#!/bin/bash
# T0-g Q2 on one GH200 GPU (gputest, 15 minute limit). The arguments are passed to the script; several
# stages can be chained in one job by separating them with "--then". Examples (in this order):
#   sbatch -J qm9geo_smoke experiments/t0_qm9_geometry.sbatch smoke
#   sbatch -J qm9geo_A     experiments/t0_qm9_geometry.sbatch gnn --cfg A --epochs <E>
#   sbatch -J qm9geo_B     experiments/t0_qm9_geometry.sbatch gnn --cfg B --epochs <E>
#   sbatch -J qm9geo_final experiments/t0_qm9_geometry.sbatch mlp --then gnn_test
# and, on the login node:  python experiments/t0_qm9_geometry.py pointgroup ; python experiments/t0_qm9_geometry.py merge
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom/results/t0/logs/%x_%j.out
set -euo pipefail
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
set +u; source env.sh; set -u
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cmd=()
for a in "$@"; do
  if [ "$a" = "--then" ]; then python -u experiments/t0_qm9_geometry.py "${cmd[@]}"; cmd=(); else cmd+=("$a"); fi
done
python -u experiments/t0_qm9_geometry.py "${cmd[@]}"
echo "finished at $(date)"
