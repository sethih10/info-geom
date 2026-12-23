#!/bin/bash
#SBATCH --job-name=qm9_skeleton
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom/results/t0/logs/%x_%j.out
# T0-g: QM9 elements from the unlabelled skeleton (independent / pairwise with exact Z / autoregressive).
# Run:  sbatch experiments/t0_qm9_skeleton.sbatch     (15-minute test partition: the job stops cleanly after 12.5 minutes;
#       repeat the same command until the log ends with "wrote ...qm9_skeleton.json"; two to three jobs are needed)
# Check run on validation only:  sbatch experiments/t0_qm9_skeleton.sbatch --smoke --smoke-train 100000 --smoke-eval 100000 --epochs 2
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u experiments/t0_qm9_skeleton.py --time-budget-min 12.5 "$@"
