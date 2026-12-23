#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=t2_oqmd_mace
#SBATCH --output=results/t2/logs/t2_oqmd_mace_%j.out
# T2-1b: MACE on matched OQMD structures. Usage: sbatch experiments/t2_oqmd_mace.sbatch
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u experiments/t2_oqmd_mace.py
