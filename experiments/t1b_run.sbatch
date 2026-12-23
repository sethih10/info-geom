#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=t1b_run
#SBATCH --output=results/t1/logs/t1b_%j.out
# T1-B. Usage: sbatch experiments/t1b_run.sbatch <script without .py, e.g. t1b_run> <arguments...>
#   sbatch experiments/t1b_run.sbatch t1b_run --grid g1
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
s=$1; shift
python experiments/$s.py "$@"
