#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=t1b_multi
#SBATCH --output=results/t1/logs/t1b_%j.out
# T1-B: several steps in one 15-minute job. Usage: sbatch experiments/t1b_multi.sbatch "<cmd 1>" "<cmd 2>" ...
#   each <cmd> is "<script without .py> <arguments>", run in order, e.g.
#   sbatch experiments/t1b_multi.sbatch "t1b_run --grid seeds --budget-min 5" "t1b_e2e --K 12 --orders 2 --budget-min 13"
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
for c in "$@"; do
  set -- $c; s=$1; shift
  echo "### $s $@"
  python experiments/$s.py "$@"
done
