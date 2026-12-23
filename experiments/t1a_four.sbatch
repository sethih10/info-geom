#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=t1a_four
#SBATCH --output=results/t1/logs/t1a_%j.out
# T1-A secondary, four-site structures (see experiments/t1a_four.py).
# Run:  sbatch experiments/t1a_four.sbatch      (after experiments/t1a_final.sbatch has written results/t1/A_results.json)
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in a b c; do python -u experiments/t1a_four.py --model $m --minutes ${1:-11} & done
wait
if [ -f results/t1/A_ckpt/four_a_seed0.json ] && [ -f results/t1/A_ckpt/four_b_seed0.json ] && [ -f results/t1/A_ckpt/four_c_seed0.json ]; then
  python -u experiments/t1a_four.py --eval
else
  echo "training not finished: submit again"
fi
