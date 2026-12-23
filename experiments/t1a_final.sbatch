#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=t1a_final
#SBATCH --output=results/t1/logs/t1a_%j.out
# T1-A final models and the one test evaluation (see experiments/t1a_final.py and experiments/t1a_eval.py).
# Run:  sbatch experiments/t1a_final.sbatch     (after the grid is complete; finished models are not retrained; unfinished
#       ones continue from their saved state, so repeat until results/t1/A_results.json is written)
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in a b c; do for s in 0 1 2; do
  python -u experiments/t1a_final.py --model $m --seed $s &
done; done
wait
if [ $(ls results/t1/A_ckpt/[abc]_seed[012].json 2>/dev/null | wc -l) -eq 9 ]; then
  export OMP_NUM_THREADS=8
  python -u experiments/t1a_eval.py
else
  echo "training not finished: submit again"
fi
