#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=t1a_grid
#SBATCH --output=results/t1/logs/t1a_%j.out
# T1-A tuning grids on validation (see experiments/t1a_grid.py).
# Run:  sbatch experiments/t1a_grid.sbatch 1      (stage 1; repeat until results/t1/A_grid holds 12 a_s1_*, 18 b_s1_*, 18 c_s1_*)
#       sbatch experiments/t1a_grid.sbatch 23     (stage 2, then stage 3; repeat until 12 *_s2_* and 6 *_s3_* per model)
#       sbatch experiments/t1a_grid.sbatch 34     (rest of stage 3, then stage 4; repeat until the log says "stage 4: nothing left")
#       sbatch experiments/t1a_grid.sbatch 5      (stage 5; repeat until 6 *_s5_* per model)
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/t1/A_grid
rm -f results/t1/A_grid/*.lock results/t1/A_grid/*.tmp*
START=$(date +%s)
for STAGE in $(echo ${1:-1} | grep -o .); do
  LEFT=$(awk -v s=$START -v n=$(date +%s) 'BEGIN{print 13.3 - (n - s) / 60}')
  for w in $(seq 1 ${2:-12}); do
    python -u experiments/t1a_grid.py --stage $STAGE --minutes $LEFT &
    sleep 0.3
  done
  wait
done
ls results/t1/A_grid/*.json | wc -l
