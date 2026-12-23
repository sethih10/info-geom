#!/bin/bash
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --job-name=hs_authors
#SBATCH --output=results/t0/logs/hs_authors_%j.out
# T0-l. CPU work only (the authors' code falls back to NumPy without CuPy); the GPU partition is
# used because the CPU partitions of this cluster are x86 and the environment is aarch64.
# Usage: sbatch experiments/t0_qm9_husugiyama_authors.sbatch encode
#        sbatch experiments/t0_qm9_husugiyama_authors.sbatch generate <setting> <n_gen>
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$1" = "encode" ]; then
  python experiments/t0_qm9_husugiyama_authors.py --stage encode --procs 64
else
  python experiments/t0_qm9_husugiyama_authors.py --stage generate --setting "$2" --n-gen "$3" --procs 64 $4
fi
