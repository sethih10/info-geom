# source env.sh   (sets up Python for every command in this project)
export MBO_ROOT=/scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
module load python-pytorch/2.13 >/dev/null 2>&1
source $MBO_ROOT/env/bin/activate
export PYTHONPATH=$MBO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4   # shared login node
export TORCH_DISABLE_NATIVE_JIT=1
