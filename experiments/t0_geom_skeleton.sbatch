#!/bin/bash
#SBATCH --job-name=geom_skeleton
#SBATCH --account=project_2001912
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom/results/t0/logs/%x_%j.out
# T0-i: GEOM-Drugs elements from the unlabelled skeleton (independent / pairwise on bonds / autoregressive).
#
# Run:   sbatch experiments/t0_geom_skeleton.sbatch
#        and repeat the same command until the log ends with "wrote ...geom_skeleton.json" (about 3 to 4 jobs).
#        The 12 settings (3 models x 4 settings) are trained by 12 processes that share the one GPU; each process saves its
#        state about once a minute and stops cleanly before the 15-minute limit of the test partition, so the next job
#        continues where this one stopped. When every setting is finished, the job (or the next one) chooses on validation
#        and evaluates the test split once.
# Optional item (pairwise model trained on the exact likelihood), after the main run has written its json:
#        MODE=exact sbatch experiments/t0_geom_skeleton.sbatch          (repeat until "wrote ...geom_skeleton_exact.json")
# Check run on validation only:
#        MODE=single sbatch --job-name=geom_skeleton_smoke experiments/t0_geom_skeleton.sbatch \
#            --smoke --smoke-train 1000000 --smoke-eval 1000000 --epochs 1
cd /scratch/project_2001912/sethih1/extra-projects/nii-graph/info-geom
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
EPOCHS=${EPOCHS:-40}; HID=${HID:-256}; BUDGET=${TIME_BUDGET_MIN:-12.8}; N=12
LOGS=results/t0/logs
case "${MODE:-train}" in
  single)
    python -u experiments/t0_geom_skeleton.py --time-budget-min "$BUDGET" "$@" ;;
  exact)
    python -u experiments/t0_geom_skeleton_exact.py --main-epochs "$EPOCHS" --hid "$HID" --time-budget-min "$BUDGET" "$@" ;;
  train)
    for i in $(seq 0 $((N - 1))); do
      python -u experiments/t0_geom_skeleton.py --epochs "$EPOCHS" --hid "$HID" --shard "$i/$N" --workers 3 \
          --time-budget-min "$BUDGET" "$@" > "$LOGS/geom_skeleton_${SLURM_JOB_ID}_shard$i.out" 2>&1 &
    done
    wait
    tail -n 2 "$LOGS"/geom_skeleton_${SLURM_JOB_ID}_shard*.out
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    echo "seconds used so far: $SECONDS"
    if [ "$(ls results/t0/geom_skeleton_ckpt/*_ep${EPOCHS}_h${HID}.pt 2>/dev/null | wc -l)" -eq 12 ] && [ "$SECONDS" -lt 600 ]; then
      python -u experiments/t0_geom_skeleton.py --epochs "$EPOCHS" --hid "$HID" --final-only "$@"
    fi ;;
esac
