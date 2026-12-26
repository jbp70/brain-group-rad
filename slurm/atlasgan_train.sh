#!/bin/bash
#SBATCH --job-name=bgr-atlasgan
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=120:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Atlas-GAN baseline training (unconditional method "Ours", paper configuration: 200 epochs x 1000
# steps = 200,000 iterations of one discriminator + one generator step at batch 1; full resolution
# 160x224x192, LUMIR train of the npy export) in tf10_nv.sif (TF 2.10, TF32 off).
# DO NOT submit without Jay's approval. Run slurm/atlasgan_memory.sh first; if its fp32 probe does not
# fit, use EXTRA=--gen-outside-tape (same numbers, less memory) under a new RUN_NAME.
#
# Submit (from the repo clone, or REPO=<frozen code copy>). The run resumes from its latest checkpoint,
# so after exit status 3 (time budget reached, checkpoint saved) resubmit the identical line:
#   sbatch slurm/atlasgan_train.sh
#   RUN_NAME=atlasgan_lumir_got EXTRA="--gen-outside-tape" sbatch slurm/atlasgan_train.sh
#   -> $PROJ/results/atlasgan/$RUN_NAME/{config.json,linear_average.*,metrics.jsonl,ckpt/,ckpt_keep/,
#      template/,template_final.nii.gz,done.json}
#
# Environment overrides: RUN_NAME (default atlasgan_lumir), RUN_DIR (default
# $PROJ/results/atlasgan/$RUN_NAME), DATA (default $PROJ/data/npy_v3), EXTRA (more train_atlasgan.py
# flags), MAX_HOURS (default: job time limit - 1 h, read with squeue; fallback 119), PROJ, REPO, SIF,
# SCRATCH_ROOT (default /scratch), BGR_REPO_SHA (default: git rev-parse HEAD of REPO, else unknown),
# BGR_DRY_RUN (1 = print the 'RUN train: python ...' line and exit 0; nothing is run or written).
# Exit status = train_atlasgan.py's: 0 done (or --max-iters reached), 2 bad arguments / settings
# mismatch, 3 time budget reached with a checkpoint saved (resubmit the identical line), 4 non-finite
# training (nothing saved), 1 other errors.
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
RUN_NAME=${RUN_NAME:-atlasgan_lumir}
RUN_DIR=${RUN_DIR:-$PROJ/results/atlasgan/$RUN_NAME}
EXTRA=${EXTRA:-}
SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
JOB=${SLURM_JOB_ID:-manual}

limit_hours() {
    # SLURM time limit of this job minus 1 h (squeue %l: [days-]hours:minutes:seconds); fallback 119
    local l total_min=""
    l=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null | head -n 1)
    if [[ $l =~ ^([0-9]+)-([0-9]+):([0-9]+):([0-9]+)$ ]]; then
        total_min=$(( (10#${BASH_REMATCH[1]} * 24 + 10#${BASH_REMATCH[2]}) * 60 + 10#${BASH_REMATCH[3]} ))
    elif [[ $l =~ ^([0-9]+):([0-9]+):([0-9]+)$ ]]; then
        total_min=$(( 10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]} ))
    elif [[ $l =~ ^([0-9]+)-([0-9]+)$ ]]; then
        total_min=$(( (10#${BASH_REMATCH[1]} * 24 + 10#${BASH_REMATCH[2]}) * 60 ))
    elif [[ $l =~ ^([0-9]+):([0-9]+)$ ]]; then
        total_min=$(( 10#${BASH_REMATCH[1]} ))
    fi
    if [ -n "$total_min" ] && [ "$total_min" -gt 120 ]; then
        awk -v m="$total_min" 'BEGIN { printf "%.2f\n", (m - 60) / 60.0 }'
    elif [ -n "$total_min" ] && [ "$total_min" -gt 0 ]; then
        awk -v m="$total_min" 'BEGIN { printf "%.2f\n", 0.75 * m / 60.0 }'   # short test jobs
    else
        echo 119
    fi
}
MAX_HOURS=${MAX_HOURS:-$(limit_hours)}
ARGS=(baselines/atlasgan/train_atlasgan.py --export-root "$DATA" --run-dir "$RUN_DIR" --max-hours "$MAX_HOURS")
# shellcheck disable=SC2206
ARGS+=($EXTRA)
if [ "$BGR_DRY_RUN" = "1" ]; then
    echo "RUN train: python ${ARGS[*]}"
    exit 0
fi

[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
[ -f "$SIF" ] || { echo "missing $SIF"; exit 2; }
if [ -z "${BGR_REPO_SHA:-}" ]; then
    BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
fi
export BGR_REPO_SHA
SCRATCH="$PROJ/scratch"
mkdir -p "$RUN_DIR" "$SCRATCH/keras" "$SCRATCH/cuda_cache"
export TMPDIR="$SCRATCH_ROOT/$JOB"
mkdir -p "$TMPDIR"
export KERAS_HOME="$SCRATCH/keras"
export CUDA_CACHE_PATH="$SCRATCH/cuda_cache"
export PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_TMPDIR="$TMPDIR"
export SINGULARITYENV_KERAS_HOME="$KERAS_HOME"
export SINGULARITYENV_CUDA_CACHE_PATH="$CUDA_CACHE_PATH"
export MPLCONFIGDIR="$SCRATCH/mplconfig"    # matplotlib config/font cache: never in $HOME
export SINGULARITYENV_MPLCONFIGDIR="$MPLCONFIGDIR"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname)  job $JOB  repo $REPO ($BGR_REPO_SHA)  run $RUN_DIR  max hours $MAX_HOURS  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "== run: python ${ARGS[*]}"
singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
    bash -c 'cd "$1" && shift && python "$@"' ag "$REPO" "${ARGS[@]}" </dev/null
rc=$?
if [ "$rc" -eq 3 ]; then
    echo "time budget reached (checkpoint saved): resubmit the identical line to resume"
fi
echo "exit status $rc $(date -Is)"
exit $rc
