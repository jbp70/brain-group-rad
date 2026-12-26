#!/bin/bash
#SBATCH --job-name=bgr-atlasmorph
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=168:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# AtlasMorph baseline training (AtlasMorph-Uncond: learned intensity template + label-map template,
# full resolution 160x224x192, LUMIR train of the npy export) in tf10_nv.sif (TF 2.10). Defaults =
# plan D3: 20 x MSE + 0.2 x cross-entropy (label template) + 0.1 x MSE(0, MeanStream) + 1 x Grad l2,
# Adam 1e-4, batch 3, 400,000 iterations (several 168 h submissions: the job saves and exits 3 one
# hour before the limit). DO NOT submit without Jay's approval. Run slurm/atlasmorph_memory.sh first
# and add the batch fallback chosen from its probes via EXTRA if batch 3 does not fit.
#
# Submit (from the frozen code copy AMC=$PROJ/scratch/cascade_code/atlasmorph_<sha>; resume after a
# time limit = the identical line):
#   REPO=$AMC sbatch slurm/atlasmorph_train.sh
#   REPO=$AMC RUN_NAME=atlasmorph_lumir_uncond_b2 EXTRA="--batch-size 2" sbatch slurm/atlasmorph_train.sh
#   REPO=$AMC RUN_NAME=atlasmorph_lumir_uncond_150k EXTRA="--iters 150000" sbatch slurm/atlasmorph_train.sh
#   REPO=$AMC RUN_NAME=atlasmorph_lumir_uncond_noseg EXTRA="--seg-weight 0" sbatch slurm/atlasmorph_train.sh
#   -> $PROJ/results/atlasmorph/$RUN_NAME/{config.json,metrics.jsonl,ckpt/,atlas/,atlas_final.nii.gz,...}
#
# Environment overrides: RUN_NAME (default atlasmorph_lumir_uncond), DATA (default $PROJ/data/npy_v3),
# REPO, SIF, EXTRA (more train_atlasmorph.py flags), MAX_HOURS (default: job time limit - 1 h, read
# with squeue; fallback 167), PROJ, BGR_DRY_RUN (1 = print the 'RUN train: ...' line and exit 0;
# nothing is run or written).
# Exit status 3 = time budget reached with a checkpoint saved: resubmit the identical line.
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
RUN_NAME=${RUN_NAME:-atlasmorph_lumir_uncond}
RUN_DIR=$PROJ/results/atlasmorph/$RUN_NAME
EXTRA=${EXTRA:-}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
JOB=${SLURM_JOB_ID:-manual}

limit_hours() {
    # SLURM time limit of this job minus 1 h (squeue %l: [days-]hours:minutes:seconds); fallback 167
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
        echo 167
    fi
}
MAX_HOURS=${MAX_HOURS:-$(limit_hours)}
ARGS=(baselines/atlasmorph/train_atlasmorph.py --export-root "$DATA" --run-dir "$RUN_DIR" --max-hours "$MAX_HOURS")
# shellcheck disable=SC2206
ARGS+=($EXTRA)
if [ "$BGR_DRY_RUN" = "1" ]; then
    echo "RUN train: python ${ARGS[*]}"
    exit 0
fi
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
mkdir -p "$RUN_DIR" "$PROJ/scratch/keras" "$PROJ/scratch/cuda_cache"
export TMPDIR=/scratch/$JOB
mkdir -p "$TMPDIR"
export KERAS_HOME=$PROJ/scratch/keras
export CUDA_CACHE_PATH=$PROJ/scratch/cuda_cache
export PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_TMPDIR=$TMPDIR
export SINGULARITYENV_KERAS_HOME=$KERAS_HOME
export SINGULARITYENV_CUDA_CACHE_PATH=$CUDA_CACHE_PATH
export MPLCONFIGDIR=$PROJ/scratch/mplconfig    # matplotlib config/font cache (neurite imports pyplot): never in $HOME
export SINGULARITYENV_MPLCONFIGDIR=$MPLCONFIGDIR
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=1
export SINGULARITYENV_TF_CPP_MIN_LOG_LEVEL=1
export BGR_REPO_SHA
BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1 2>/dev/null) ($BGR_REPO_SHA)  max hours $MAX_HOURS  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== run: ${ARGS[*]}"
singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
    bash -c 'cd "$1" && shift && python "$@"' am "$REPO" "${ARGS[@]}" </dev/null
rc=$?
if [ "$rc" -eq 3 ]; then
    echo "time budget reached (checkpoint saved): resubmit the identical line to resume"
fi
echo "exit status $rc"
exit $rc
