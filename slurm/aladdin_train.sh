#!/bin/bash
#SBATCH --job-name=bgr-aladdin
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=96:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Aladdin baseline training (learned atlas, NCC, image-space pair loss, full resolution
# 160x224x192, LUMIR train of the npy export; defaults = paper Table 2 row K / Appx. D.2:
# 500 atlas updates of 177 iterations = 88,500 iterations at batch 2) in pt_nv.sif.
# DO NOT submit without Jay's approval. Run slurm/aladdin_memory.sh first and add the fallback
# chosen from its probes via EXTRA (e.g. EXTRA=--grad-ckpt) if fp32 does not fit.
#
# Submit (from the repo clone; resume after a time limit = the identical line):
#   sbatch slurm/aladdin_train.sh
#   RUN_NAME=aladdin_lumir_ncc_ckpt EXTRA="--grad-ckpt" sbatch slurm/aladdin_train.sh
#   -> $PROJ/results/aladdin/$RUN_NAME/{config.json,metrics.jsonl,ckpt/last.pt,ckpt/best.pt,atlas/,...}
#
# Environment overrides: RUN_NAME (default aladdin_lumir_ncc), DATA (default $PROJ/data/npy_v3),
# REPO, SIF, EXTRA (more train_aladdin.py flags), MAX_HOURS (default: job time limit - 1 h, read
# with squeue; fallback 95).
# Exit status 3 = time budget reached with a checkpoint saved: resubmit the identical line.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
RUN_NAME=${RUN_NAME:-aladdin_lumir_ncc}
RUN_DIR=$PROJ/results/aladdin/$RUN_NAME
EXTRA=${EXTRA:-}

limit_hours() {
    # SLURM time limit of this job minus 1 h (squeue %l: [days-]hours:minutes:seconds); fallback 95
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
        echo 95
    fi
}
MAX_HOURS=${MAX_HOURS:-$(limit_hours)}
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
mkdir -p "$RUN_DIR"
export BGR_REPO_SHA
BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1)  max hours $MAX_HOURS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS=(baselines/aladdin/train_aladdin.py --export-root "$DATA" --run-dir "$RUN_DIR" --max-hours "$MAX_HOURS")
# shellcheck disable=SC2206
ARGS+=($EXTRA)
echo "== run: ${ARGS[*]}"
singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
    al "$REPO" "${ARGS[@]}" </dev/null
rc=$?
if [ "$rc" -eq 3 ]; then
    echo "time budget reached (checkpoint saved): resubmit the identical line to resume"
fi
echo "exit status $rc"
exit $rc
