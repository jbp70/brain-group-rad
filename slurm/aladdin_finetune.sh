#!/bin/bash
#SBATCH --job-name=bgr-aladdin-ft
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Aladdin baseline: test-time fine-tuning (MultiMorph protocol) of a trained model (network +
# learned atlas) on ONE test group of images, in pt_nv.sif. DO NOT submit without Jay's approval.
#   1. synthetic CPU self-test, group finetune (exact start from the source checkpoint, no label
#      file opened, 60 atlas updates move the atlas, fine-tuned checkpoint runs in predict)
#   2. baselines/aladdin/finetune_aladdin.py: 1,500 iterations, atlas update every 25 (60 updates),
#      loss weights / lr / batch / determinism of the source run, Adam state continued, images
#      only -> $OUT/{config.json,subjects.txt,metrics.jsonl,atlas/,ckpt/last.pt,atlas_final.nii.gz,done.json}
# Then run inference with the fine-tuned checkpoint (slurm/aladdin_mindboggle.sh with
# CKPT=$OUT/ckpt/last.pt NAME=aladdin_ft) and slurm/aladdin_eval.sh (NAME=aladdin_ft, own DETAIL /
# DECOMP folders).
#
# Submit (from the repo clone; refuses an existing $OUT, so a rerun needs a new RUN_NAME or OUT):
#   sbatch slurm/aladdin_finetune.sh
#   smoke: RUN_NAME=aladdin_lumir_ncc_ft_smoke ITERS=50 MAX_SUBJECTS=8 sbatch --time=00:30:00 slurm/aladdin_finetune.sh
#
# Environment overrides: SRC_RUN (default aladdin_lumir_ncc), SRC_CKPT (default
# $PROJ/results/aladdin/$SRC_RUN/ckpt/last.pt), RUN_NAME (default ${SRC_RUN}_ft_mindboggle), OUT
# (default $PROJ/results/aladdin/$RUN_NAME), PROCESSED (default $PROJ/data/processed/mindboggle),
# SUBJECTS_FILE, MAX_SUBJECTS, ITERS (default 1500), K (iterations per atlas update, default 25),
# SKIP_SELFTEST (1 = skip step 1), EXTRA (more finetune_aladdin.py flags, e.g. "--adam-state fresh"),
# PROJ, REPO, SIF, BGR_DRY_RUN (1 = print the 'RUN ...' lines and exit 0; nothing is run or written).
# Cost: ~1.2 s per iteration on an RTX 8000 (training step) -> 1,500 iterations ~30 min, plus loading
# the group (~1-2 min) and 7 label-free monitor passes on 16 subjects (~1 min each).
# Exit status: 0 ok, 2 bad input / existing output, 3 self-test failed, 4 fine-tune failed.
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
SRC_RUN=${SRC_RUN:-aladdin_lumir_ncc}
SRC_CKPT=${SRC_CKPT:-$PROJ/results/aladdin/$SRC_RUN/ckpt/last.pt}
RUN_NAME=${RUN_NAME:-${SRC_RUN}_ft_mindboggle}
OUT=${OUT:-$PROJ/results/aladdin/$RUN_NAME}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
ITERS=${ITERS:-1500}
K=${K:-25}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
die() { echo "ERROR: $*" >&2; exit 2; }
case "$ITERS" in ''|*[!0-9]*) die "ITERS must be a non-negative integer, got '$ITERS'";; esac
case "$K" in ''|*[!0-9]*|0) die "K must be a positive integer, got '$K'";; esac
[ -e "$OUT" ] && die "$OUT exists: refusing to overwrite (choose a new RUN_NAME or OUT)"
ARGS=(baselines/aladdin/finetune_aladdin.py --ckpt "$SRC_CKPT" --processed-dir "$PROCESSED" --out "$OUT"
      --iters "$ITERS" --iters-per-atlas-update "$K" --device cuda)
[ -n "${MAX_SUBJECTS:-}" ] && ARGS+=(--max-subjects "$MAX_SUBJECTS")
[ -n "${SUBJECTS_FILE:-}" ] && ARGS+=(--subjects-file "$SUBJECTS_FILE")
# shellcheck disable=SC2206
ARGS+=(${EXTRA:-})
if [ "$BGR_DRY_RUN" = "1" ]; then
    [ "$SKIP_SELFTEST" != "1" ] && echo "RUN selftest: python baselines/aladdin/selftest.py --device cpu --groups finetune"
    echo "RUN finetune: python ${ARGS[*]}"
    exit 0
fi
[ -f "$SRC_CKPT" ] || die "missing source checkpoint $SRC_CKPT"
[ -d "$PROCESSED" ] || die "missing processed dir $PROCESSED"
[ -z "${SUBJECTS_FILE:-}" ] || [ -f "$SUBJECTS_FILE" ] || die "missing subjects file $SUBJECTS_FILE"
export BGR_REPO_SHA
BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        al "$REPO" "$@" </dev/null
}
if [ "$SKIP_SELFTEST" != "1" ]; then
    echo "== self-test (CPU, group finetune)"
    run baselines/aladdin/selftest.py --device cpu --groups finetune || { echo "self-test FAILED"; exit 3; }
fi
echo "== fine-tune: ${ARGS[*]}"
run "${ARGS[@]}"
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "fine-tune FAILED (rc $rc)"
    [ "$rc" -eq 2 ] && exit 2
    exit 4
fi
echo "fine-tuned checkpoint: $OUT/ckpt/last.pt"
echo "exit status 0"
exit 0
