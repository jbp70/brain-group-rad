#!/bin/bash
#SBATCH --job-name=bgr-atlasgan-mb
#SBATCH -A qtim
#SBATCH -p rtx6000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Atlas-GAN baseline inference on Mindboggle-101 (processed 160x224x192 grid) with a checkpoint of
# slurm/atlasgan_train.sh, in tf10_nv.sif (TF 2.10, TF32 off). DO NOT submit without Jay's approval.
#   1. synthetic self-test, groups convention,predict (incl. check-convention on synthetic subjects
#      and the real write path with a tiny trained checkpoint)
#   2. baselines/atlasgan/predict_atlasgan.py: the learned template once, every subject registered to
#      it -> $OUT/{<subject_dir>_fwd,_inv,_moved,_moved_seg}.nii.gz, atlas.nii.gz (learned template),
#      atlas_mean.nii.gz, atlas_seg.nii.gz, run_info.json (convention xyz +++ mm)
#   3. python -m evaluation check-convention on the first 4 subjects (moved = Atlas-GAN's own TF warp)
#      -> $OUT/check_convention.json
#   4. gate: scripts.pet_template_eval.gate_accepts(record, xyz +++ mm unswapped) (unambiguous, or
#      ambiguous only through the swap-and-negate twin); exit 5 otherwise
# Then evaluate with slurm/atlasgan_eval.sh (CPU).
#
# Submit (from the repo clone, or REPO=<frozen code copy>):
#   smoke (4 subjects):  MAX_SUBJECTS=4 NAME=atlasgan_smoke4 sbatch --time=01:00:00 slurm/atlasgan_mindboggle.sh
#   full (101 subjects): sbatch slurm/atlasgan_mindboggle.sh
#
# Environment overrides: RUN_NAME (default atlasgan_lumir), RUN_DIR (default
# $PROJ/results/atlasgan/$RUN_NAME), CKPT (checkpoint prefix; default '' = the latest in
# $RUN_DIR/ckpt, e.g. $RUN_DIR/ckpt_keep/ckpt-0050000), NAME (default atlasgan), OUT (default
# $PROJ/baselines/atlasgan/mindboggle_results/$NAME), PROCESSED (default
# $PROJ/data/processed/mindboggle), MAX_SUBJECTS, SUBJECTS_FILE, SKIP_SELFTEST (1 = skip step 1),
# EXTRA (more predict_atlasgan.py flags, e.g. "--device gpu"), PROJ, REPO, SIF, SCRATCH_ROOT
# (default /scratch), BGR_REPO_SHA (default: git rev-parse HEAD of REPO, else unknown), BGR_DRY_RUN
# (1 = print every 'RUN <step>: python ...' line and exit 0; nothing is run or written).
# Exit status: 0 ok, 2 missing input, 3 self-test failed, 4 predict failed, 5 convention check failed.
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
RUN_NAME=${RUN_NAME:-atlasgan_lumir}
RUN_DIR=${RUN_DIR:-$PROJ/results/atlasgan/$RUN_NAME}
CKPT=${CKPT:-}
NAME=${NAME:-atlasgan}
OUT=${OUT:-$PROJ/baselines/atlasgan/mindboggle_results/$NAME}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
EXTRA=${EXTRA:-}
SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
JOB=${SLURM_JOB_ID:-manual}

ARGS=(baselines/atlasgan/predict_atlasgan.py --run-dir "$RUN_DIR" --processed-dir "$PROCESSED" --out "$OUT")
[ -n "$CKPT" ] && ARGS+=(--ckpt "$CKPT")
[ -n "${MAX_SUBJECTS:-}" ] && ARGS+=(--max-subjects "$MAX_SUBJECTS")
[ -n "${SUBJECTS_FILE:-}" ] && ARGS+=(--subjects-file "$SUBJECTS_FILE")
# shellcheck disable=SC2206
ARGS+=($EXTRA)
NCHK=4
[ -n "${MAX_SUBJECTS:-}" ] && [ "$MAX_SUBJECTS" -lt 4 ] && NCHK=$MAX_SUBJECTS
CHK=(-m evaluation check-convention --processed-dir "$PROCESSED" --n-subjects "$NCHK"
     --fwd "$OUT/{subject_dir}_fwd.nii.gz" --inv "$OUT/{subject_dir}_inv.nii.gz"
     --moved "$OUT/{subject_dir}_moved.nii.gz" --out "$OUT/check_convention.json")
[ -n "${SUBJECTS_FILE:-}" ] && CHK+=(--subjects-file "$SUBJECTS_FILE")
GATE='import json, sys
sys.path.insert(0, ".")
from scripts.pet_template_eval import gate_accepts
try:
    rec = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    rec = {}
want = {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False}
ok, why = gate_accepts(rec, want)
print("convention best %s unambiguous %s -> %s (%s)" % (rec.get("best"), rec.get("unambiguous"), "OK" if ok else "FAIL", why))
sys.exit(0 if ok else 5)'

if [ "$BGR_DRY_RUN" = "1" ]; then
    [ "$SKIP_SELFTEST" != "1" ] && echo "RUN self-test: python baselines/atlasgan/selftest.py --groups convention,predict"
    echo "RUN predict: python ${ARGS[*]}"
    echo "RUN check-convention: python ${CHK[*]}"
    echo "RUN gate: python -c <inline> $OUT/check_convention.json"
    exit 0
fi

[ -f "$RUN_DIR/config.json" ] || { echo "missing $RUN_DIR/config.json (train first: slurm/atlasgan_train.sh)"; exit 2; }
[ -f "$RUN_DIR/linear_average.npy" ] || { echo "missing $RUN_DIR/linear_average.npy"; exit 2; }
if [ -n "$CKPT" ]; then
    [ -f "$CKPT.index" ] || { echo "missing checkpoint $CKPT (no $CKPT.index)"; exit 2; }
else
    [ -f "$RUN_DIR/ckpt/checkpoint" ] || { echo "missing $RUN_DIR/ckpt/checkpoint (no checkpoint saved yet)"; exit 2; }
fi
[ -d "$PROCESSED" ] || { echo "missing processed dir $PROCESSED"; exit 2; }
[ -f "$SIF" ] || { echo "missing $SIF"; exit 2; }
if [ -z "${BGR_REPO_SHA:-}" ]; then
    BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
fi
export BGR_REPO_SHA
SCRATCH="$PROJ/scratch"
mkdir -p "$OUT" "$SCRATCH/keras" "$SCRATCH/cuda_cache"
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
echo "host $(hostname)  job $JOB  repo $REPO ($BGR_REPO_SHA)  run $RUN_DIR  ckpt ${CKPT:-latest}  out $OUT  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
run() {
    singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
        bash -c 'cd "$1" && shift && python "$@"' ag "$REPO" "$@" </dev/null
}
if [ "$SKIP_SELFTEST" != "1" ]; then
    echo "== self-test (groups convention,predict) $(date -Is)"
    run baselines/atlasgan/selftest.py --groups convention,predict || { echo "self-test FAILED"; exit 3; }
fi
echo "== predict $(date -Is): python ${ARGS[*]}"
run "${ARGS[@]}" || { echo "predict FAILED"; exit 4; }
echo "== check-convention ($NCHK subjects) $(date -Is)"
run "${CHK[@]}"
echo "check-convention exit status $?"
run -c "$GATE" "$OUT/check_convention.json"
rc=$?
[ "$rc" -ne 0 ] && rc=5
echo "exit status $rc $(date -Is)"
exit $rc
