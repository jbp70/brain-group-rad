#!/bin/bash
#SBATCH --job-name=bgr-atlasmorph-mb
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# AtlasMorph baseline inference on Mindboggle-101 (processed 160x224x192 grid) with a checkpoint of
# slurm/atlasmorph_train.sh, in tf10_nv.sif (TF 2.10). DO NOT submit without Jay's approval.
#   1. synthetic CPU self-test, groups convention,predict (incl. check-convention on synthetic
#      subjects and the real write path with a tiny trained checkpoint)
#   2. baselines/atlasmorph/predict_atlasmorph.py --device gpu: every subject registered to the
#      learned template -> $OUT/{<subject_dir>_fwd,_inv,_moved,_moved_seg}.nii.gz, atlas.nii.gz
#      (learned template), atlas_mean.nii.gz, atlas_seg.nii.gz, run_info.json (convention xyz +++ mm)
#   3. python -m evaluation check-convention on the first 4 subjects (moved = VoxelMorph's own
#      y_target warp) -> $OUT/check_convention.json; exit 5 unless unambiguous and best == xyz +++ mm
#      unswapped
# Then evaluate with slurm/atlasmorph_eval.sh (CPU).
#
# Submit (from the frozen code copy AMC=$PROJ/scratch/cascade_code/atlasmorph_<sha>):
#   smoke (4 subjects):  REPO=$AMC MAX_SUBJECTS=4 NAME=atlasmorph_smoke4 sbatch --time=01:00:00 slurm/atlasmorph_mindboggle.sh
#   full (101 subjects): REPO=$AMC sbatch slurm/atlasmorph_mindboggle.sh
#
# Environment overrides: RUN_NAME (default atlasmorph_lumir_uncond), CKPT (default
# $PROJ/results/atlasmorph/$RUN_NAME/ckpt = its latest checkpoint; a ckpt-<N> prefix also works),
# NAME (default atlasmorph), OUT (default $PROJ/baselines/atlasmorph/mindboggle_results/$NAME),
# PROCESSED (default $PROJ/data/processed/mindboggle), MAX_SUBJECTS, SUBJECTS_FILE, SKIP_SELFTEST
# (1 = skip step 1), EXTRA (more predict_atlasmorph.py flags), REPO, SIF, PROJ, BGR_DRY_RUN (1 = print
# the 'RUN <step>: python ...' lines and exit 0; nothing is run or written).
# Exit status: 0 ok, 2 missing input, 3 self-test failed, 4 predict failed, 5 convention check failed.
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
RUN_NAME=${RUN_NAME:-atlasmorph_lumir_uncond}
CKPT=${CKPT:-$PROJ/results/atlasmorph/$RUN_NAME/ckpt}
NAME=${NAME:-atlasmorph}
OUT=${OUT:-$PROJ/baselines/atlasmorph/mindboggle_results/$NAME}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
EXTRA=${EXTRA:-}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
JOB=${SLURM_JOB_ID:-manual}
ST=(baselines/atlasmorph/selftest.py --device cpu --groups convention,predict)
ARGS=(baselines/atlasmorph/predict_atlasmorph.py --ckpt "$CKPT" --processed-dir "$PROCESSED" --out "$OUT"
      --device gpu)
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
if [ "$BGR_DRY_RUN" = "1" ]; then
    if [ "$SKIP_SELFTEST" != "1" ]; then echo "RUN selftest: python ${ST[*]}"; fi
    echo "RUN predict: python ${ARGS[*]}"
    echo "RUN check-convention: python ${CHK[*]}"
    exit 0
fi
if [ ! -d "$CKPT" ] && [ ! -f "$CKPT.index" ]; then echo "missing checkpoint $CKPT"; exit 2; fi
[ -d "$PROCESSED" ] || { echo "missing processed dir $PROCESSED"; exit 2; }
mkdir -p "$OUT" "$PROJ/scratch/keras" "$PROJ/scratch/cuda_cache"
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
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1 2>/dev/null) ($BGR_REPO_SHA)  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
        bash -c 'cd "$1" && shift && python "$@"' am "$REPO" "$@" </dev/null
}
if [ "$SKIP_SELFTEST" != "1" ]; then
    echo "== self-test (CPU, groups convention,predict)"
    run "${ST[@]}" || { echo "self-test FAILED"; exit 3; }
fi
echo "== predict: ${ARGS[*]}"
run "${ARGS[@]}" || { echo "predict FAILED"; exit 4; }
echo "== check-convention ($NCHK subjects)"
run "${CHK[@]}"
echo "check-convention exit status $?"
run -c 'import json, sys
try:
    j = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    j = {}
want = {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False}
ok = j.get("unambiguous") is True and j.get("best") == want
print("convention best %s unambiguous %s -> %s" % (j.get("best"), j.get("unambiguous"), "OK" if ok else "FAIL"))
sys.exit(0 if ok else 5)' "$OUT/check_convention.json"
rc=$?
echo "exit status $rc"
exit $rc
