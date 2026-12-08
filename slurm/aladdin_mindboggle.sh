#!/bin/bash
#SBATCH --job-name=bgr-aladdin-mb
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Aladdin baseline inference on Mindboggle-101 (processed 160x224x192 grid) with a checkpoint of
# slurm/aladdin_train.sh, in pt_nv.sif (PyTorch). DO NOT submit without Jay's approval.
#   1. synthetic CPU self-test, groups convention,predict (incl. check-convention on synthetic
#      subjects and the real write path)
#   2. baselines/aladdin/predict_aladdin.py: every subject registered to the learned atlas ->
#      $OUT/{<subject_dir>_fwd,_inv,_moved,_moved_seg}.nii.gz, atlas.nii.gz (learned atlas),
#      atlas_mean.nii.gz, atlas_seg.nii.gz, run_info.json (convention xyz +++ mm)
#   3. python -m evaluation check-convention on the first 4 subjects (moved = Aladdin's own torch
#      warp) -> $OUT/check_convention.json; exit 5 unless unambiguous and best == xyz +++ mm unswapped
# Then evaluate with slurm/aladdin_eval.sh (CPU).
#
# Submit (from the repo clone):
#   smoke (4 subjects):  MAX_SUBJECTS=4 NAME=aladdin_smoke4 sbatch --time=01:00:00 slurm/aladdin_mindboggle.sh
#   full (101 subjects): sbatch slurm/aladdin_mindboggle.sh
#
# Environment overrides: RUN_NAME (default aladdin_lumir_ncc), CKPT (default
# $PROJ/results/aladdin/$RUN_NAME/ckpt/last.pt), NAME (default aladdin), OUT (default
# $PROJ/baselines/aladdin/mindboggle_results/$NAME), PROCESSED (default
# $PROJ/data/processed/mindboggle), MAX_SUBJECTS, SUBJECTS_FILE, SKIP_SELFTEST (1 = skip step 1),
# EXTRA (more predict_aladdin.py flags, e.g. "--amp true"), REPO, SIF.
# Exit status: 0 ok, 2 missing input, 3 self-test failed, 4 predict failed, 5 convention check failed.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
RUN_NAME=${RUN_NAME:-aladdin_lumir_ncc}
CKPT=${CKPT:-$PROJ/results/aladdin/$RUN_NAME/ckpt/last.pt}
NAME=${NAME:-aladdin}
OUT=${OUT:-$PROJ/baselines/aladdin/mindboggle_results/$NAME}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
ARGS=(baselines/aladdin/predict_aladdin.py --ckpt "$CKPT" --processed-dir "$PROCESSED" --out "$OUT")
[ -n "${MAX_SUBJECTS:-}" ] && ARGS+=(--max-subjects "$MAX_SUBJECTS")
[ -n "${SUBJECTS_FILE:-}" ] && ARGS+=(--subjects-file "$SUBJECTS_FILE")
# shellcheck disable=SC2206
ARGS+=(${EXTRA:-})
[ -f "$CKPT" ] || { echo "missing checkpoint $CKPT"; exit 2; }
[ -d "$PROCESSED" ] || { echo "missing processed dir $PROCESSED"; exit 2; }
mkdir -p "$OUT"
export BGR_REPO_SHA
BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        al "$REPO" "$@" </dev/null
}
if [ "$SKIP_SELFTEST" != "1" ]; then
    echo "== self-test (CPU, groups convention,predict)"
    run baselines/aladdin/selftest.py --device cpu --groups convention,predict || { echo "self-test FAILED"; exit 3; }
fi
echo "== predict: ${ARGS[*]}"
run "${ARGS[@]}" || { echo "predict FAILED"; exit 4; }
echo "== check-convention (4 subjects)"
NCHK=4
[ -n "${MAX_SUBJECTS:-}" ] && [ "$MAX_SUBJECTS" -lt 4 ] && NCHK=$MAX_SUBJECTS
CHK=(-m evaluation check-convention --processed-dir "$PROCESSED" --n-subjects "$NCHK"
     --fwd "$OUT/{subject_dir}_fwd.nii.gz" --inv "$OUT/{subject_dir}_inv.nii.gz"
     --moved "$OUT/{subject_dir}_moved.nii.gz" --out "$OUT/check_convention.json")
[ -n "${SUBJECTS_FILE:-}" ] && CHK+=(--subjects-file "$SUBJECTS_FILE")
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
