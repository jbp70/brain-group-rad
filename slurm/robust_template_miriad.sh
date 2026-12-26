#!/bin/bash
#SBATCH --job-name=bgr-rt-miriad
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# FreeSurfer mri_robust_template baseline on MIRIAD, patient level: one unbiased within-subject
# template construction per patient (all scans of a patient = one group), rigid and/or affine
# (TYPES), with baselines/robust_template/run_robust_template.py (settings, transform convention and
# checks in its docstring). CPU only (basic): PARALLEL_GROUPS patients at a time, each with THREADS
# OpenMP threads. Python side in tf10_nv.sif with FreeSurfer bound into it (RUNNER=container,
# default) or FreeSurfer's fspython on the host (RUNNER=host, fallback if the binary does not run
# inside the container). First the synthetic self-test with the real binary (a few minutes; a
# failure stops the job before any patient), then the run. Evaluate with slurm/eval_miriad.sh.
# DO NOT submit without Jay's approval (cluster-access rules).
#
# Outputs ($OUT = $PROJ/results/predict_miriad, or .../predict_miriad_affpert for the perturbed set):
#   $OUT/robust_template_<type>/<patient>/fields/{matrices.npz, atlas.nii.gz, atlas_seg.nii.gz}
#       (no dense fields; eval_miriad.sh evaluates with --matrices)
#   $OUT/robust_template_<type>/groups/<patient>.txt              (read by eval_miriad.sh)
#   $OUT/_robust_template_work/<type>/<patient>/  LTAs, intensity scales, robust_template.log,
#       rt_check.json, run_info.json (done marker: settings, timing, checks; a patient that has it
#       is skipped, so resubmitting the same command resumes; an interrupted patient restarts)
#   $OUT/_robust_template_work/groups/   write-groups output
#
# Environment overrides (exported by sbatch):
#   TYPES            "rigid affine" (default), "rigid" or "affine"
#   PROCESSED        default $PROJ/data/processed/miriad (perturbed set: $PROJ/data/processed/miriad_affpert)
#   OUT              default $PROJ/results/predict_miriad (perturbed set: $PROJ/results/predict_miriad_affpert)
#   EVAL_ROOT        evaluation root in the printed eval commands (default: OUT with predict_miriad
#                    -> eval_miriad, i.e. results/eval_miriad or results/eval_miriad_affpert)
#   PATIENTS         space-separated patient ids (default: all patients with >= 2 scans)
#   THREADS          OpenMP threads per patient (default 1; the tool gains little from more)
#   PARALLEL_GROUPS  patients at the same time (default CPUs / THREADS)
#   RT_ARGS          extra mri_robust_template flags, appended to the preset (e.g. "--maxit 8")
#   RUNNER           container (default) | host
#   KEEP_WORK=1      also keep the tool's images (template, mapped scans) per patient
#   SELFTEST_ONLY=1  only the self-test (no groups, no patients, nothing written to OUT): exit 0 if it
#                    passed, 3 if not
#   SKIP_SELFTEST=1, FREESURFER_HOME (default /usr/local/freesurfer/dev), SIF, REPO, PROJ
#
# Self-test only (about 5-10 min; it runs 2 patients at a time with 1 thread each):
#   SELFTEST_ONLY=1 sbatch --job-name=bgr-rt-selftest --cpus-per-task=4 --mem=16G --time=00:45:00 \
#       slurm/robust_template_miriad.sh
# Smoke (3 patients, both types, separate output root):
#   OUT=$PROJ/results/robust_template_smoke/predict_miriad PATIENTS="miriad_256_AD_F miriad_219_HC_M miriad_189_AD_M" \
#       sbatch --cpus-per-task=4 --mem=32G --time=03:00:00 slurm/robust_template_miriad.sh
# Full:   sbatch slurm/robust_template_miriad.sh
#         OUT=$PROJ/results/predict_miriad_affpert PROCESSED=$PROJ/data/processed/miriad_affpert sbatch slurm/robust_template_miriad.sh
# Then:   the eval_miriad.sh commands printed at the end (one per type).
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
export FREESURFER_HOME=${FREESURFER_HOME:-/usr/local/freesurfer/dev}
TYPES=${TYPES:-"rigid affine"}
for t in $TYPES; do
    case "$t" in rigid|affine) ;; *) echo "TYPES must be rigid and/or affine, got $t" >&2; exit 2 ;; esac
done
PROCESSED=${PROCESSED:-$PROJ/data/processed/miriad}
OUT=${OUT:-$PROJ/results/predict_miriad}
EVAL_ROOT=${EVAL_ROOT:-${OUT/predict_miriad/eval_miriad}}
CPUS=${SLURM_CPUS_PER_TASK:-24}
THREADS=${THREADS:-1}
PARALLEL_GROUPS=${PARALLEL_GROUPS:-$(( CPUS / THREADS > 0 ? CPUS / THREADS : 1 ))}
PATIENTS=${PATIENTS:-}
RT_ARGS=${RT_ARGS:-}
RUNNER=${RUNNER:-container}
PREFIX=robust_template
GROUPS_DIR="$OUT/_${PREFIX}_work/groups"
RT_BIN="$FREESURFER_HOME/bin/mri_robust_template"
[ -x "$RT_BIN" ] || { echo "missing $RT_BIN (FreeSurfer)" >&2; exit 2; }
case "$RUNNER" in
    container)
        RUN=(singularity exec -B /autofs -B /scratch -B /usr/local/freesurfer "$SIF" bash -c 'cd "$1" && shift && python -u "$@"' rt "$REPO") ;;
    host)
        FSPY="$FREESURFER_HOME/bin/fspython"
        [ -x "$FSPY" ] || { echo "missing $FSPY (RUNNER=host)" >&2; exit 2; }
        RUN=(bash -c 'cd "$1" && shift && py="$1" && shift && exec "$py" -u "$@"' rt "$REPO" "$FSPY") ;;
    *) echo "RUNNER must be container or host, got $RUNNER" >&2; exit 2 ;;
esac
JOB_START=$(date +%s)
# numpy in the wrapper single-threaded; the tool gets OMP_NUM_THREADS=$THREADS from the wrapper
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=${TMPDIR:-/scratch/${SLURM_JOB_ID:-$$}}
mkdir -p "$TMPDIR"
echo "start $(date '+%F %T')  host $(hostname)  job ${SLURM_JOB_ID:-none}  cpus $CPUS  repo $(git -C "$REPO" log --oneline -1 2>/dev/null || echo "$REPO (frozen copy)")"
echo "FreeSurfer $FREESURFER_HOME ($(cat "$FREESURFER_HOME/build-stamp.txt" 2>/dev/null || echo no build-stamp.txt))"
if [ "${SELFTEST_ONLY:-0}" = "1" ]; then
    echo "== self-test only (SELFTEST_ONLY=1: no groups, no patients) $(date '+%F %T')  runner $RUNNER"
    "${RUN[@]}" baselines/robust_template/run_robust_template.py --self-test --fs-home "$FREESURFER_HOME" </dev/null
    rc=$?
    el=$(( $(date +%s) - JOB_START ))
    printf 'JOB TIMING: end %s, whole job %dh %02dm %02ds wall on %s CPUs\n' \
        "$(date '+%F %T')" $((el / 3600)) $((el % 3600 / 60)) $((el % 60)) "$CPUS"
    [ $rc -eq 0 ] || { echo "self-test FAILED"; exit 3; }
    echo "exit status 0"
    exit 0
fi
mkdir -p "$OUT"
echo "types $TYPES  threads $THREADS  parallel groups $PARALLEL_GROUPS  runner $RUNNER  processed $PROCESSED  out $OUT"

echo "== groups"
"${RUN[@]}" -m evaluation.groups write-groups --processed-dir "$PROCESSED" --out-dir "$GROUPS_DIR" </dev/null || exit $?
if [ "${SKIP_SELFTEST:-0}" != "1" ]; then
    echo "== self-test $(date '+%F %T')"
    "${RUN[@]}" baselines/robust_template/run_robust_template.py --self-test --fs-home "$FREESURFER_HOME" </dev/null \
        || { echo "self-test FAILED"; exit 3; }
fi
rc_all=0
for t in $TYPES; do
    ARGS=(--type "$t" --processed-dir "$PROCESSED" --out "$OUT" --groups-dir "$GROUPS_DIR" --label-name synthseg
          --fs-home "$FREESURFER_HOME" --threads "$THREADS" --parallel-groups "$PARALLEL_GROUPS" --cpus "$CPUS")
    # --rt-args=... (one word): argparse would read a separate value starting with "--" as an option
    [ -n "$RT_ARGS" ] && ARGS+=("--rt-args=$RT_ARGS")
    # shellcheck disable=SC2206
    [ -n "$PATIENTS" ] && ARGS+=(--groups $PATIENTS)
    [ "${KEEP_WORK:-0}" = "1" ] && ARGS+=(--keep-work)
    echo "== run $t $(date '+%F %T'): ${ARGS[*]}"
    "${RUN[@]}" baselines/robust_template/run_robust_template.py "${ARGS[@]}" </dev/null
    rc=$?
    echo "== $t finished with exit status $rc $(date '+%F %T')"
    if [ $rc -gt $rc_all ]; then rc_all=$rc; fi
done
el=$(( $(date +%s) - JOB_START ))
printf 'JOB TIMING: end %s, whole job %dh %02dm %02ds wall on %s CPUs\n' \
    "$(date '+%F %T')" $((el / 3600)) $((el % 3600 / 60)) $((el % 60)) "$CPUS"
for t in $TYPES; do
    echo "Evaluation (basic partition; ask Jay before submitting): METHOD=${PREFIX}_$t PROCESSED=$PROCESSED PRED=$OUT/${PREFIX}_$t OUT=$EVAL_ROOT/${PREFIX}_$t sbatch slurm/eval_miriad.sh"
done
echo "exit status $rc_all"
exit $rc_all
