#!/bin/bash
#SBATCH --job-name=bgr-adni-mni
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# ADNI tau PET population-template experiment: MNI-affine preprocessing of the baseline T1s and
# baseline PETs (scripts/adni_tau_mni.py; CPU, tf10_nv.sif). Data handling = Jay runs it.
# DO NOT submit without Jay's approval.
#
# STEP (required, one per job):
#   t1-manifest  $MANIFESTS/adni_tau_t1_mni.csv from $PROCESSED/adni_tau_t1 (002_S_4229 excluded)
#   t1-qc        python -m preprocessing qc-summary of dataset adni_tau_t1_mni (after the pipeline run)
#   t1-finish    labels NN + train18 + .mat check in $PROCESSED/adni_tau_t1_mni (exit 1 if NCC < 0.98)
#   pet          ANTs rigid PET -> T1 + one resampling -> $PROCESSED/adni_tau_pet_mni (array: CHUNK patients
#                per task; SLURM_ARRAY_TASK_ID k -> --start k*CHUNK --end (k+1)*CHUNK)
#   pet-check    pet --check-only: QC_VERSION 2 qc.json for patients the pet step completed (reads meta.json
#                matrices; writes ONLY qc.json, never image/labels/meta); same array / CHUNK rule as pet;
#                OVERWRITE=1 rechecks patients whose qc.json is already version 2
#   qc           $PROCESSED/adni_tau_pet_mni/_qc (qc_summary.csv, summary.json, PNGs, montage)
# Env: PROJ, REPO (default $PROJ/brain-group-rad; use the frozen code copy), SIF, PROCESSED, MANIFESTS,
# CHUNK (51), PATIENTS (ids, space separated), OVERWRITE=1, THREADS (default SLURM_CPUS_PER_TASK),
# ANTS_BIN, SCRATCH_ROOT, BGR_DRY_RUN=1 (print the command and exit 0). Array tasks get their own %j
# in the log names (or pass --output=.../%x_%A_%a.out --error=.../%x_%A_%a.err to sbatch).
#
# Order (C = frozen code copy, P = project folder; check squeue -u jn85 first):
#   P0 REPO=$C STEP=t1-manifest sbatch --time=00:15:00 slurm/adni_tau_mni.sh                       ~1 min
#   P1 sbatch --array=0-3%2 --cpus-per-task=6 --mem=24G --time=03:00:00 \
#        --export=ALL,REPO_DIR=$C,CONFIG=$C/preprocessing/config_adni_tau_t1_mni.yaml,MANIFEST=$P/data/manifests/adni_tau_t1_mni.csv,CHUNK_SIZE=51 \
#        $C/preprocessing/slurm/run_array.sh                                                   ~1 h per task
#   P2 REPO=$C STEP=t1-qc sbatch --time=00:30:00 slurm/adni_tau_mni.sh                             minutes
#   P3 REPO=$C STEP=t1-finish sbatch --time=02:00:00 slurm/adni_tau_mni.sh                         ~10-20 s per patient
#   P4 REPO=$C STEP=pet sbatch --array=0-3%2 --time=04:00:00 slurm/adni_tau_mni.sh                 ~2-2.5 h per task
#   P4c (only to recompute the QC of existing outputs, e.g. after the QC_VERSION 2 fix; no image is written)
#      REPO=$C STEP=pet-check sbatch --array=0-3%2 --time=04:00:00 slurm/adni_tau_mni.sh           <= P4 per task
#   P5 REPO=$C STEP=qc sbatch --time=01:00:00 slurm/adni_tau_mni.sh                                ~10 min
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
PROCESSED=${PROCESSED:-$PROJ/data/processed}
MANIFESTS=${MANIFESTS:-$PROJ/data/manifests}
STEP=${STEP:-}
CHUNK=${CHUNK:-51}
PATIENTS=${PATIENTS:-}
OVERWRITE=${OVERWRITE:-}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-4}}
ANTS_BIN=${ANTS_BIN:-}

case "$CHUNK" in ''|*[!0-9]*) echo "CHUNK must be a positive integer (got '$CHUNK')" >&2; exit 2 ;; esac
case "$STEP" in
    t1-manifest|t1-qc|t1-finish|pet|pet-check|qc) ;;
    '') echo "STEP is required: t1-manifest | t1-qc | t1-finish | pet | pet-check | qc" >&2; exit 2 ;;
    *) echo "unknown STEP '$STEP' (t1-manifest | t1-qc | t1-finish | pet | pet-check | qc)" >&2; exit 2 ;;
esac

T1P=$PROCESSED/adni_tau_t1
T1M=$PROCESSED/adni_tau_t1_mni
PETP=$PROCESSED/adni_tau_pet
PETM=$PROCESSED/adni_tau_pet_mni
SEL=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && { [ "$STEP" = "pet" ] || [ "$STEP" = "pet-check" ] || [ "$STEP" = "t1-finish" ]; }; then
    SEL+=(--start "$((SLURM_ARRAY_TASK_ID * CHUNK))" --end "$(((SLURM_ARRAY_TASK_ID + 1) * CHUNK))")
fi
# shellcheck disable=SC2206  # PATIENTS is a space separated id list
[ -n "$PATIENTS" ] && SEL+=(--patients $PATIENTS)
[ "$OVERWRITE" = "1" ] && [ "$STEP" != "qc" ] && SEL+=(--overwrite)

case "$STEP" in
    t1-manifest) ARGS=(scripts/adni_tau_mni.py t1-manifest --t1-processed "$T1P" --out "$MANIFESTS/adni_tau_t1_mni.csv") ;;
    t1-qc) ARGS=(-m preprocessing qc-summary --out-root "$PROCESSED" --dataset adni_tau_t1_mni
                 --config "$REPO/preprocessing/config_adni_tau_t1_mni.yaml" --png flagged) ;;
    t1-finish) ARGS=(scripts/adni_tau_mni.py t1-finish --t1-processed "$T1P" --t1-mni "$T1M" ${SEL[@]+"${SEL[@]}"}) ;;
    pet|pet-check) ARGS=(scripts/adni_tau_mni.py pet --pet-processed "$PETP" --t1-processed "$T1P" --t1-mni "$T1M"
               --out-dir "$PETM" --threads "$THREADS")
         [ "$STEP" = "pet-check" ] && ARGS+=(--check-only)
         [ -n "$ANTS_BIN" ] && ARGS+=(--ants-bin "$ANTS_BIN")
         ARGS+=(${SEL[@]+"${SEL[@]}"}) ;;
    qc) ARGS=(scripts/adni_tau_mni.py qc --pet-mni "$PETM" --t1-mni "$T1M")
        [ -n "$PATIENTS" ] && ARGS+=(--patients $PATIENTS) ;;
esac

if [ "${BGR_DRY_RUN:-}" = "1" ]; then
    echo "RUN $STEP: python ${ARGS[*]}"
    exit 0
fi

export TMPDIR=${SCRATCH_ROOT:-/scratch}/${SLURM_JOB_ID:-manual}
mkdir -p "$TMPDIR" "$MANIFESTS"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  task ${SLURM_ARRAY_TASK_ID:-none}  repo $(git -C "$REPO" log --oneline -1 2>/dev/null || echo "$REPO (no git)")  step $STEP"
status=0
singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' mni "$REPO" "${ARGS[@]}" </dev/null || status=$?
echo "finished adni_tau_mni STEP=$STEP exit code $status"
exit "$status"
