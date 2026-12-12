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
#   selftest     python scripts/adni_tau_mni.py selftest --ants (synthetic phantom, real ANTs; ~minutes)
#   pet          PET -> T1 rigid (recipe 2) + one resampling -> $PROCESSED/$PET_DATASET (array: CHUNK patients
#                per task; SLURM_ARRAY_TASK_ID k -> --start k*CHUNK --end (k+1)*CHUNK); runs `selftest --ants`
#                first and stops if it fails (SKIP_SELFTEST=1 skips it). Refuses a PET_DATASET written by the
#                recipe-1 code (adni_tau_pet_mni is never overwritten)
#   pet-check    pet --check-only: QC_VERSION 3 qc.json for patients the pet step completed (reads meta.json
#                matrices; writes ONLY qc.json, never image/labels/meta); same array / CHUNK rule as pet;
#                OVERWRITE=1 rechecks patients whose qc.json is already version 3
#   pet-copy     option 'flagged only': copy the completed patients of $REFERENCE_DATASET that are not completed
#                in $PET_DATASET and not in EXCLUDE unchanged into $PET_DATASET (then run pet-check on it)
#   qc           $PROCESSED/$PET_DATASET/_qc (qc_summary.csv, summary.json, PNGs, montage)
# Env: PROJ, REPO (default $PROJ/brain-group-rad; use the frozen code copy), SIF, PROCESSED, MANIFESTS,
# PET_DATASET (output PET-MNI dataset of pet / pet-check / pet-copy / qc; default adni_tau_pet_mni_v2;
# PET_DATASET=adni_tau_pet_mni addresses the recipe-1 dataset, e.g. for qc), REFERENCE_DATASET (read-only
# recipe-1 dataset compared in pet / pet-check and copied by pet-copy; default adni_tau_pet_mni; empty = none;
# ignored when equal to PET_DATASET), EXCLUDE (pet-copy: ids never copied), CHUNK (51), PATIENTS (ids, space
# separated), OVERWRITE=1, THREADS (default SLURM_CPUS_PER_TASK), ANTS_BIN, SKIP_SELFTEST=1, SCRATCH_ROOT,
# BGR_DRY_RUN=1 (print the command(s) and exit 0). Array tasks get their own %j in the log names (or pass
# --output=.../%x_%A_%a.out --error=.../%x_%A_%a.err to sbatch).
#
# Order (C = frozen code copy, P = project folder; check squeue -u jn85 first):
#   P0 REPO=$C STEP=t1-manifest sbatch --time=00:15:00 slurm/adni_tau_mni.sh                       ~1 min
#   P1 sbatch --array=0-3%2 --cpus-per-task=6 --mem=24G --time=03:00:00 \
#        --export=ALL,REPO_DIR=$C,CONFIG=$C/preprocessing/config_adni_tau_t1_mni.yaml,MANIFEST=$P/data/manifests/adni_tau_t1_mni.csv,CHUNK_SIZE=51 \
#        $C/preprocessing/slurm/run_array.sh                                                   ~1 h per task
#   P2 REPO=$C STEP=t1-qc sbatch --time=00:30:00 slurm/adni_tau_mni.sh                             minutes
#   P3 REPO=$C STEP=t1-finish sbatch --time=02:00:00 slurm/adni_tau_mni.sh                         ~10-20 s per patient
#   P4s REPO=$C STEP=selftest sbatch --time=00:30:00 slurm/adni_tau_mni.sh                         ~2-5 min
#   P4 REPO=$C STEP=pet sbatch --array=0-3%2 --cpus-per-task=8 --mem=32G --time=12:00:00 slurm/adni_tau_mni.sh
#                                                                    recipe 2, ~6-8 min per patient, <= ~7 h per task
#   P4c (only to recompute the QC of existing outputs, e.g. of pet-copy copies; no image is written)
#      REPO=$C STEP=pet-check sbatch --array=0-3%2 --cpus-per-task=8 --time=06:00:00 slurm/adni_tau_mni.sh
#   P4p (option 'flagged only') REPO=$C STEP=pet-copy EXCLUDE='<ids>' sbatch --time=01:00:00 slurm/adni_tau_mni.sh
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
PET_DATASET=${PET_DATASET:-adni_tau_pet_mni_v2}
REFERENCE_DATASET=${REFERENCE_DATASET-adni_tau_pet_mni}
EXCLUDE=${EXCLUDE:-}
SKIP_SELFTEST=${SKIP_SELFTEST:-}

STEPS="t1-manifest | t1-qc | t1-finish | selftest | pet | pet-check | pet-copy | qc"
case "$CHUNK" in ''|*[!0-9]*) echo "CHUNK must be a positive integer (got '$CHUNK')" >&2; exit 2 ;; esac
case "$STEP" in
    t1-manifest|t1-qc|t1-finish|selftest|pet|pet-check|pet-copy|qc) ;;
    '') echo "STEP is required: $STEPS" >&2; exit 2 ;;
    *) echo "unknown STEP '$STEP' ($STEPS)" >&2; exit 2 ;;
esac
case "$PET_DATASET" in ''|*/*) echo "PET_DATASET must be a folder name under \$PROCESSED (got '$PET_DATASET')" >&2; exit 2 ;; esac
case "$REFERENCE_DATASET" in */*) echo "REFERENCE_DATASET must be a folder name under \$PROCESSED" >&2; exit 2 ;; esac
[ "$REFERENCE_DATASET" = "$PET_DATASET" ] && REFERENCE_DATASET=
if [ "$STEP" = "pet-copy" ] && [ -z "$REFERENCE_DATASET" ]; then
    echo "pet-copy needs a REFERENCE_DATASET different from PET_DATASET" >&2; exit 2
fi

T1P=$PROCESSED/adni_tau_t1
T1M=$PROCESSED/adni_tau_t1_mni
PETP=$PROCESSED/adni_tau_pet
PETM=$PROCESSED/$PET_DATASET
REF=()
[ -n "$REFERENCE_DATASET" ] && REF=(--reference-dir "$PROCESSED/$REFERENCE_DATASET")
SEL=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && { [ "$STEP" = "pet" ] || [ "$STEP" = "pet-check" ] || [ "$STEP" = "t1-finish" ]; }; then
    SEL+=(--start "$((SLURM_ARRAY_TASK_ID * CHUNK))" --end "$(((SLURM_ARRAY_TASK_ID + 1) * CHUNK))")
fi
# shellcheck disable=SC2206  # PATIENTS is a space separated id list
[ -n "$PATIENTS" ] && SEL+=(--patients $PATIENTS)
[ "$OVERWRITE" = "1" ] && [ "$STEP" != "qc" ] && SEL+=(--overwrite)

SELFTEST=(scripts/adni_tau_mni.py selftest --ants --threads "$THREADS")
[ -n "$ANTS_BIN" ] && SELFTEST+=(--ants-bin "$ANTS_BIN")
case "$STEP" in
    t1-manifest) ARGS=(scripts/adni_tau_mni.py t1-manifest --t1-processed "$T1P" --out "$MANIFESTS/adni_tau_t1_mni.csv") ;;
    t1-qc) ARGS=(-m preprocessing qc-summary --out-root "$PROCESSED" --dataset adni_tau_t1_mni
                 --config "$REPO/preprocessing/config_adni_tau_t1_mni.yaml" --png flagged) ;;
    t1-finish) ARGS=(scripts/adni_tau_mni.py t1-finish --t1-processed "$T1P" --t1-mni "$T1M" ${SEL[@]+"${SEL[@]}"}) ;;
    selftest) ARGS=("${SELFTEST[@]}") ;;
    pet|pet-check) ARGS=(scripts/adni_tau_mni.py pet --pet-processed "$PETP" --t1-processed "$T1P" --t1-mni "$T1M"
               --out-dir "$PETM" --threads "$THREADS")
         [ "$STEP" = "pet-check" ] && ARGS+=(--check-only)
         [ -n "$ANTS_BIN" ] && ARGS+=(--ants-bin "$ANTS_BIN")
         ARGS+=(${REF[@]+"${REF[@]}"} ${SEL[@]+"${SEL[@]}"}) ;;
    pet-copy) ARGS=(scripts/adni_tau_mni.py pet-copy "${REF[@]}" --out-dir "$PETM")
         # shellcheck disable=SC2206  # EXCLUDE is a space separated id list
         [ -n "$EXCLUDE" ] && ARGS+=(--exclude $EXCLUDE)
         ARGS+=(${SEL[@]+"${SEL[@]}"}) ;;
    qc) ARGS=(scripts/adni_tau_mni.py qc --pet-mni "$PETM" --t1-mni "$T1M")
        [ -n "$PATIENTS" ] && ARGS+=(--patients $PATIENTS) ;;
esac
PRE=0
[ "$STEP" = "pet" ] && [ "$SKIP_SELFTEST" != "1" ] && PRE=1

if [ "${BGR_DRY_RUN:-}" = "1" ]; then
    [ "$PRE" = "1" ] && echo "RUN selftest: python ${SELFTEST[*]}"
    echo "RUN $STEP: python ${ARGS[*]}"
    exit 0
fi

export TMPDIR=${SCRATCH_ROOT:-/scratch}/${SLURM_JOB_ID:-manual}
mkdir -p "$TMPDIR" "$MANIFESTS"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  task ${SLURM_ARRAY_TASK_ID:-none}  repo $(git -C "$REPO" log --oneline -1 2>/dev/null || echo "$REPO (no git)")  step $STEP"
run() { singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' mni "$REPO" "$@" </dev/null; }
status=0
if [ "$PRE" = "1" ]; then
    run "${SELFTEST[@]}" || { status=$?; echo "selftest --ants FAILED (exit $status): pet not started"; exit "$status"; }
fi
run "${ARGS[@]}" || status=$?
echo "finished adni_tau_mni STEP=$STEP exit code $status"
exit "$status"
