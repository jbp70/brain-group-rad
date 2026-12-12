#!/bin/bash
#SBATCH --job-name=bgr-pet-eval
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# PET population template (ADNI tau; plan .agents/tasks/pet-template/impl-plan.md D9-D12): CPU
# evaluation of every method x modality with scripts/pet_template_eval.py (tf10_nv.sif, numpy /
# scipy / nibabel; template_loo imports TensorFlow on the CPU only for a learned head). One STAGE
# per job (see the script's docstring for metrics and layout):
#   subset       seeded N 101 patient list (only for spec methods with a subset; the default spec
#                has none: all methods incl. MultiMorph run at N 202; seconds)
#   parts        list every part with its argv (nothing runs)
#   eval         python -m evaluation run per part (synthseg all pairs + --forward-metrics,
#                template-only parts of the non-primary templates, train18 on 4040 seeded pairs),
#                each method x modality behind a check-convention gate
#   consistency  PET-vs-T1 agreement of the pairwise maps per method (PAIRS: all or K)
#   loo          template_loo.py for the 'ours' runs; detail: template_detail.py per atlas
#   table        table.{md,csv,json}; figure: fig_<MODALITY>_atlas.png (figure_atlas.py --column)
# Finished parts are skipped (summary.json exists), so a resubmission resumes; do not run two jobs
# on the same parts at once. A failing or MISSING part is reported and the job continues; exit =
# number of failed parts.
# DO NOT submit without Jay's approval (cluster-access rules); account qtim only.
#
# Env: STAGE (required: subset | parts | eval | consistency | loo | detail | table | figure),
# ONLY (eval / consistency / loo / detail: comma or space list of part names, methods or
# <mod>_<method>, fnmatch patterns, e.g. 't1_ants*'), SPEC (JSON overriding the built-in spec),
# PAIRS (consistency: all or K seeded pairs; default all), WORKERS (SLURM_CPUS_PER_TASK, 12;
# eval / consistency), MODALITY (figure: pet or t1; default pet), PROJ, REPO ($PROJ/brain-group-rad;
# use a frozen code copy, plan D13), SIF (tf10_nv.sif), BGR_DRY_RUN=1 (adds --dry-run: the script
# prints 'RUN <part>: python ...' lines and runs nothing; for STAGE=parts nothing else changes).
#
# Cost (estimates, 12 workers, N 202 = 40,602 ordered pairs): one all-pairs eval part ~4-4.5 h
# (~4 s per pair), a template-only part ~10 min, a train18 part (4,040 pairs) ~25 min, an N 101
# part ~1.2 h; consistency ~3.5 h per method (2 composes, ~3.6 s per pair); loo ~1-2 h per run;
# detail ~5 min per atlas; table / figure minutes.
# Memory at N 202: ~22 GB subject arrays + ~17 GB preloaded forward fields + ~2 GB per worker
# (~65 GB per eval part); consistency preloads 2 x 202 forward fields (~34 GB) + masks.
# Suggested grouping (one job each, 24 h limit; chain with --dependency=afterany when they share
# parts): eval ONLY='t1_*' and ONLY='pet_*' (each ~20-24 h with ANTs / BrainMorph / ours; split
# further, e.g. ONLY='t1_ants* t1_brainmorph*', when a run is late), consistency ONLY='ants
# brainmorph multimorph' / ONLY='ours_*', then loo, detail (after eval:
# the baselines' detail reads their eval summary), table and figure (minutes, --time=01:00:00).
#   STAGE=subset sbatch --time=00:20:00 --mem=16G slurm/pet_template_eval.sh
#   REPO=$C STAGE=eval ONLY='t1_*' sbatch slurm/pet_template_eval.sh
#   REPO=$C STAGE=consistency ONLY='ants brainmorph' sbatch slurm/pet_template_eval.sh
#   REPO=$C STAGE=table sbatch --time=01:00:00 --mem=16G slurm/pet_template_eval.sh
#   BGR_DRY_RUN=1 STAGE=eval bash slurm/pet_template_eval.sh
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
STAGE=${STAGE:-}
ONLY=${ONLY:-}
SPEC=${SPEC:-}
PAIRS=${PAIRS:-}
MODALITY=${MODALITY:-}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-12}}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
JOB_ID=${SLURM_JOB_ID:-manual}

die() { echo "ERROR: $*" >&2; exit 2; }
case "$STAGE" in
    subset|parts|eval|consistency|loo|detail|table|figure) ;;
    '') die "set STAGE (subset | parts | eval | consistency | loo | detail | table | figure)";;
    *) die "unknown STAGE '$STAGE' (subset | parts | eval | consistency | loo | detail | table | figure)";;
esac
case "$WORKERS" in ''|*[!0-9]*|0) die "WORKERS must be a positive integer, got '$WORKERS'";; esac

ARGS=("$STAGE" --proj "$PROJ")
[ -n "$SPEC" ] && ARGS+=(--spec "$SPEC")
case "$STAGE" in
    eval|consistency|loo|detail) [ -n "$ONLY" ] && ARGS+=(--only "$ONLY");;
esac
case "$STAGE" in
    eval|consistency) ARGS+=(--workers "$WORKERS");;
esac
if [ "$STAGE" = consistency ] && [ -n "$PAIRS" ]; then ARGS+=(--pairs "$PAIRS"); fi
if [ "$STAGE" = figure ] && [ -n "$MODALITY" ]; then ARGS+=(--modality "$MODALITY"); fi
if [ "$BGR_DRY_RUN" = "1" ] && [ "$STAGE" != parts ]; then ARGS+=(--dry-run); fi

if [ "$BGR_DRY_RUN" != "1" ]; then
    echo "host $(hostname)  job $JOB_ID  repo $(git -C "$REPO" log --oneline -1 2>/dev/null)"
fi
echo "stage $STAGE | only ${ONLY:-all} | workers $WORKERS | proj $PROJ | repo $REPO"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
singularity exec -B /autofs -B /scratch -B /cluster -B /space "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
    pet "$REPO" scripts/pet_template_eval.py "${ARGS[@]}" </dev/null
rc=$?
echo "finished pet_template_eval $STAGE: exit $rc"
exit "$rc"
