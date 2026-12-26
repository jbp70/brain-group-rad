#!/bin/bash
#SBATCH --job-name=bgr-atlasmorph-eval
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# AtlasMorph baseline: CPU evaluation of the Mindboggle predictions of slurm/atlasmorph_mindboggle.sh
# (tf10_nv.sif, numpy / scipy only). Same parts as slurm/aladdin_eval.sh with AtlasMorph defaults.
# DO NOT submit without Jay's approval (account qtim only).
#   1. all pairs + forward metrics with the LEARNED template (atlas.nii.gz / atlas_seg.nii.gz):
#      evaluation run --pairs all --forward-metrics -> results/eval_mindboggle/$NAME
#      (forward_lncc is out-of-sample: the template was learned on LUMIR train; compare it with our
#      leave-one-out forward LNCC results/template_loo/<arm>/summary.json, not the inclusive one)
#   2. template-only with the mean of the warped subjects (atlas_mean.nii.gz) -> ${NAME}_mean
#   3. scripts/template_detail.py, atlases learned= and mean=, regions of atlas_seg.nii.gz
#      -> $DETAIL/$NAME
#   4. scripts/atlas_sharpness_decomp.py run on part 1's summary.json -> $DECOMP/$NAME; symlinks of
#      the existing decompositions (decomp_lt/$OURS, decomp_mindboggle/{r1_v3_gB_tta_flip8_rc2,
#      multimorph_baseline,ants_syn}, decomp_aladdin/aladdin) into $DECOMP when present; report over
#      $DECOMP
#   5. scripts/moved_detail.py (sulcal CSF) for $NAME and $OURS -> $DETAIL/moved_detail/$NAME+$OURS
#   6. paired stats ($STATS, untracked copy of .agents/tasks/final-comparison/paired_stats.py):
#      eval_mindboggle/$OURS vs $NAME and ${OURS}_mean vs ${NAME}_mean
#      -> $PROJ/scratch/agent/final_comparison/${OURS}_vs_$NAME[_mean] (skipped with a NOTE when
#      $STATS or an input folder is missing)
# Finished parts are skipped (their summary.json / compare.json exists), so resubmitting the
# identical line resumes. Never writes into decomp_lt, decomp_mindboggle, template_detail/lt,
# decomp_aladdin or template_detail/aladdin (refused). A failing part is reported and the job
# continues; exit = number of failed parts.
#
# Submit (from the frozen code copy AMC):  REPO=$AMC sbatch slurm/atlasmorph_eval.sh
#   or after the inference job:          REPO=$AMC sbatch --dependency=afterok:<mb job> slurm/atlasmorph_eval.sh
#
# Env: NAME (default atlasmorph), PRED (default $PROJ/baselines/atlasmorph/mindboggle_results/$NAME),
# OURS (default r1_v3_gB_lt_v2_tta_flip8_rc2), DETAIL ($PROJ/results/template_detail/atlasmorph),
# DECOMP ($PROJ/results/atlas_sharpness/decomp_atlasmorph), STATS ($PROJ/scratch/agent/
# final_comparison/paired_stats.py), PROCESSED ($PROJ/data/processed/mindboggle), WORKERS
# (SLURM_CPUS_PER_TASK, 8), PROJ, REPO, SIF, BGR_DRY_RUN (1 = print every 'RUN <part>: python ...'
# line and exit 0; nothing is run or written).
# Cost (estimates, as Aladdin): all-pairs eval ~2 h on 8 workers (10100 pairs); template-only ~10 min;
# template_detail ~5 min; decomposition ~10-30 min; moved_detail ~10 min; paired stats < 1 min.
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
export MPLCONFIGDIR=$PROJ/scratch/mplconfig    # matplotlib config/font cache (decomp report plot): never in $HOME
export SINGULARITYENV_MPLCONFIGDIR=$MPLCONFIGDIR
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
JOB_ID=${SLURM_JOB_ID:-manual}
R=$PROJ/results
NAME=${NAME:-atlasmorph}
PRED=${PRED:-$PROJ/baselines/atlasmorph/mindboggle_results/$NAME}
OURS=${OURS:-r1_v3_gB_lt_v2_tta_flip8_rc2}
DETAIL=${DETAIL:-$R/template_detail/atlasmorph}
DECOMP=${DECOMP:-$R/atlas_sharpness/decomp_atlasmorph}
STATS=${STATS:-$PROJ/scratch/agent/final_comparison/paired_stats.py}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
CONV="--components xyz --signs +++ --units mm"
REF_DECOMP="$R/atlas_sharpness/decomp_lt/$OURS $R/atlas_sharpness/decomp_mindboggle/r1_v3_gB_tta_flip8_rc2
$R/atlas_sharpness/decomp_mindboggle/multimorph_baseline $R/atlas_sharpness/decomp_mindboggle/ants_syn
$R/atlas_sharpness/decomp_aladdin/aladdin"

die() { echo "ERROR: $*" >&2; exit 2; }
case "$WORKERS" in ''|*[!0-9]*|0) die "WORKERS must be a positive integer, got '$WORKERS'";; esac
NAME_RE='^[A-Za-z0-9._-]+$'
for n in "$NAME" "$OURS"; do [[ "$n" =~ $NAME_RE ]] || die "bad name '$n' (letters, digits, . _ - only)"; done
norm() { echo "${1%/}"; }
for p in "$R/atlas_sharpness/decomp_lt" "$R/atlas_sharpness/decomp_mindboggle" "$R/template_detail/lt" \
         "$R/atlas_sharpness/decomp_aladdin" "$R/template_detail/aladdin"; do
    [ "$(norm "$DECOMP")" = "$p" ] && die "DECOMP must not be $p (shared folder of other runs)"
    [ "$(norm "$DETAIL")" = "$p" ] && die "DETAIL must not be $p (shared folder of other runs)"
done

fails=0
part() {    # part <label> <done-marker or ''> <python args...>: run one part in the container
    local label="$1" marker="$2"
    shift 2
    if [ "$BGR_DRY_RUN" = "1" ]; then
        echo "RUN $label: python $*"
        return 0
    fi
    if [ -n "$marker" ] && [ -f "$marker" ]; then
        echo "=== $label: done ($marker exists), skipped"
        return 0
    fi
    echo "=== $label $(date -Is): python $*"
    singularity exec -B /autofs -B /scratch -B /cluster -B /space "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        am "$REPO" "$@" </dev/null
    local rc=$?
    echo "=== $label rc $rc"
    if [ "$rc" -ne 0 ]; then fails=$((fails + 1)); fi
}

if [ "$BGR_DRY_RUN" != "1" ]; then
    for f in "$PRED/run_info.json" "$PRED/atlas.nii.gz" "$PRED/atlas_mean.nii.gz" "$PRED/atlas_seg.nii.gz"; do
        [ -f "$f" ] || die "missing $f (run slurm/atlasmorph_mindboggle.sh first)"
    done
    mkdir -p "$DETAIL" "$DECOMP"
    echo "host $(hostname)  job $JOB_ID  repo $(git -C "$REPO" log --oneline -1 2>/dev/null)"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
fi
echo "name $NAME | pred $PRED | ours $OURS | detail $DETAIL | decomp $DECOMP | workers $WORKERS"
FWD="$PRED/{subject_dir}_fwd.nii.gz"
INV="$PRED/{subject_dir}_inv.nii.gz"

# 1. all pairs + forward metrics, learned template
# shellcheck disable=SC2086
part "$NAME eval allpairs" "$R/eval_mindboggle/$NAME/summary.json" -m evaluation run --processed-dir "$PROCESSED" \
    --method "$NAME" --fwd "$FWD" --inv "$INV" --atlas "$PRED/atlas.nii.gz" --atlas-seg "$PRED/atlas_seg.nii.gz" \
    $CONV --pairs all --forward-metrics --workers "$WORKERS" --out "$R/eval_mindboggle/$NAME"
# 2. template-only, mean of the warped subjects
# shellcheck disable=SC2086
part "$NAME eval mean" "$R/eval_mindboggle/${NAME}_mean/summary.json" -m evaluation run --processed-dir "$PROCESSED" \
    --method "${NAME}_mean" --fwd "$FWD" --inv "$INV" --atlas "$PRED/atlas_mean.nii.gz" \
    --atlas-seg "$PRED/atlas_seg.nii.gz" $CONV --pairs none --forward-metrics --workers "$WORKERS" \
    --out "$R/eval_mindboggle/${NAME}_mean"
# 3. template detail (learned and mean atlas)
part "$NAME template_detail" "$DETAIL/$NAME/summary.json" scripts/template_detail.py --processed-dir "$PROCESSED" \
    --atlas-seg "$PRED/atlas_seg.nii.gz" --atlas "learned=$PRED/atlas.nii.gz" --atlas "mean=$PRED/atlas_mean.nii.gz" \
    --out "$DETAIL/$NAME"
# 4. sharpness decomposition + report with the existing decompositions (symlinked, never written)
part "$NAME decomposition" "$DECOMP/$NAME/summary.json" scripts/atlas_sharpness_decomp.py run \
    --processed-dir "$PROCESSED" --name "$NAME" --eval-summary "$R/eval_mindboggle/$NAME/summary.json" \
    --out "$DECOMP" --workers "$WORKERS"
ORDER=""
for src in $REF_DECOMP; do
    b=$(basename "$src")
    if [ "$BGR_DRY_RUN" = "1" ]; then
        echo "LINK $DECOMP/$b -> $src (if $src/summary.json exists)"
        ORDER="$ORDER,$b"
    elif [ -f "$src/summary.json" ]; then
        [ -e "$DECOMP/$b" ] || ln -s "$src" "$DECOMP/$b"
        ORDER="$ORDER,$b"
    else
        echo "NOTE: no decomposition in $src (not linked)"
    fi
done
part "decomposition report" "" scripts/atlas_sharpness_decomp.py report --out "$DECOMP" --order "${ORDER#,},$NAME"
# 5. sulcal CSF / moved-image detail, AtlasMorph vs ours
OF=$R/predict_mindboggle/$OURS/fields
part "moved_detail" "$DETAIL/moved_detail/$NAME+$OURS/summary.json" scripts/moved_detail.py --processed-dir "$PROCESSED" \
    --out "$DETAIL/moved_detail/$NAME+$OURS" --workers "$WORKERS" \
    --method "$NAME=$PRED/{subject_dir}_moved.nii.gz,$FWD" \
    --method "$OURS=$OF/{subject_dir}_moved.nii.gz,$OF/{subject_dir}_fwd.nii.gz"
# 6. paired stats (ours vs AtlasMorph; 'better' = ours better)
FC=$PROJ/scratch/agent/final_comparison
for suf in "" _mean; do
    m=$R/eval_mindboggle/$OURS$suf
    ref=$R/eval_mindboggle/$NAME$suf
    o=$FC/${OURS}_vs_$NAME$suf
    if [ "$BGR_DRY_RUN" != "1" ]; then
        if [ ! -f "$STATS" ]; then echo "NOTE: $STATS missing, paired stats$suf skipped"; continue; fi
        if [ ! -d "$m" ] || [ ! -d "$ref" ]; then echo "NOTE: $m or $ref missing, paired stats$suf skipped"; continue; fi
    fi
    part "paired stats$suf" "$o/compare.json" "$STATS" --method "$m" --refs "$ref" --out "$o"
done
echo "finished atlasmorph_eval: $fails failed part(s)"
exit "$fails"
