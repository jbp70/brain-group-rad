#!/bin/bash
#SBATCH --job-name=bgr-lt-eval
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Learned template (design .agents/tasks/learned-template/design.md 10, 15.4 item 2): CPU
# evaluation of the arms' Mindboggle predictions (tf10_nv.sif, numpy / scipy; template_loo.py
# imports TensorFlow on the CPU for a head). Per NAME (a results/predict_mindboggle/<NAME> run of
# predict_mindboggle.sh with --template jacw or learned, e.g. r1_v3_gB_lt_v0_tta_flip8_rc2):
#   1. template-only evaluation (--pairs none --forward-metrics, convention xyz +++ mm) with
#      atlas_mean.nii.gz / atlas_seg_vote.nii.gz -> results/eval_mindboggle/<NAME>_mean
#   2. the same with atlas_jacw.nii.gz / atlas_seg.nii.gz -> results/eval_mindboggle/<NAME>_jacw,
#      skipped when the predict run's selected template is jacw itself (predict.json
#      template.used; its eval_template folder is that evaluation)
#   3. scripts/template_detail.py over the arm's atlases (mean, jacw, learned if present; regions
#      of atlas_seg.nii.gz; fake-sharpness monitors from template_stats.npz) -> $DETAIL/<NAME>
#   4. scripts/atlas_sharpness_decomp.py run on the predict run's eval_template/summary.json
#      -> $DECOMP/<NAME>
#   5. scripts/template_loo.py (all subjects; --checkpoint auto = the run's head when it used
#      learned) -> results/template_loo/<NAME>
# then for every BASELINE (a results/eval_mindboggle/<B> folder): template_detail.py on its atlas
# (--eval-summary) -> $DETAIL/<B>, and a symlink of its existing decomposition
# results/atlas_sharpness/decomp_mindboggle/<B> into $DECOMP (when present); finally
# atlas_sharpness_decomp.py report over $DECOMP and scripts/moved_detail.py for the arms ->
# $DETAIL/moved_detail/<NAMES joined by +>. Finished parts are skipped (summary.json exists; DETAIL
# is a fixed folder, not per job), so a resubmission, or a later job that lists the same arms or
# baselines, resumes instead of recomputing. Do not run two jobs on the same parts at the same
# time (chain them with --dependency=afterany). A failing part is reported and the job
# continues; exit = number of failed parts.
# Nothing compares a done marker with the arm's current predictions: after re-predicting an arm
# under the same NAME, delete results/eval_mindboggle/<NAME>_{mean,jacw}, $DETAIL/<NAME>,
# $DECOMP/<NAME>, results/template_loo/<NAME> and $DETAIL/moved_detail/<sets with NAME> first.
# DO NOT submit without Jay's approval (cluster-access rules); account qtim only.
#
# Env: NAMES (required, space list), BASELINES (default 'r1_v3_gB_tta_flip8_rc2
# r1_v3_gB_tta_flip8_rc2_jacw multimorph_baseline ants_syn'; empty = none), PROCESSED
# ($PROJ/data/processed/mindboggle), DETAIL ($PROJ/results/template_detail/lt), DECOMP
# ($PROJ/results/atlas_sharpness/decomp_lt), WORKERS (SLURM_CPUS_PER_TASK, 12), REPO, SIF,
# BGR_DRY_RUN (1 = print every 'RUN <part>: python ...' line and exit 0; nothing is run or written).
# Cost (estimates): template-only eval ~5-10 min per atlas on 12 workers; template_detail ~2-4 min
# per call (20 native spectra); decomposition ~10 min per arm; template_loo ~10-20 s per subject
# (+ one CPU head pass ~0.5 min per subject for learned) -> ~1.5-2.5 h per arm.
#   NAMES="r1_v3_gB_lt_v0_tta_flip8_rc2 r1_v3_gB_lt_v1_tta_flip8_rc2" sbatch slurm/template_eval_arm.sh
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
JOB_ID=${SLURM_JOB_ID:-manual}
NAMES=${NAMES:-}
BASELINES=${BASELINES-r1_v3_gB_tta_flip8_rc2 r1_v3_gB_tta_flip8_rc2_jacw multimorph_baseline ants_syn}
DETAIL=${DETAIL:-$PROJ/results/template_detail/lt}
DECOMP=${DECOMP:-$PROJ/results/atlas_sharpness/decomp_lt}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-12}}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
R=$PROJ/results
CONV="--components xyz --signs +++ --units mm"

die() { echo "ERROR: $*" >&2; exit 2; }
[ -n "$NAMES" ] || die "set NAMES (space list of results/predict_mindboggle run names)"
case "$WORKERS" in ''|*[!0-9]*|0) die "WORKERS must be a positive integer, got '$WORKERS'";; esac
NAME_RE='^[A-Za-z0-9._-]+$'
for n in $NAMES $BASELINES; do [[ "$n" =~ $NAME_RE ]] || die "bad name '$n' (letters, digits, . _ - only)"; done

# predict.json template.used of a predict run (json.dump indent=1: the first "used" after "template": {).
tpl_used() { awk 'f && /"used":/ { sub(/.*"used": *"/, ""); sub(/".*/, ""); print; exit } /"template": *\{/ { f = 1 }' "$1" 2>/dev/null; }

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
        lt "$REPO" "$@" </dev/null
    local rc=$?
    echo "=== $label rc $rc"
    if [ "$rc" -ne 0 ]; then fails=$((fails + 1)); fi
}
missing() { echo "MISSING $1 ($2)"; fails=$((fails + 1)); }

if [ "$BGR_DRY_RUN" != "1" ]; then
    mkdir -p "$DETAIL" "$DECOMP"
    echo "host $(hostname)  job $JOB_ID  repo $(git -C "$REPO" log --oneline -1)"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
fi
echo "names: $NAMES | baselines: ${BASELINES:-none} | detail $DETAIL | decomp $DECOMP | workers $WORKERS"

ORDER=""
MD=()
for n in $NAMES; do
    F=$R/predict_mindboggle/$n/fields
    FWD="$F/{subject_dir}_fwd.nii.gz"
    INV="$F/{subject_dir}_inv.nii.gz"
    if [ "$BGR_DRY_RUN" != "1" ] && [ ! -f "$F/predict.json" ]; then missing "$F/predict.json" "$n"; continue; fi
    used=$(tpl_used "$F/predict.json")
    # shellcheck disable=SC2086
    part "$n eval mean" "$R/eval_mindboggle/${n}_mean/summary.json" -m evaluation run --processed-dir "$PROCESSED" \
        --method "${n}_mean" --fwd "$FWD" --inv "$INV" --atlas "$F/atlas_mean.nii.gz" \
        --atlas-seg "$F/atlas_seg_vote.nii.gz" $CONV --pairs none --forward-metrics --workers "$WORKERS" \
        --out "$R/eval_mindboggle/${n}_mean"
    if [ "$used" = jacw ]; then
        echo "=== $n eval jacw: skipped (the predict run's template is jacw: $R/predict_mindboggle/$n/eval_template)"
    else
        # shellcheck disable=SC2086
        part "$n eval jacw" "$R/eval_mindboggle/${n}_jacw/summary.json" -m evaluation run --processed-dir "$PROCESSED" \
            --method "${n}_jacw" --fwd "$FWD" --inv "$INV" --atlas "$F/atlas_jacw.nii.gz" \
            --atlas-seg "$F/atlas_seg.nii.gz" $CONV --pairs none --forward-metrics --workers "$WORKERS" \
            --out "$R/eval_mindboggle/${n}_jacw"
    fi
    ATL=(--atlas "mean=$F/atlas_mean.nii.gz" --atlas "jacw=$F/atlas_jacw.nii.gz")
    if [ "$used" = learned ] || { [ "$BGR_DRY_RUN" != "1" ] && [ -f "$F/atlas_learned.nii.gz" ]; }; then
        ATL+=(--atlas "learned=$F/atlas_learned.nii.gz")
    fi
    part "$n template_detail" "$DETAIL/$n/summary.json" scripts/template_detail.py --processed-dir "$PROCESSED" \
        --atlas-seg "$F/atlas_seg.nii.gz" "${ATL[@]}" --stats "$F/template_stats.npz" --out "$DETAIL/$n"
    part "$n decomposition" "$DECOMP/$n/summary.json" scripts/atlas_sharpness_decomp.py run \
        --processed-dir "$PROCESSED" --name "$n" --eval-summary "$R/predict_mindboggle/$n/eval_template/summary.json" \
        --out "$DECOMP" --workers "$WORKERS"
    part "$n template_loo" "$R/template_loo/$n/summary.json" scripts/template_loo.py --predict-dir "$F" \
        --processed-dir "$PROCESSED" --checkpoint auto --out "$R/template_loo/$n"
    ORDER="$ORDER,$n"
    MD+=(--method "$n=$F/{subject_dir}_moved.nii.gz,$FWD")
done

for b in $BASELINES; do
    S=$R/eval_mindboggle/$b/summary.json
    if [ "$BGR_DRY_RUN" != "1" ] && [ ! -f "$S" ]; then missing "$S" "baseline $b"; continue; fi
    part "$b template_detail" "$DETAIL/$b/summary.json" scripts/template_detail.py --processed-dir "$PROCESSED" \
        --eval-summary "$b=$S" --out "$DETAIL/$b"
    src=$R/atlas_sharpness/decomp_mindboggle/$b
    if [ "$BGR_DRY_RUN" = "1" ]; then
        echo "LINK $DECOMP/$b -> $src (if $src/summary.json exists)"
        ORDER="$ORDER,$b"
    elif [ -f "$src/summary.json" ]; then
        [ -e "$DECOMP/$b" ] || ln -s "$src" "$DECOMP/$b"
        ORDER="$ORDER,$b"
    else
        echo "NOTE: no decomposition of baseline $b in $src (not linked)"
    fi
done
part "decomposition report" "" scripts/atlas_sharpness_decomp.py report --out "$DECOMP" --order "${ORDER#,}"
# One moved_detail folder per NAMES set (DETAIL is fixed, so a job with other arms must not skip it).
# shellcheck disable=SC2086
MD_KEY=$(echo $NAMES | tr ' ' '+')
part "moved_detail" "$DETAIL/moved_detail/$MD_KEY/summary.json" scripts/moved_detail.py --processed-dir "$PROCESSED" \
    --out "$DETAIL/moved_detail/$MD_KEY" --workers "$WORKERS" "${MD[@]}"
echo "finished template_eval_arm: $fails failed part(s)"
exit "$fails"
