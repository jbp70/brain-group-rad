#!/bin/bash
#SBATCH --job-name=bgr-lt-nce
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Learned template, group-size curve evaluation (design .agents/tasks/learned-template/design.md
# 10, 15.4 item 5; CPU, tf10_nv.sif). For every $ROOT/<name>/N<n>_r<r>/fields folder of
# slurm/template_ncurve_predict.sh whose predict.json has status ok (names from NAMES, default
# every folder of $ROOT except subsets and _*):
#   eval_<t>   template-only evaluation (--pairs none --forward-metrics, --subjects-file
#              $SUBSETS/N<n>_r<r>.txt, convention xyz +++ mm) for t = mean (atlas_mean.nii.gz +
#              atlas_seg_vote.nii.gz, or atlas.nii.gz + atlas_seg.nii.gz for a --template mean run),
#              jacw (atlas_jacw.nii.gz + atlas_seg.nii.gz) and learned (atlas_learned.nii.gz +
#              atlas_seg.nii.gz) when the files exist
#   loo        scripts/template_loo.py --checkpoint auto (needs template_stats.npz)
#   detail     scripts/template_detail.py over the run's atlases (regions of atlas_seg.nii.gz)
# then scripts/template_ncurve_table.py --root $ROOT --out $ROOT/_table (table.csv / table.md /
# ncurve.png). Finished parts are skipped (summary.json exists); a failing part is reported and
# the job continues; exit = number of failed parts.
# DO NOT submit without Jay's approval (cluster-access rules); account qtim only. Typically
# submitted with --dependency=afterok:<template_ncurve_predict job>.
#
# Env: ROOT ($PROJ/results/template_ncurve), SUBSETS ($ROOT/subsets), NAMES (space list, default
# all), PROCESSED ($PROJ/data/processed/mindboggle), WORKERS (SLURM_CPUS_PER_TASK, 8), REPO, SIF,
# BGR_DRY_RUN (1 = print every 'RUN <part>: python ...' line and exit 0; nothing is run or written).
# Cost (estimate): per subset of N subjects ~3 template-only evals (~3-5 s per subject on 8
# workers each), template_loo ~10-20 s per subject, template_detail ~2-4 min -> ~3-5 h per 5 arms.
#   sbatch --dependency=afterok:<job> slurm/template_ncurve_eval.sh
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
ROOT=${ROOT:-$PROJ/results/template_ncurve}
SUBSETS=${SUBSETS:-$ROOT/subsets}
NAMES=${NAMES:-}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
CONV="--components xyz --signs +++ --units mm"

die() { echo "ERROR: $*" >&2; exit 2; }
case "$WORKERS" in ''|*[!0-9]*|0) die "WORKERS must be a positive integer, got '$WORKERS'";; esac
[ -d "$ROOT" ] || die "ROOT $ROOT is not a directory"
[ -d "$SUBSETS" ] || die "SUBSETS $SUBSETS is not a directory"
if [ -z "$NAMES" ]; then
    NAMES=$(cd "$ROOT" && for d in */; do d=${d%/}; case "$d" in subsets|_*) ;; *) echo "$d";; esac; done)
fi
[ -n "$NAMES" ] || die "no arm folders in $ROOT"

fails=0
part() {    # part <label> <done-marker> <python args...>
    local label="$1" marker="$2"
    shift 2
    if [ "$BGR_DRY_RUN" = "1" ]; then
        echo "RUN $label: python $*"
        return 0
    fi
    if [ -n "$marker" ] && [ -f "$marker" ]; then
        echo "=== $label: done, skipped"
        return 0
    fi
    echo "=== $label $(date -Is)"
    singularity exec -B /autofs -B /scratch -B /cluster -B /space "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        nce "$REPO" "$@" </dev/null
    local rc=$?
    echo "=== $label rc $rc"
    if [ "$rc" -ne 0 ]; then fails=$((fails + 1)); fi
}

if [ "$BGR_DRY_RUN" != "1" ]; then
    echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1)"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
fi
for name in $NAMES; do
    for run in "$ROOT/$name"/N*_r*; do
        [ -d "$run/fields" ] || continue
        F=$run/fields
        sub=$(basename "$run")
        lst=$SUBSETS/$sub.txt
        if ! grep -q '"status": "ok"' "$F/predict.json" 2>/dev/null; then
            echo "=== $name $sub: no successful prediction ($F/predict.json), skipped"
            continue
        fi
        [ -f "$lst" ] || { echo "MISSING $lst"; fails=$((fails + 1)); continue; }
        FWD="$F/{subject_dir}_fwd.nii.gz"
        INV="$F/{subject_dir}_inv.nii.gz"
        ATL=()
        for kind in mean jacw learned; do
            case "$kind" in
                mean) a=$F/atlas_mean.nii.gz; s=$F/atlas_seg_vote.nii.gz
                      if [ ! -f "$a" ]; then a=$F/atlas.nii.gz; s=$F/atlas_seg.nii.gz; fi ;;
                *) a=$F/atlas_$kind.nii.gz; s=$F/atlas_seg.nii.gz ;;
            esac
            [ -f "$a" ] || continue
            ATL+=(--atlas "$kind=$a")
            # shellcheck disable=SC2086
            part "$name $sub eval $kind" "$run/eval_$kind/summary.json" -m evaluation run --processed-dir "$PROCESSED" \
                --subjects-file "$lst" --method "${name}_${sub}_$kind" --fwd "$FWD" --inv "$INV" --atlas "$a" \
                --atlas-seg "$s" $CONV --pairs none --forward-metrics --workers "$WORKERS" --out "$run/eval_$kind"
        done
        if [ -f "$F/template_stats.npz" ]; then
            part "$name $sub loo" "$run/loo/summary.json" scripts/template_loo.py --predict-dir "$F" \
                --processed-dir "$PROCESSED" --subjects-file "$lst" --checkpoint auto --out "$run/loo"
            part "$name $sub detail" "$run/detail/summary.json" scripts/template_detail.py --processed-dir "$PROCESSED" \
                --atlas-seg "$F/atlas_seg.nii.gz" "${ATL[@]}" --stats "$F/template_stats.npz" --out "$run/detail"
        else
            part "$name $sub detail" "$run/detail/summary.json" scripts/template_detail.py --processed-dir "$PROCESSED" \
                --atlas-seg "$F/atlas_seg.nii.gz" "${ATL[@]}" --out "$run/detail"
        fi
    done
done
part "table" "" scripts/template_ncurve_table.py --root "$ROOT" --out "$ROOT/_table"
echo "finished template_ncurve_eval: $fails failed part(s)"
exit "$fails"
