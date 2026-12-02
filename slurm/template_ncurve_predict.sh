#!/bin/bash
#SBATCH --job-name=bgr-lt-ncp
#SBATCH -A qtim
#SBATCH -p rtx6000
#SBATCH --gpus=1
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Learned template, group-size curve (design .agents/tasks/learned-template/design.md 10, 15.4
# item 5): predict.py run on every Mindboggle subset of scripts/make_subsets.py for every arm.
# ARMS = space list of NAME:CKPT[:TEMPLATE] (TEMPLATE = predict --template, default auto; use jacw
# for r1_v3_gB so its plain mean and A_J are both written). Per arm and subset file
# $SUBSETS/N<n>_r<r>.txt:
#   predict.py run --checkpoint CKPT --processed-dir $PROCESSED --grid-reference $GRID_REF
#     --branches deform --tta none --recenter 2 --template TEMPLATE --subjects-file <list>
#     --out $PROJ/results/template_ncurve/<NAME>/N<n>_r<r>/fields
# A subset whose fields/predict.json has status ok is skipped (resumable); an earlier failed
# attempt (predict.json without status ok, or a non-empty fields folder without predict.json,
# e.g. killed by the time limit) is rerun with --overwrite, so resubmitting the same line resumes.
# A failing run is reported and the loop continues; exit = number of failed runs. Evaluate
# afterwards with slurm/template_ncurve_eval.sh (afterok on the last predict job; a timed-out
# predict job never satisfies afterok, so resubmit it first and cancel / resubmit the eval).
# DO NOT submit without Jay's approval (cluster-access rules); account qtim only; at most two
# active jobs.
#
# Env: ARMS (required), SUBSETS ($PROJ/results/template_ncurve/subsets), PROCESSED
# ($PROJ/data/processed/mindboggle), GRID_REF ($PROJ/data/target_grid/target_grid.json), ROOT
# ($PROJ/results/template_ncurve), EXTRA (more predict.py run flags), REPO, SIF, SCRATCH_ROOT
# (/scratch), BGR_DRY_RUN (1 = validate, print one 'PREDICT <name> <subset>: python predict.py ...'
# line per run and exit 0; nothing is run or written).
# Cost (estimate, RTX 6000 24 GB, level-1 GPU peak ~11 GB at N 101): 16 subsets per arm, 346
# subject predictions + 16 model loads + 2 re-centering rounds per run + the Jacobian-weighted
# vote -> ~2 h per arm (the N 101 subset alone ~40 min); at most 3 arms per 8 h job.
#   ARMS="r1_v3_gB_lt_v2:$R/r1_v3_gB_lt_v2/ckpt/last r1_v3_gB:$R/r1_v3_gB/ckpt/last:jacw" sbatch slurm/template_ncurve_predict.sh
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
ARMS=${ARMS:-}
ROOT=${ROOT:-$PROJ/results/template_ncurve}
SUBSETS=${SUBSETS:-$ROOT/subsets}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
GRID_REF=${GRID_REF:-$PROJ/data/target_grid/target_grid.json}
EXTRA=${EXTRA:-}
BGR_DRY_RUN=${BGR_DRY_RUN:-}

die() { echo "ERROR: $*" >&2; exit 2; }
[ -n "$ARMS" ] || die "set ARMS (space list of NAME:CKPT[:TEMPLATE])"
NAME_RE='^[A-Za-z0-9._-]+$'
for e in $ARMS; do
    name=${e%%:*}
    rest=${e#*:}
    [ "$rest" != "$e" ] && [ -n "$rest" ] || die "ARMS entry '$e' needs NAME:CKPT[:TEMPLATE]"
    [[ "$name" =~ $NAME_RE ]] || die "bad arm name '$name' (letters, digits, . _ - only)"
    case "$rest" in
        *:auto|*:mean|*:jacw|*:learned) ;;
        *:*) die "ARMS entry '$e': TEMPLATE must be auto, mean, jacw or learned" ;;
    esac
done
[ -d "$SUBSETS" ] || die "SUBSETS $SUBSETS is not a directory (run scripts/make_subsets.py first)"
LISTS=$(cd "$SUBSETS" && ls N*_r*.txt 2>/dev/null | sort -t_ -k1.2n -k2.2n)
[ -n "$LISTS" ] || die "no N<n>_r<r>.txt subset files in $SUBSETS"

if [ "$BGR_DRY_RUN" != "1" ]; then
    export TMPDIR=${SCRATCH_ROOT:-/scratch}/${SLURM_JOB_ID:-manual}
    mkdir -p "$TMPDIR" "$ROOT"
    echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1)"
fi
fails=0
for e in $ARMS; do
    name=${e%%:*}
    rest=${e#*:}
    tpl=auto
    ckpt=$rest
    case "$rest" in *:auto|*:mean|*:jacw|*:learned) tpl=${rest##*:}; ckpt=${rest%:*} ;; esac
    for lst in $LISTS; do
        sub=${lst%.txt}
        out=$ROOT/$name/$sub/fields
        ow=""
        if [ "$BGR_DRY_RUN" != "1" ]; then
            if [ -f "$out/predict.json" ] && grep -q '"status": "ok"' "$out/predict.json"; then
                echo "=== $name $sub: done, skipped"
                continue
            fi
            # A failed run (predict.json without status ok) or one killed before predict.json was
            # written (time limit: files but no predict.json) reruns with --overwrite (review N3).
            if [ -n "$(ls -A "$out" 2>/dev/null)" ]; then ow="--overwrite"; fi
        fi
        ARGV=(predict.py run --checkpoint "$ckpt" --processed-dir "$PROCESSED" --grid-reference "$GRID_REF"
              --branches deform --tta none --recenter 2 --template "$tpl" --subjects-file "$SUBSETS/$lst"
              --out "$out")
        if [ -n "$ow" ]; then ARGV+=("$ow"); fi
        if [ "$BGR_DRY_RUN" = "1" ]; then
            echo "PREDICT $name $sub: python ${ARGV[*]} $EXTRA"
            continue
        fi
        mkdir -p "$out"
        echo "=== $name $sub start $(date -Is)"
        # shellcheck disable=SC2086
        singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
            ncp "$REPO" "${ARGV[@]}" $EXTRA </dev/null
        rc=$?
        echo "=== $name $sub rc $rc $(date -Is)"
        if [ "$rc" -ne 0 ]; then fails=$((fails + 1)); fi
    done
done
echo "finished template_ncurve_predict: $fails failed run(s)"
exit "$fails"
