#!/bin/bash
#SBATCH --job-name=bgr-jacw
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
# Jacobian-weighted (forward-model) atlases for Mindboggle methods from their existing fields
# (scripts/atlas_jacw.py), then template-only evaluation (slurm/eval_mindboggle.sh, PAIRS=none;
# pair metrics do not depend on the atlas) with
#   <m>_jacw   Jacobian-weighted atlas + Jacobian-weighted label vote
#   <m>_plain  plain mean + majority vote built by the same script (control: isolates the weighting)
# -> results/atlas_jacw/<m>/ and results/eval_mindboggle/<m>_{jacw,plain}/.
# Finished parts are skipped (atlas_jacw.json / summary.json exist).
# DO NOT submit without Jay's approval (cluster-access rules).
# Env: METHODS (eval_mindboggle names), WORKERS.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-12}}
METHODS=${METHODS:-r1_v3_gB_tta_flip8_rc2 r1_v3_gB_tta_none_rc2 multimorph_baseline ants_syn brainmorph_tps0}
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py() { singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' j "$REPO" "$@" </dev/null; }
jget() { grep -o "\"$1\": *\"[^\"]*\"" "$2" | head -1 | sed "s/^\"$1\": *\"//; s/\"\$//"; }
py scripts/atlas_jacw.py selftest --workers 2 || { echo "selftest FAILED"; exit 1; }
fail=0
for m in $METHODS; do
    S=$PROJ/results/eval_mindboggle/$m/summary.json
    [ -f "$S" ] || { echo "MISSING $S"; fail=1; continue; }
    A=$PROJ/results/atlas_jacw/$m
    if [ ! -f "$A/atlas_jacw.json" ]; then
        py scripts/atlas_jacw.py --processed-dir "$PROCESSED" --eval-summary "$S" --out "$A" --workers "$WORKERS" || { fail=1; continue; }
    fi
    FWD=$(jget fwd "$S"); INV=$(jget inv "$S")
    CONV="--components $(jget components "$S") --signs $(jget signs "$S") --units $(jget units "$S")"
    for v in jacw plain; do
        OUT=$PROJ/results/eval_mindboggle/${m}_$v
        [ -f "$OUT/summary.json" ] && { echo "skip $OUT"; continue; }
        if [ $v = jacw ]; then AT=$A/atlas.nii.gz; AS=$A/atlas_seg.nii.gz; else AT=$A/atlas_mean.nii.gz; AS=$A/atlas_seg_vote.nii.gz; fi
        METHOD=${m}_$v FWD="$FWD" INV="$INV" ATLAS="$AT" ATLAS_SEG="$AS" CONV="$CONV" PAIRS=none OUT="$OUT" \
            WORKERS="$WORKERS" bash "$REPO/slurm/eval_mindboggle.sh" || fail=1
    done
done
echo "exit status $fail"
exit $fail
