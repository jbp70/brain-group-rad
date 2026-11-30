#!/bin/bash
#SBATCH --job-name=bgr-sharp-dec
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Atlas sharpness decomposition on Mindboggle (scripts/atlas_sharpness_decomp.py; CPU, tf10_nv.sif,
# numpy/scipy only). One `run` per method (fields + atlas_seg from that method's
# results/eval_mindboggle/<method>/summary.json), then `report` -> $OUT/compare.md + spectra.png.
# Finished methods are skipped (summary.json exists), so a resubmission resumes.
# DO NOT submit without Jay's approval (cluster-access rules).
#
# Env: METHODS (space-separated eval_mindboggle names; 'identity' = affine-aligned inputs),
#      OUT (default $PROJ/results/atlas_sharpness/decomp_mindboggle), WORKERS, LIMIT (smoke: N subjects).
# Cost: ~15-40 s per subject per core (local 15 s) -> ~5-10 min per method on 12 workers;
#       ~1.5 GB per worker + ~0.4 GB per returned accumulator set.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
OUT=${OUT:-$PROJ/results/atlas_sharpness/decomp_mindboggle}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-12}}
LIMIT=${LIMIT:-0}
METHODS=${METHODS:-identity r1_v3_gB_tta_flip8_rc2 r1_v3_gB_tta_none_rc2 multimorph_baseline ants_syn brainmorph_tps0 r1_cfgB_s6000_sm15_real_tta_flip8_rc2 r1_cfgB_s6000_sm12.5_real_tta_flip8_rc2}
mkdir -p "$OUT"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  repo $(git -C "$REPO" log --oneline -1)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py() { singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python scripts/atlas_sharpness_decomp.py "$@"' \
    sharp "$REPO" "$@" </dev/null; }
py selftest --workers 2 || { echo "selftest FAILED"; exit 1; }
fail=0
for m in $METHODS; do
    if [ "$m" = "identity" ]; then
        py run --processed-dir "$PROCESSED" --name identity --identity --out "$OUT" --workers "$WORKERS" --limit "$LIMIT" || fail=1
    else
        S=$PROJ/results/eval_mindboggle/$m/summary.json
        if [ ! -f "$S" ]; then echo "MISSING $S"; fail=1; continue; fi
        py run --processed-dir "$PROCESSED" --name "$m" --eval-summary "$S" --out "$OUT" --workers "$WORKERS" --limit "$LIMIT" || fail=1
    fi
done
py report --out "$OUT" --order "$(echo $METHODS | tr ' ' ',')" || fail=1
# Sulcal-CSF / cortical log-Jacobian per image (scripts/moved_detail.py, run on old models on
# 2026-11-02) for the current methods; uses each method's own moved images. MOVED_DETAIL=0 skips it.
if [ "${MOVED_DETAIL:-1}" = "1" ] && [ "$LIMIT" = "0" ]; then
    MD=()
    for m in $METHODS; do
        [ "$m" = "identity" ] && continue
        S=$PROJ/results/eval_mindboggle/$m/summary.json
        [ -f "$S" ] || continue
        FWD=$(grep -o '"fwd": *"[^"]*"' "$S" | head -1 | sed 's/^"fwd": *"//; s/"$//')
        MOV=${FWD/_fwd.nii.gz/_moved.nii.gz}
        n=$(ls ${MOV/\{subject_dir\}/*} 2>/dev/null | wc -l)
        if [ "$n" -gt 0 ]; then MD+=(--method "$m=$MOV,$FWD"); else echo "moved_detail: no moved images for $m"; fi
    done
    singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python scripts/moved_detail.py "$@"' \
        md "$REPO" --processed-dir "$PROCESSED" --out "$OUT/moved_detail" --workers "$WORKERS" "${MD[@]}" </dev/null || fail=1
fi
echo "exit status $fail"
exit $fail
