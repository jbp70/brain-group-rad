#!/bin/bash
#SBATCH --job-name=bgr-mm
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# MultiMorph groupwise baseline on ONE processed group, CPU only (no GPU: MultiMorph ran out of GPU
# memory at N 101 on 48 GB). Runs baselines/multimorph/run_multimorph_group.py in pt_nv.sif: first a
# synthetic convention self-test with a fake model through the real MultiMorph Warp3d (~1 min), then
# one forward pass over the whole group and the per-subject outputs in the evaluation layout
# (--components xyz --signs +++ --units mm): $OUT/<subject_dir>_{fwd,inv,moved,moved_seg}.nii.gz,
# atlas.nii.gz, atlas_seg.nii.gz, run_info.json (done marker; a rerun skips the group).
# DO NOT submit without Jay's approval (cluster-access rules).
#
# Memory: the CPU pass at N 101 measured ~239 GiB MaxRSS (job 10660552), linear in N. N 202 is
# INFEASIBLE (~478 GiB, ~526 GiB with the 10 % margin, > 385 GB of every basic node); the wrapper
# refuses it with exit 3. The PET template experiment uses a seeded N 101 subset for both modalities
# (plan D6). Expected ~1-2 h per modality (forward pass ~7 min on 16 CPUs + writing 404 NIfTIs).
#
# Environment overrides (exported by sbatch):
#   PROCESSED      processed dataset, one common grid (required)
#   OUT            output folder (required)
#   LABEL_NAME     labels_<name>.nii.gz (default synthseg)
#   SUBJECTS_FILE  subject names or folder names, one per line (default empty: all subjects)
#   THREADS        torch threads (default $SLURM_CPUS_PER_TASK)
#   MM             MultiMorph clone (default $PROJ/baselines/multimorph; needs src/ and trained_models/)
#   MODEL          checkpoint (default $MM/trained_models/model_cvpr.pt)
#   SIF            default /autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif
#   PROJ, REPO, SCRATCH_ROOT (parent of TMPDIR, default /scratch)
#   SKIP_SELFTEST=1  skip the self-test;  FORCE=1  run even above the memory estimate (--force)
#   BGR_DRY_RUN=1  print the RUN lines and exit 0
#
# N 101 subset (<m> = t1 or pet; same subset file for both, from pet_template_eval.sh STAGE=subset):
#   PROCESSED=$PROJ/data/processed/adni_tau_<m>_mni SUBJECTS_FILE=$PROJ/results/pet_template/subset_n101.txt \
#     OUT=$PROJ/baselines/multimorph/adni_tau_<m>_n101_results sbatch --job-name=bgr-mm-<m> slurm/multimorph_group.sh
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
MM=${MM:-$PROJ/baselines/multimorph}
MODEL=${MODEL:-$MM/trained_models/model_cvpr.pt}
PROCESSED=${PROCESSED:?set PROCESSED (processed dataset folder)}
OUT=${OUT:?set OUT (output folder)}
LABEL_NAME=${LABEL_NAME:-synthseg}
SUBJECTS_FILE=${SUBJECTS_FILE:-}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-20}}
ARGS=(--multimorph-dir "$MM" --model "$MODEL" --processed-dir "$PROCESSED" --label-name "$LABEL_NAME"
      --out "$OUT" --threads "$THREADS")
[ -n "$SUBJECTS_FILE" ] && ARGS+=(--subjects-file "$SUBJECTS_FILE")
[ "${FORCE:-0}" = "1" ] && ARGS+=(--force)
if [ "${BGR_DRY_RUN:-0}" = "1" ]; then
    [ "${SKIP_SELFTEST:-0}" = "1" ] || echo "RUN self-test: python -u baselines/multimorph/run_multimorph_group.py --self-test --multimorph-dir $MM"
    echo "RUN run: python -u baselines/multimorph/run_multimorph_group.py ${ARGS[*]}"
    exit 0
fi
export TMPDIR=${SCRATCH_ROOT:-/scratch}/${SLURM_JOB_ID:-manual}
mkdir -p "$TMPDIR" "$OUT"
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  threads $THREADS  repo $(git -C "$REPO" log --oneline -1)"
echo "multimorph $(git -C "$MM" log --oneline -1 2>/dev/null)"
run() {
    singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python -u "$@"' \
        mm "$REPO" baselines/multimorph/run_multimorph_group.py "$@" </dev/null
}
if [ "${SKIP_SELFTEST:-0}" != "1" ]; then
    echo "== self-test"
    run --self-test --multimorph-dir "$MM" || { echo "self-test FAILED"; exit 3; }
fi
echo "== run: ${ARGS[*]}"
run "${ARGS[@]}"
rc=$?
[ "$rc" = 3 ] && echo "run refused (memory estimate above the job memory, see the log)"
echo "exit status $rc"
exit $rc
