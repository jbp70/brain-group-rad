#!/bin/bash
#SBATCH --job-name=bgr-atlasgan-eval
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
# Atlas-GAN baseline: CPU evaluation of the Mindboggle predictions of slurm/atlasgan_mindboggle.sh.
# DO NOT submit without Jay's approval (account qtim only). This script only sets the Atlas-GAN
# defaults and then runs slurm/aladdin_eval.sh UNCHANGED (tf10_nv.sif, numpy / scipy only), so both
# baselines get exactly the same 6 parts:
#   1. all pairs + forward metrics with the LEARNED template (atlas.nii.gz / atlas_seg.nii.gz)
#      -> results/eval_mindboggle/$NAME (forward_lncc is out-of-sample: the template was learned on
#      LUMIR train; compare it with our leave-one-out forward LNCC, not the inclusive one)
#   2. template-only with the mean of the warped subjects (atlas_mean.nii.gz) -> ${NAME}_mean
#   3. scripts/template_detail.py (learned= and mean= atlases) -> $DETAIL/$NAME
#   4. scripts/atlas_sharpness_decomp.py run + report -> $DECOMP/$NAME (existing decompositions of
#      ours, MultiMorph and ANTs symlinked into $DECOMP, never written)
#   5. scripts/moved_detail.py (sulcal CSF) for $NAME and $OURS -> $DETAIL/moved_detail/$NAME+$OURS
#   6. paired stats ($STATS) eval_mindboggle/$OURS vs $NAME and ${OURS}_mean vs ${NAME}_mean
#      -> $PROJ/scratch/agent/final_comparison/${OURS}_vs_$NAME[_mean]
# Finished parts are skipped, so resubmitting the identical line resumes; exit = number of failed
# parts (2 = refused setting or missing input before any part). Messages of aladdin_eval.sh name the
# Aladdin scripts ("run slurm/aladdin_mindboggle.sh first" means slurm/atlasgan_mindboggle.sh here).
#
# Submit (from the repo clone, or REPO=<frozen code copy>):
#   sbatch slurm/atlasgan_eval.sh
#   or after the inference job:  sbatch --dependency=afterok:<mb job> slurm/atlasgan_eval.sh
#
# Env (Atlas-GAN defaults set here): NAME (atlasgan), PRED ($PROJ/baselines/atlasgan/
# mindboggle_results/$NAME), DETAIL ($PROJ/results/template_detail/atlasgan), DECOMP
# ($PROJ/results/atlas_sharpness/decomp_atlasgan), PROJ, REPO; passed through to aladdin_eval.sh:
# OURS (r1_v3_gB_lt_v2_tta_flip8_rc2), STATS, PROCESSED, WORKERS, SIF, BGR_DRY_RUN (1 = print every
# 'RUN <part>: python ...' line and exit 0; nothing is run or written).
set -uo pipefail
export PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
export REPO=${REPO:-$PROJ/brain-group-rad}
export NAME=${NAME:-atlasgan}
export PRED=${PRED:-$PROJ/baselines/atlasgan/mindboggle_results/$NAME}
export DETAIL=${DETAIL:-$PROJ/results/template_detail/atlasgan}
export DECOMP=${DECOMP:-$PROJ/results/atlas_sharpness/decomp_atlasgan}
EVAL="$REPO/slurm/aladdin_eval.sh"
[ -f "$EVAL" ] || { echo "ERROR: missing $EVAL (REPO=$REPO)" >&2; exit 2; }
echo "atlasgan_eval: NAME $NAME  PRED $PRED  DETAIL $DETAIL  DECOMP $DECOMP  -> $EVAL"
exec bash "$EVAL"
