#!/bin/bash
#SBATCH --job-name=bgr-r1
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH --gpus=1
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=128G
#SBATCH --time=60:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Retrain from scratch, level 1 (full resolution, 160x224x192 at 1 mm): three tasks as the third
# stage of a FROZEN level 4 -> level 2 cascade (the m9 recipe; design
# .agents/tasks/retrain-prereqs/design.md sections 4, 6, 16). CASCADE_FROM is REQUIRED on a fresh
# run (no default): an r_level2 run's ckpt/best (it holds the frozen level-4 stage too). BN
# recalibration at step 0 of a fresh run (BN_RECAL_BATCHES 64, BN_RECAL_FREEZE true), without its
# pre / post validation passes (BN_RECAL_VALIDATE false, ~20 min saved). Recipe (the same at every
# level of the retrain): AMP (hard-coded), --split-group-conv true, TF-side intensity augmentation
# with LOWRES_METHOD (default tent), AdamW (OPTIMIZER adamw|adam, LR, WD; cosine, WARMUP 500,
# --min-lr-factor 1e-3), GRAD_BALANCE gradnorm = --task-grad-norm 12 (deform64 = --task-loss-weights
# deform:64), Dice + LNCC 1/1 + smoothness 0.5, p 0.1 / 0.1, --min-pairs $MIN_PAIRS, --max-pairs
# $MAX_PAIRS (default 64; no effect at N 8 / DEFORM_N 4), G 45 deg / 10 mm from step 0, curriculum
# off, checkpoints every CKPT_EVERY 250 steps. Validation groups follow N / DEFORM_N (VAL_GROUP_SIZE
# empty, as m9).
# Per-stage skip (Jay, design 4.1): SKIP_LINEAR 4:0,2:0.15 (rigid and affine), SKIP_DEFORM
# 4:0.15,2:0.15; independent draws per stage, task and step. Skip level 4 -> A4 = I, u4 = 0 and the
# frozen level-2 stage runs on the un-pre-warped inputs; skip level 2 alone -> level 4 only; skip
# both -> identity for the whole frozen chain. Validation never skips. main.py warns when a task
# skips level 4 here but the level-2 source was never trained with a level-4 skip for it.
#
# Width (Jay, retrain recipe): d12hs = default widths with the full-resolution stem and the d1/d2
# decoder stages halved: --filters 16,64,128,192,256,384 --decoder-widths 128,96,64,16,8.
# FILTERS / DECODER_WIDTHS (unset -> d12hs; set but empty -> flag not passed = ModelConfig default).
# The same explicit lists at every level (r_level4/2/1.sh, slurm/sweep_level4.py) so config.json's
# ModelConfig is identical across the cascade (the cascade check compares every field but seed; an
# explicit list is NOT config-equal to the None default, so never mix FILTERS= runs with default
# runs in one cascade, and resume a run with the widths it started with). Measured fits (m11):
# L4 deform N64 fp16 25.6 GiB 4.1 s (job 10528435), L2 deform N16 fp16 27.2 GiB 7.6 s (10528435),
# L1 deform N4 4 pairs float32_fine 36.95 GiB 21.1 s under 40000 MB (10528396).
#
# Memory (m9, jobs 10517362 / 10518446 / 10518952): linear N 8 (int32 element limit: at default
# widths N >= 10 overflows the full-resolution stem, job 10517266), DEFORM_N 4, TF_MEM_LIMIT_MB 42500
# (fixed TF limit; L1 lr sweep jobs 10541478-10541568 / 10542966: training peaks 37.3-38.9 GB under
# 42500 MB, while the earlier 40000 MB limit OOMed in the d1 backward, jobs 10541465-10541467;
# the 42500 value is empirical (no startup / cuBLAS failure on the 48 GB RTX 8000); A100:
# TF_MEM_LIMIT_MB=34000).
# Host RAM: MaxRSS ~94 GB at level 1, hence --mem=128G (64G was OOM-killed during the step-500
# validation, jobs 10541478 / 10541479). VAL_IMAGE_CHUNK 1 / VAL_PAIR_CHUNK 1 (chunked deform validation, avoids the
# post-validation fragmentation OOM), memory knobs GRAD_CKPT full, PAIR_RECOMPUTE true (one deform
# pair alive at a time; the level-1-only option), MIN_PAIRS n, LEAN_LOSSES true (the m9 long run
# needed it) = m10 record "L1 deform N5 lean" knob set. With deform and GRAD_CKPT != none:
# --gradient-checkpointing $GRAD_CKPT --lean-sampler true --pair-recompute $PAIR_RECOMPUTE
# (+ --lean-losses true iff LEAN_LOSSES=true); GRAD_CKPT=none: only --gradient-checkpointing none.
# Before the long run, compare the smoke's 'INFO gpu_peak' with m9_level1_cascade's (36.7 GB at the
# same N 8 / DEFORM_N 4 / lean losses): the stage-mode deform skip with skip2 materialises up to four
# extra transient [4, 160, 224, 192, 3] float32 fields (~1.3 GB, outside the tape) and m9 had ~0.6 GB
# headroom under 40000 MB. If the smoke peak exceeds 41500 MB, use the fallback MIN_PAIRS=1.
# A100: -p dgx-a100 only if the smoke's 'INFO gpu_peak' <= 34000 MiB, with TF_MEM_LIMIT_MB=34000.
#
# CASCADE_FROM guard: on a fresh run CASCADE_FROM must be a checkpoint directory or a checkpoint
# prefix (<prefix>.index exists). The guard is skipped when $RESULTS/$RUN_NAME/ckpt/last/checkpoint
# exists (resume / requeue): --cascade-from is still passed (it selects the cascade code path) but
# not read (both frozen stages come from the run checkpoint).
# After main.py, tests/gpu/check_mixed_run.py checks the run dir (3-stage cascade provenance, frozen
# baselines, BN recalibration, stage-mode skip keys, pair counts) and prints the grad-balance verdict
# and the INFO gpu_peak / step_time lines (projection over PROJECT_STEPS, default STEPS, at
# PROJECT_VAL_EVERY, default VAL_EVERY). Exit code: main.py's if non-zero, else the checker's.
# BGR_DRY_RUN=1 (test hook): validate the env, run the CASCADE_FROM guard (read-only), print the
# 'MAIN: python main.py ...' and 'CHECK: python tests/gpu/check_mixed_run.py ...' lines and exit 0
# before any mkdir, file write or singularity call.
#
# DO NOT submit without Jay's approval; at most two active jobs (squeue -u jn85). Account qtim only.
# Before sbatch, the log folder must exist (SLURM does not create it):
#   mkdir -p /autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs
# Smoke (200 steps, two validations; the m9 smoke took 1 h 20 min):
#   RUN_NAME=r1_smoke CASCADE_FROM=$RESULTS/r2_long/ckpt/best STEPS=200 VAL_EVERY=100 WARMUP=50 PROJECT_STEPS=8000 PROJECT_VAL_EVERY=500 sbatch --job-name=r1smoke --time=04:00:00 --mem=128G slurm/r_level1.sh
# Long (m9: ~12.8 s mean step on the RTX 8000 -> ~30 h + validation):
#   RUN_NAME=r1_long CASCADE_FROM=$RESULTS/r2_long/ckpt/best sbatch --job-name=r1long --time=60:00:00 --mem=128G slurm/r_level1.sh
# Wall time: set --time from the smoke's 'INFO step_time' projection x 1.3; if it exceeds the limit,
# resubmit with the same RUN_NAME (resumable).
# Resume plan: --resume (default true) restores ckpt/last (every CKPT_EVERY steps), both frozen
# stages and the RNGs, checks both fingerprints, re-applies the BN freeze, never repeats the
# recalibration; at most CKPT_EVERY steps are lost.
#
# Non-finite mitigations (nonfinite-fixes, default off; decide after the m9 NaN probe; report
# .agents/tasks/nonfinite-fixes/report.md). No flag is emitted while a value is at its default,
# except the deform decoder dtype: its level-1 default is float32_fine and its flag is emitted.
#   FP16_ACT_CLIP (default 0 = off; 0 < C <= 32000, e.g. 30000) -> --fp16-act-clip C with
#     FP16_ACT_CLIP_SCOPE (deform_decoder | all, default deform_decoder) -> --fp16-act-clip-scope.
#   DEFORM_DECODER_DTYPE (policy | float16 | float32 | float32_fine, default float32_fine here) ->
#     --deform-decoder-dtype (float32 = deform decoder in float32 under AMP, ~2x decoder
#     activation memory; float32_fine = fp32 only d2, d1, their upsamples and svf_norm_act,
#     d5..d3 stay float16).
#   BN_EPSILON_OVERRIDE (default 0 = off) -> --bn-epsilon-override (pass it again on resume: the
#     same env line does).
#   Level 1 (Jay, retrain recipe): DEFORM_DECODER_DTYPE default float32_fine, after the m9 long
#   run's fp16 overflow in the trainable d1 split group conv (job 10518952, probe 10524598). m11 job
#   10528396 at d12hs, 4 pairs under 40000 MB: float32_fine 36.95 GiB 21.1 s, float32 35.50 GiB
#   21.5 s, float16 36.10 GiB 20.6 s. DEFORM_DECODER_DTYPE=policy = the old fp16 decoder.
#   Linear-only ratio: the deform-scoped clip and the decoder dtype are dropped with a NOTE.
# The per-task non-finite guard (--nonfinite-patience-task, default 20) is always on; override
# with EXTRA_ARGS. The checker also fails a task with > 5 % non-finite steps in any 500-step
# window after step 100 (--max-window-nonfinite-frac 0.05).
#
# Synthetic contrast (design .agents/tasks/synth-contrast/design.md 5.5 / 7.2; default off).
#   SYNTH_PROB (default 0; 0 <= p <= 1), SYNTH_JITTER (0.08), SYNTH_DEVICE (gpu | cpu),
#   SYNTH_LABEL_SET (synthfine; needs the export-add-labels synthfine export). The four
#   --synth-* flags appear in MAIN (before EXTRA_ARGS) ONLY when SYNTH_PROB > 0, and then the
#   checker gets --expect-synth-prob $SYNTH_PROB; with SYNTH_PROB 0 the command lines are unchanged.
#   MIN_TASK_STEPS (default empty = not passed; e.g. rigid:20,affine:20,deform:40) -> checker
#   --min-task-steps (every listed task traced once and executed at least that many steps).
#   GPU_POLL (true | false, default false): nvidia-smi device-memory poll on the host every 5 s into
#   $RESULTS/$RUN_NAME/gpu_poll.csv while main.py runs (stopped after main.py, trap on EXIT).
#   Smoke criterion: max(memory.used) <= memory.total - 512 MiB, and within 0.5 GB of the paired
#   p 0 run. Paired L1 smokes after both L2 smokes finished (design 7.2; R = $PROJ/results):
#   for P in 0 0.5; do T=${P/./}
#     RUN_NAME=r1syn_smoke_p$T CASCADE_FROM=$R/r2syn_smoke_p$T/ckpt/last STEPS=200 VAL_EVERY=100 WARMUP=50 PROJECT_STEPS=4000 PROJECT_VAL_EVERY=500 LR=3e-4 WD=1e-1 TF_MEM_LIMIT_MB=42500 SYNTH_PROB=$P GPU_POLL=true MIN_TASK_STEPS=rigid:20,affine:20,deform:40 EXTRA_ARGS="--group-config B --lambda-smooth 0.5" sbatch --job-name=r1synsm$T --time=04:00:00 --mem=128G slurm/r_level1.sh
#   done
#
# Fine-grid frozen integration (.agents/tasks/fine-grid-integration/plan.md D1-D4, D8; default off).
#   FROZEN_INTEGRATION_GRID (empty default = no flag: level 1 INHERITS the value its level-2 source
#   was trained with, read by main.py from the source's config.json; missing = native) ->
#   --frozen-integration-grid native|current, placed just before EXTRA_ARGS; any other value exits 2.
#   An explicit value that differs from the level-2 source's fails in main.py (a mixed chain would
#   feed the frozen level-2 model inputs it never saw). current = the frozen level-4 SVF is
#   integrated at 2 mm for the level-2 pre-warp, and both frozen SVFs are integrated and composed at
#   1 mm; native = today's behaviour. The value is printed in the 'frozen integration grid' line.
#
# Level-1 fine-tune (learned-template design .agents/tasks/learned-template/design.md 4.5, 6.1, 6.2;
# default off: without the two variables the MAIN / CHECK lines and the exit logic are unchanged).
#   LEVEL1_INIT (default empty) -> --level1-init $LEVEL1_INIT: a finished level-1 run's ckpt/last
#     (directory or prefix; same fresh-run guard as CASCADE_FROM, skipped on a resume) restored on
#     top of the CASCADE_FROM chain (its level-2 source; main.py checks the frozen-stage
#     fingerprints) with the source's BN freeze inherited; needs BN_RECAL_BATCHES=0.
#   TRAIN_PARTS (all | deform | template_head, default all) -> --train-parts $TRAIN_PARTS when not
#     all; needs LEVEL1_INIT and a deform-only TASK_RATIO. Both flags go into INIT_ARGS, just before
#     EXTRA_ARGS. With TRAIN_PARTS != all, scripts/compare_checkpoint_parts.py runs after the checker
#     (CPU, in the container): encoder, linear decoder, centering and every BN statistic of
#     ckpt/last must equal LEVEL1_INIT bitwise (+ the deform decoder for template_head) ->
#     $RESULTS/$RUN_NAME/parts_check.json. Exit code: main.py's if non-zero, else the checker's if
#     non-zero, else the parts check's. Template flags go through EXTRA_ARGS.
#   Fine-tune recipe (design 4.5; R = $PROJ/results, DATA npy_v3):
#     RUN_NAME=r1_v3_gB_lt_v0 DATA=$PROJ/data/npy_v3 CASCADE_FROM=$R/r2_v3_gB/ckpt/last LEVEL1_INIT=$R/r1_v3_gB/ckpt/last TRAIN_PARTS=deform TASK_RATIO=deform:1 BN_RECAL_BATCHES=0 STEPS=3000 WARMUP=200 LR=1e-4 WD=1e-1 EXTRA_ARGS="--group-config B --lambda-smooth 15" sbatch --job-name=lt_v0 --time=30:00:00 --mem=128G slurm/r_level1.sh
set -euo pipefail

PROJ="${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}"
REPO="${REPO:-$PROJ/brain-group-rad}"
DATA="${DATA:-$PROJ/data/npy_v2}"
RESULTS="${RESULTS:-$PROJ/results}"
SIF="${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}"
JOB_ID="${SLURM_JOB_ID:-manual}"
RUN_NAME="${RUN_NAME:-r1_$JOB_ID}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch}"
STEPS="${STEPS:-8000}"
VAL_EVERY="${VAL_EVERY:-500}"
CKPT_EVERY="${CKPT_EVERY:-250}"
WARMUP="${WARMUP:-500}"
LR="${LR:-3e-4}"
WD="${WD:-0}"
OPTIMIZER="${OPTIMIZER:-adamw}"
# Group sizes (Jay, 2026-10-27): rigid/affine N = 2 x DEFORM_N at every level: 128/64 (level 4), 32/16 (level 2), 8/4 (level 1). Measured with --max-pairs 64 (job 10524450, scratch/m10/memory_batch_capped.json, RTX 8000 tool peaks): linear N 8 = the int32 element limit at default widths (N >= 10 overflows the stem, job 10517266). With the d12hs stem (16 ch) the int32 limit moves to N ~19; N stays 8 (Jay: group sizes unchanged).
N="${N:-8}"
# Deform N 4 (m9 long run 10518952: 37.8 GB peak under TF_MEM_LIMIT_MB 40000); N 5 aborted even with lean losses (job 10519893).
DEFORM_N="${DEFORM_N:-4}"
TASK_RATIO="${TASK_RATIO:-rigid:1,affine:1,deform:2}"
CASCADE_FROM="${CASCADE_FROM:-}"
BN_RECAL_BATCHES="${BN_RECAL_BATCHES:-64}"
BN_RECAL_FREEZE="${BN_RECAL_FREEZE:-true}"
BN_RECAL_VALIDATE="${BN_RECAL_VALIDATE:-false}"
# Width (d12hs): unset -> d12hs; set but empty -> flag not passed (ModelConfig default widths).
FILTERS="${FILTERS-16,64,128,192,256,384}"
DECODER_WIDTHS="${DECODER_WIDTHS-128,96,64,16,8}"
SKIP_LINEAR="${SKIP_LINEAR-4:0,2:0.15}"   # unset -> 4:0,2:0.15; set but empty = all 0
SKIP_DEFORM="${SKIP_DEFORM-4:0.15,2:0.15}" # unset -> 4:0.15,2:0.15; set but empty = all 0
G_ROT="${G_ROT:-45}"
G_TRANS="${G_TRANS:-10}"
TF_MEM_LIMIT_MB="${TF_MEM_LIMIT_MB:-42500}"
GRAD_CKPT="${GRAD_CKPT:-full}"
PAIR_RECOMPUTE="${PAIR_RECOMPUTE:-true}"
MIN_PAIRS="${MIN_PAIRS:-n}"
MAX_PAIRS="${MAX_PAIRS:-64}"
LEAN_LOSSES="${LEAN_LOSSES:-true}"
LOWRES_METHOD="${LOWRES_METHOD:-tent}"
GRAD_BALANCE="${GRAD_BALANCE:-gradnorm}"
VAL_IMAGE_CHUNK="${VAL_IMAGE_CHUNK:-1}"
VAL_PAIR_CHUNK="${VAL_PAIR_CHUNK:-1}"
VAL_GROUP_SIZE="${VAL_GROUP_SIZE:-}"
PROJECT_STEPS="${PROJECT_STEPS:-$STEPS}"
PROJECT_VAL_EVERY="${PROJECT_VAL_EVERY:-$VAL_EVERY}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
LEVEL1_INIT="${LEVEL1_INIT:-}"
TRAIN_PARTS="${TRAIN_PARTS:-all}"
BGR_DRY_RUN="${BGR_DRY_RUN:-}"

die() { echo "ERROR: $*" >&2; exit 2; }
# non-negative decimal integer without leading zeros ($(( )) would read 08 as octal)
need_uint() { case "$2" in ''|*[!0-9]*|0?*) die "$1 must be a non-negative integer, got '$2'";; esac; }
FLOAT_RE='^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$'
need_float() { [[ "$2" =~ $FLOAT_RE ]] || die "$1 must be a non-negative number, got '$2'"; }
need_choice() {
    local name="$1" val="$2" c
    shift 2
    for c in "$@"; do [ "$val" = "$c" ] && return 0; done
    die "$name must be one of: $* (got '$val')"
}
SKIP_RE='^([0-9]+:[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?(,[0-9]+:[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)*)?$'
need_skip() { [[ "$2" =~ $SKIP_RE ]] || die "$1 must be a comma list level:prob (e.g. 4:0.15,2:0.15) or empty, got '$2'"; }
# 0 if a level:prob spec has an entry with p > 0 (mantissa with a non-zero digit)
skip_positive() {
    local e p
    for e in ${1//,/ }; do
        p="${e#*:}"
        p="${p%%[eE]*}"
        case "$p" in *[1-9]*) return 0 ;; esac
    done
    return 1
}
RATIO_RE='^(rigid|affine|deform):[0-9]+(,(rigid|affine|deform):[0-9]+)*$'
[[ "$TASK_RATIO" =~ $RATIO_RE ]] || die "TASK_RATIO must look like rigid:1,affine:1,deform:2, got '$TASK_RATIO'"
for v in STEPS VAL_EVERY CKPT_EVERY WARMUP N DEFORM_N BN_RECAL_BATCHES TF_MEM_LIMIT_MB MAX_PAIRS \
         VAL_IMAGE_CHUNK VAL_PAIR_CHUNK PROJECT_STEPS PROJECT_VAL_EVERY; do
    need_uint "$v" "${!v}"
done
for v in LR WD G_ROT G_TRANS; do need_float "$v" "${!v}"; done
need_skip SKIP_LINEAR "$SKIP_LINEAR"
need_skip SKIP_DEFORM "$SKIP_DEFORM"
need_choice OPTIMIZER "$OPTIMIZER" adamw adam
need_choice LOWRES_METHOD "$LOWRES_METHOD" tent nn
need_choice GRAD_CKPT "$GRAD_CKPT" none integrator decoder both full
need_choice PAIR_RECOMPUTE "$PAIR_RECOMPUTE" true false
need_choice LEAN_LOSSES "$LEAN_LOSSES" true false
need_choice MIN_PAIRS "$MIN_PAIRS" 1 n
need_choice BN_RECAL_FREEZE "$BN_RECAL_FREEZE" true false
need_choice BN_RECAL_VALIDATE "$BN_RECAL_VALIDATE" true false
WIDTH6_RE='^[1-9][0-9]*(,[1-9][0-9]*){5}$'
WIDTH5_RE='^[1-9][0-9]*(,[1-9][0-9]*){4}$'
WIDTH_ARGS=""
if [ -n "$FILTERS" ]; then
    [[ "$FILTERS" =~ $WIDTH6_RE ]] || die "FILTERS must be 6 comma-separated positive integers (stem,L2..L6) or empty, got '$FILTERS'"
    WIDTH_ARGS="--filters $FILTERS"
fi
if [ -n "$DECODER_WIDTHS" ]; then
    [[ "$DECODER_WIDTHS" =~ $WIDTH5_RE ]] || die "DECODER_WIDTHS must be 5 comma-separated positive integers (D5..D1) or empty, got '$DECODER_WIDTHS'"
    WIDTH_ARGS="$WIDTH_ARGS --decoder-widths $DECODER_WIDTHS"
fi
[ "$VAL_PAIR_CHUNK" -ge 1 ] || die "VAL_PAIR_CHUNK must be >= 1, got '$VAL_PAIR_CHUNK'"
VAL_ARGS=""
if [ -n "$VAL_GROUP_SIZE" ]; then
    need_uint VAL_GROUP_SIZE "$VAL_GROUP_SIZE"
    [ "$VAL_GROUP_SIZE" -ge 2 ] || die "VAL_GROUP_SIZE must be an integer >= 2, got '$VAL_GROUP_SIZE'"
    VAL_ARGS="--val-group-size $VAL_GROUP_SIZE"
fi
case "$GRAD_BALANCE" in
    gradnorm) BAL_ARGS="--task-grad-norm 12" ;;            # --task-loss-weights not passed (= none)
    deform64) BAL_ARGS="--task-loss-weights deform:64" ;;  # global clip 12 only
    *) die "GRAD_BALANCE must be gradnorm or deform64, got '$GRAD_BALANCE'" ;;
esac
[ -n "$CASCADE_FROM" ] || die "set CASCADE_FROM (an r_level2 run's ckpt/best; also on a resume, it selects the cascade code path)"
# Guard only for fresh runs: a resume / requeue (ckpt/last exists) does not read the source.
if [ ! -f "$RESULTS/$RUN_NAME/ckpt/last/checkpoint" ]; then
    if [ ! -d "$CASCADE_FROM" ] && [ ! -f "$CASCADE_FROM.index" ]; then
        die "CASCADE_FROM $CASCADE_FROM is neither a checkpoint directory nor a prefix"
    fi
fi
# Level-1 fine-tune (learned-template design 6.1 / 6.2; empty / all = no flag, today's lines).
need_choice TRAIN_PARTS "$TRAIN_PARTS" all deform template_head
INIT_ARGS=""
if [ -n "$LEVEL1_INIT" ]; then
    [ "$BN_RECAL_BATCHES" -eq 0 ] || die "LEVEL1_INIT needs BN_RECAL_BATCHES=0 (the BN state is inherited from the level-1 source), got '$BN_RECAL_BATCHES'"
    if [ ! -f "$RESULTS/$RUN_NAME/ckpt/last/checkpoint" ]; then
        if [ ! -d "$LEVEL1_INIT" ] && [ ! -f "$LEVEL1_INIT.index" ]; then
            die "LEVEL1_INIT $LEVEL1_INIT is neither a checkpoint directory nor a prefix"
        fi
    fi
    INIT_ARGS="--level1-init $LEVEL1_INIT"
fi
if [ "$TRAIN_PARTS" != all ]; then
    [ -n "$LEVEL1_INIT" ] || die "TRAIN_PARTS=$TRAIN_PARTS needs LEVEL1_INIT (the level-1 run to fine-tune; also on a resume)"
    INIT_ARGS="$INIT_ARGS --train-parts $TRAIN_PARTS"
fi
MEM_ARGS=""
if [ "$TF_MEM_LIMIT_MB" -gt 0 ]; then MEM_ARGS="--gpu-memory-limit-mb $TF_MEM_LIMIT_MB"; fi
# Fine-grid frozen integration (default empty: no flag, inherited from the level-2 source).
FROZEN_INTEGRATION_GRID="${FROZEN_INTEGRATION_GRID:-}"
GRID_ARGS=""
if [ -n "$FROZEN_INTEGRATION_GRID" ]; then
    need_choice FROZEN_INTEGRATION_GRID "$FROZEN_INTEGRATION_GRID" native current
    GRID_ARGS="--frozen-integration-grid $FROZEN_INTEGRATION_GRID"
fi

TASKS=$(echo "$TASK_RATIO" | sed 's/:[^,]*//g')
HAS_DEFORM=false
HAS_LINEAR=false
case ",$TASKS," in *,deform,*) HAS_DEFORM=true ;; esac
case ",$TASKS," in *,rigid,*|*,affine,*) HAS_LINEAR=true ;; esac

# Non-finite mitigations (nonfinite-fixes; default off and no flag emitted when off, except the
# level-1 deform decoder dtype default float32_fine, retrain recipe).
FP16_ACT_CLIP="${FP16_ACT_CLIP:-0}"
FP16_ACT_CLIP_SCOPE="${FP16_ACT_CLIP_SCOPE:-deform_decoder}"
DEFORM_DECODER_DTYPE="${DEFORM_DECODER_DTYPE:-float32_fine}"
BN_EPSILON_OVERRIDE="${BN_EPSILON_OVERRIDE:-0}"
need_float FP16_ACT_CLIP "$FP16_ACT_CLIP"
need_float BN_EPSILON_OVERRIDE "$BN_EPSILON_OVERRIDE"
need_choice FP16_ACT_CLIP_SCOPE "$FP16_ACT_CLIP_SCOPE" deform_decoder all
need_choice DEFORM_DECODER_DTYPE "$DEFORM_DECODER_DTYPE" policy float16 float32 float32_fine
is_pos() { awk -v x="$1" 'BEGIN { exit !(x + 0 > 0) }'; }
MITIG_ARGS=""
if is_pos "$FP16_ACT_CLIP"; then
    awk -v x="$FP16_ACT_CLIP" 'BEGIN { exit !(x + 0 <= 32000) }' || die "FP16_ACT_CLIP must be <= 32000, got '$FP16_ACT_CLIP'"
    if [ "$FP16_ACT_CLIP_SCOPE" = deform_decoder ] && [ "$HAS_DEFORM" = false ]; then
        echo "NOTE: linear-only ratio, deform-scoped FP16_ACT_CLIP dropped"
    else
        MITIG_ARGS="--fp16-act-clip $FP16_ACT_CLIP --fp16-act-clip-scope $FP16_ACT_CLIP_SCOPE"
    fi
fi
if [ "$DEFORM_DECODER_DTYPE" != policy ]; then
    if { [ "$DEFORM_DECODER_DTYPE" = float32 ] || [ "$DEFORM_DECODER_DTYPE" = float32_fine ]; } \
            && [ "$HAS_DEFORM" = false ]; then
        echo "NOTE: linear-only ratio, DEFORM_DECODER_DTYPE dropped"
    else
        MITIG_ARGS="$MITIG_ARGS --deform-decoder-dtype $DEFORM_DECODER_DTYPE"
    fi
fi
if is_pos "$BN_EPSILON_OVERRIDE"; then MITIG_ARGS="$MITIG_ARGS --bn-epsilon-override $BN_EPSILON_OVERRIDE"; fi

# Synthetic contrast (synth-contrast design 5.5; default off: no flag is emitted at SYNTH_PROB 0).
SYNTH_PROB="${SYNTH_PROB:-0}"
SYNTH_JITTER="${SYNTH_JITTER:-0.08}"
SYNTH_DEVICE="${SYNTH_DEVICE:-gpu}"
SYNTH_LABEL_SET="${SYNTH_LABEL_SET:-synthfine}"
GPU_POLL="${GPU_POLL:-false}"
MIN_TASK_STEPS="${MIN_TASK_STEPS:-}"
need_float SYNTH_PROB "$SYNTH_PROB"
need_float SYNTH_JITTER "$SYNTH_JITTER"
awk -v x="$SYNTH_PROB" 'BEGIN { exit !(x + 0 <= 1) }' || die "SYNTH_PROB must be <= 1, got '$SYNTH_PROB'"
need_choice SYNTH_DEVICE "$SYNTH_DEVICE" gpu cpu
need_choice GPU_POLL "$GPU_POLL" true false
LABEL_SET_RE='^[A-Za-z0-9_-]+$'
[[ "$SYNTH_LABEL_SET" =~ $LABEL_SET_RE ]] || die "SYNTH_LABEL_SET must match [A-Za-z0-9_-]+, got '$SYNTH_LABEL_SET'"
# same syntax as TASK_RATIO (task:count list)
if [ -n "$MIN_TASK_STEPS" ] && ! [[ "$MIN_TASK_STEPS" =~ $RATIO_RE ]]; then
    die "MIN_TASK_STEPS must look like rigid:20,affine:20,deform:80 or be empty, got '$MIN_TASK_STEPS'"
fi
SYNTH_ARGS=""
SYNTH_CHECK=""
if is_pos "$SYNTH_PROB"; then
    SYNTH_ARGS="--synth-prob $SYNTH_PROB --synth-jitter $SYNTH_JITTER --synth-device $SYNTH_DEVICE --synth-label-set $SYNTH_LABEL_SET"
    SYNTH_CHECK="--expect-synth-prob $SYNTH_PROB"
fi
if [ -n "$MIN_TASK_STEPS" ]; then SYNTH_CHECK="$SYNTH_CHECK --min-task-steps $MIN_TASK_STEPS"; fi
# GPU_POLL: device-level memory poll on the host (outside the container, where CUDA_VISIBLE_DEVICES
# names the allocated GPU; unset -> device 0), every 5 s into $RESULTS/$RUN_NAME/gpu_poll.csv.
POLL_DEV="${CUDA_VISIBLE_DEVICES:-0}"
POLL_DEV="${POLL_DEV%%,*}"
POLL_CMD=(nvidia-smi -i "$POLL_DEV" --query-gpu=timestamp,memory.used,memory.total
          --format=csv,noheader,nounits -l 5)

DEFORM_LOSSES="--lambda-dice-template 1 --lambda-pdice 1 --lambda-ncc-template 1 --lambda-ncc-pair 1 --lambda-smooth 0.5 --p-pdice 0.1"
if [ "$HAS_DEFORM" = true ]; then
    if [ "$GRAD_CKPT" = none ]; then
        DEFORM_ARGS="--gradient-checkpointing none $DEFORM_LOSSES"
        echo "NOTE: GRAD_CKPT=none uses the m10 no-ckpt knob set; PAIR_RECOMPUTE/LEAN_LOSSES dropped"
    else
        DEFORM_ARGS="--gradient-checkpointing $GRAD_CKPT --lean-sampler true --pair-recompute $PAIR_RECOMPUTE"
        if [ "$LEAN_LOSSES" = true ]; then DEFORM_ARGS="$DEFORM_ARGS --lean-losses true"; fi
        DEFORM_ARGS="$DEFORM_ARGS $DEFORM_LOSSES"
    fi
    DEFORM_ARGS="$DEFORM_ARGS --val-image-chunk $VAL_IMAGE_CHUNK"
else
    DEFORM_ARGS="--gradient-checkpointing none"
    echo "NOTE: linear-only ratio, deform-only flags dropped"
fi
if [ "$HAS_LINEAR" = true ]; then
    LIN_ARGS="--global-transform true --global-rot-max-deg $G_ROT --global-trans-max-mm $G_TRANS"
    LIN_ARGS="$LIN_ARGS --global-start-step 0 --global-ramp-steps 0 --curriculum false"
else
    LIN_ARGS="--global-transform false --curriculum false"
    echo "NOTE: deform-only ratio, G dropped (it acts on the linear tasks only)"
fi
BALANCE_CHECK=""
if [ "$HAS_DEFORM" = true ] && [ "$HAS_LINEAR" = true ]; then
    BALANCE_CHECK="--grad-balance-rule true --grad-balance-from-step 100"
fi
# --expect-skip only when a trained task has a skip p > 0 (else no skip key is ever logged)
SKIP_CHECK=""
if { [ "$HAS_LINEAR" = true ] && skip_positive "$SKIP_LINEAR"; } || \
   { [ "$HAS_DEFORM" = true ] && skip_positive "$SKIP_DEFORM"; }; then
    SKIP_CHECK="--expect-skip true"
fi
RECAL_CHECK=""
if [ "$BN_RECAL_BATCHES" -gt 0 ]; then RECAL_CHECK="--expect-bn-recal true"; fi
LEVEL_CHECK_ARGS="--expect-cascade true --expect-cascade-stages 2 $SKIP_CHECK --expect-init-weights full $RECAL_CHECK"

# shellcheck disable=SC2206  # the *_ARGS strings are split on purpose
MAIN=(main.py --data "$DATA" --results "$RESULTS" --run-name "$RUN_NAME" --level 1
      --cascade-from "$CASCADE_FROM" --group-size "$N" --deform-group-size "$DEFORM_N"
      --task-ratio "$TASK_RATIO" --steps "$STEPS" --val-every "$VAL_EVERY" --ckpt-every "$CKPT_EVERY"
      --optimizer "$OPTIMIZER" --lr "$LR" --weight-decay "$WD" --schedule cosine
      --warmup-steps "$WARMUP" --min-lr-factor 1e-3
      $BAL_ARGS --p-pair 0.1 --min-pairs "$MIN_PAIRS" --max-pairs "$MAX_PAIRS"
      --amp true --split-group-conv true --intensity-aug-device tf --lowres-method "$LOWRES_METHOD"
      --bn-recal-batches "$BN_RECAL_BATCHES" --bn-recal-freeze "$BN_RECAL_FREEZE"
      --bn-recal-validate "$BN_RECAL_VALIDATE"
      --cascade-skip-linear "$SKIP_LINEAR" --cascade-skip-deform "$SKIP_DEFORM" $LIN_ARGS
      --val-pair-chunk "$VAL_PAIR_CHUNK" --val-png true
      --num-threads "${SLURM_CPUS_PER_TASK:-3}" --log-every 25 --log-backend jsonl
      $VAL_ARGS $DEFORM_ARGS $MEM_ARGS $WIDTH_ARGS $MITIG_ARGS $SYNTH_ARGS $GRID_ARGS $INIT_ARGS $EXTRA_ARGS)
# AMP: the dynamic loss scale overflows a few times early on (m9 smoke: 8 of 200), hence 0.06.
# Per task: FAIL if > 5 % of a task's steps in any 500-step window after step 100 are non-finite.
# shellcheck disable=SC2206
CHECK=(tests/gpu/check_mixed_run.py "$RESULTS/$RUN_NAME" --tasks "$TASKS" --steps "$STEPS"
       --expect-min-pairs "$MIN_PAIRS" --max-nonfinite-frac 0.06 --max-window-nonfinite-frac 0.05
       --memory-budget-mb 36864
       --project-steps "$PROJECT_STEPS" --project-val-every "$PROJECT_VAL_EVERY" --expect-enc-grad true
       $BALANCE_CHECK $LEVEL_CHECK_ARGS $SYNTH_CHECK)
# Parts check (TRAIN_PARTS != all): frozen parts of ckpt/last bitwise equal to LEVEL1_INIT.
PARTS=()
if [ "$TRAIN_PARTS" != all ]; then
    PARTS=(scripts/compare_checkpoint_parts.py --run "$RESULTS/$RUN_NAME" --ref "$LEVEL1_INIT"
           --out "$RESULTS/$RUN_NAME/parts_check.json")
fi

if [ "$BGR_DRY_RUN" = "1" ]; then
    echo "MAIN: python ${MAIN[*]}"
    echo "CHECK: python ${CHECK[*]}"
    if [ "${#PARTS[@]}" -gt 0 ]; then echo "PARTS: python ${PARTS[*]}"; fi
    if [ "$GPU_POLL" = true ]; then echo "POLL: ${POLL_CMD[*]} > $RESULTS/$RUN_NAME/gpu_poll.csv"; fi
    exit 0
fi

SCRATCH="$PROJ/scratch"
mkdir -p "$RESULTS" "$SCRATCH/keras" "$SCRATCH/cuda_cache"
export TMPDIR="$SCRATCH_ROOT/$JOB_ID"
mkdir -p "$TMPDIR"
export KERAS_HOME="$SCRATCH/keras"
export CUDA_CACHE_PATH="$SCRATCH/cuda_cache"
export PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_TMPDIR="$TMPDIR"
export SINGULARITYENV_KERAS_HOME="$KERAS_HOME"
export SINGULARITYENV_CUDA_CACHE_PATH="$CUDA_CACHE_PATH"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1

cd "$REPO"
echo "host $(hostname) | job $JOB_ID | repo rev $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '?') | $(date -Is)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
echo "run $RUN_NAME | level 1 | ratio $TASK_RATIO | steps $STEPS | val every $VAL_EVERY | ckpt every $CKPT_EVERY | warmup $WARMUP | N $N | deform N $DEFORM_N"
echo "cascade from $CASCADE_FROM | bn recal $BN_RECAL_BATCHES (freeze $BN_RECAL_FREEZE, validate $BN_RECAL_VALIDATE) | skip linear '$SKIP_LINEAR' deform '$SKIP_DEFORM'"
echo "optimizer $OPTIMIZER | lr $LR | wd $WD | grad balance $GRAD_BALANCE ($BAL_ARGS) | lowres $LOWRES_METHOD | min pairs $MIN_PAIRS | max pairs $MAX_PAIRS"
echo "memory: grad ckpt $GRAD_CKPT | pair recompute $PAIR_RECOMPUTE | lean losses $LEAN_LOSSES | tf memory limit ${TF_MEM_LIMIT_MB} MB (0 = growth) | val image chunk $VAL_IMAGE_CHUNK | val pair chunk $VAL_PAIR_CHUNK"
echo "widths: filters ${FILTERS:-default} | decoder ${DECODER_WIDTHS:-default}"
echo "fp16 act clip $FP16_ACT_CLIP ($FP16_ACT_CLIP_SCOPE) | deform decoder dtype $DEFORM_DECODER_DTYPE | bn epsilon override $BN_EPSILON_OVERRIDE (0 = off)"
echo "synth: p $SYNTH_PROB | jitter $SYNTH_JITTER | device $SYNTH_DEVICE | label set $SYNTH_LABEL_SET | gpu poll $GPU_POLL | min task steps ${MIN_TASK_STEPS:-none}"
echo "frozen integration grid: ${FROZEN_INTEGRATION_GRID:-not set (inherited from the level-2 source)}"

POLL_PID=""
stop_poll() {
    if [ -n "$POLL_PID" ]; then
        kill "$POLL_PID" 2>/dev/null || true
        wait "$POLL_PID" 2>/dev/null || true
        POLL_PID=""
    fi
}
if [ "$GPU_POLL" = true ]; then
    mkdir -p "$RESULTS/$RUN_NAME"
    "${POLL_CMD[@]}" > "$RESULTS/$RUN_NAME/gpu_poll.csv" 2>/dev/null &
    POLL_PID=$!
    trap stop_poll EXIT
    echo "gpu poll: pid $POLL_PID -> $RESULTS/$RUN_NAME/gpu_poll.csv (device $POLL_DEV)"
fi

rc=0
singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
    python "${MAIN[@]}" </dev/null || rc=$?
stop_poll
echo "main.py exit code $rc $(date -Is)"
if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi
crc=0
singularity exec -B /autofs -B /cluster -B /space "$SIF" \
    python "${CHECK[@]}" </dev/null || crc=$?
echo "finished check_mixed_run exit code $crc $(date -Is)"
if [ "${#PARTS[@]}" -eq 0 ]; then
    exit "$crc"
fi
prc=0
singularity exec -B /autofs -B /cluster -B /space "$SIF" \
    python "${PARTS[@]}" </dev/null || prc=$?
echo "finished compare_checkpoint_parts exit code $prc $(date -Is)"
if [ "$crc" -ne 0 ]; then
    exit "$crc"
fi
exit "$prc"
