#!/bin/bash
#SBATCH --job-name=bgr-lt-mem
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH --gpus=1
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Learned template (design .agents/tasks/learned-template/design.md v1.3 sections 7, 8.3, 15.1):
# real-trainer GPU memory / step-time job of the level-1 fine-tune arms V0-V3 and the V2 memory
# fallbacks, at deform N 4 (V0-V2) and N 16 / 12 / 8 (V3). Pattern of slurm/fgi_memory.sh: the
# main.py argv of every config is the r_level1.sh BGR_DRY_RUN=1 'MAIN: python ...' line, built in
# a clean environment (env -i; the recipe cannot drift and no stale variable of the submitting
# shell leaks), then run here in one singularity process per config under
# `timeout -k 60 $CONFIG_TIMEOUT`, with a host nvidia-smi poll every 5 s into runs/<name>/gpu_poll.csv.
#
# Common config env: DATA CASCADE_FROM LEVEL1_INIT TASK_RATIO=deform:1 BN_RECAL_BATCHES=0 LR=1e-4
# WD=1e-1 WARMUP=200 VAL_GROUP_SIZE=4 RESULTS=$OUT/runs RUN_NAME=<config> STEPS ($STEPS, 16)
# VAL_EVERY ($VAL_EVERY, 8: two validations, so a deform step after a validation pass is measured,
# the known fragmentation trigger) CKPT_EVERY=0 PROJECT_STEPS=$STEPS; everything else = the
# r_level1.sh defaults (d12hs, deform N 4, TF_MEM_LIMIT_MB 42500, float32_fine, pair recompute,
# lean losses, stage skips 4:0.15,2:0.15). B = '--group-config B --lambda-smooth 15',
# H = '--template-head h1 --lambda-fwd-ncc 1 --lambda-template-anchor 0.1'. Every EXTRA_ARGS
# below also ends in '--log-every 2' (overrides r_level1.sh's 25, so the mean step time averages
# the 7 records at steps 4-16 instead of one step).
# Configs, in this order (the V3 configs decide Q5 and run first, so a late timeout cannot cut them):
#   v3_n16_c4     TRAIN_PARTS=template_head DEFORM_N=16 SKIP_DEFORM=4:0,2:0 EXTRA_ARGS="B H --template-reg-chunk 4"
#   v3_n12_c4     as v3_n16_c4 with DEFORM_N=12
#   v3_n8         TRAIN_PARTS=template_head DEFORM_N=8 SKIP_DEFORM=4:0,2:0 EXTRA_ARGS="B H" (unchunked)
#   (SKIP_DEFORM=4:0,2:0 = no deform stage skip, as SKIP_DEFORM= in the V3 arm line; the explicit
#   zeros survive the word re-split of the MAIN line, an empty argument would not)
#   v0            TRAIN_PARTS=deform EXTRA_ARGS="B" (the reference)
#   v2            TRAIN_PARTS=deform EXTRA_ARGS="B H" (float32 head, 16 channels)
#   v2_lim43500   v2 with TF_MEM_LIMIT_MB=43500 (Q8 fallback 1: the model unchanged)
#   v2_fp16       v2 + --template-head-dtype float16
#   v2_c8         v2 + --template-head-channels 8
#   v2_fp16_c8    v2 + both (NIT N2-8)
#   v1            TRAIN_PARTS=deform EXTRA_ARGS="B --lambda-fwd-ncc 1"
#   v2_fdice      v2 + --lambda-fwd-dice 1 (Q4: forward Dice headroom; stays off in the arms)
#   v2_nojacgrad  v2 + --template-jacobian-grad false (Q8 fallback 4; needs Jay's ok to use)
# status.tsv dtype column = the head label (none | fp32c16 | fp16c16 | fp32c8 | fp16c8).
#
# Q8 selection rule (Jay, binding; scripts/template_memory_select.py -> selection.json):
#   PASS(r, limit) = status ok AND TF gpu_peak_mb <= limit - 1000 AND gpu_poll max memory.used
#   <= memory.total - 512 MiB. V2 = the first of (0) v2 PASS at 42500; (1) v2_lim43500: status ok,
#   gpu_peak_mb <= 42500 and >= 2048 MiB physical headroom (poll total - max used); (2) v2_fp16;
#   (3) v2_c8; (3b) v2_fp16_c8 (PASS at 42500); (4) v2_nojacgrad (needs Jay's ok); (5) DEFORM_N 3
#   (needs Jay's explicit ok, not measured). V1 = v1 at 42500, else 43500 if rule (1) held. V3 = the
#   largest N of 16 / 12 / 8 that PASSes at 42500 with mean deform step <= 25 s, V2's head dtype /
#   channels, STEPS = min(6000, floor(0.95 x 72000 / t_step / 500) x 500). fwd_dice_headroom_ok =
#   v2_fdice PASS and 42500 - its gpu_peak_mb >= 1536 MiB (reported only).
#
# Time (RTX 8000, not measured): one level-1 config with two validations ~30-35 min (startup ~5
# min, two level-1 validations ~8 min each), V3 at N 16 longer (slower steps): 12 configs ~6-7 h.
# CONFIG_TIMEOUT (2400 s) caps every config; TIME_BUDGET_S (27000 s): a config whose start +
# CONFIG_TIMEOUT would exceed it is recorded with rc -1 (status skipped_time) and not run, so the
# collector and the selector always finish inside the 8 h limit. Rerun skipped configs with ONLY=.
#
# Env (all overridable): PROJ, REPO ($PROJ/brain-group-rad), DATA ($PROJ/data/npy_v3), SIF,
# SCRATCH_ROOT (/scratch), CASCADE_FROM ($PROJ/results/r2_v3_gB/ckpt/last), LEVEL1_INIT
# ($PROJ/results/r1_v3_gB/ckpt/last), STEPS (16), VAL_EVERY (8), CONFIG_TIMEOUT (2400 s),
# TIME_BUDGET_S (27000 s), ONLY (comma list of config names, empty = all; unknown names exit 2),
# BGR_DRY_RUN (1 = validate the env, print one 'CONFIG <name>: <env> bash slurm/r_level1.sh' line
# per selected config and exit 0; nothing is created or run; the REPO / CASCADE_FROM /
# LEVEL1_INIT existence checks run only after the dry-run block, so the dry run works anywhere).
# Output: $PROJ/scratch/lt_mem/<job>/ with runs/<name>/ (config.json, logs/metrics.jsonl,
# gpu_poll.csv; checkpoints deleted after each config), runs/<name>.log, status.tsv (name level
# dtype widths n max_pairs rc elapsed_s log), template_memory.json (scripts/collect_memory_runs.py
# --gpu-poll: gpu_peak, mean deform step, poll maxima, TF limit) and selection.json + printed env
# lines (scripts/template_memory_select.py). OOM / timeout configs are results, not job failures:
# the exit code is the collector's if non-zero, else the selector's.
#
# lt-memfix rerun (.agents/tasks/learned-template/memfix-report.md): the V1 / V2 configs with the
# split template backward (TrainConfig.template_backward 'split', automatic for V1 / V2), V0 / V3
# not re-measured: ONLY=v1,v2,v2_lim43500,v2_fp16,v2_c8,v2_fdice and REFERENCE_JSON = the earlier
# job's template_memory.json (scripts/template_memory_select.py --reference-json: only its v0 / V3
# records are used, so V0 / V3 are not flagged as unmeasured). REFERENCE_JSON (optional; empty =
# none) must exist in a real run. Run it from a frozen code copy (REPO=<git archive copy>).
#
# DO NOT submit without Jay's approval; at most two active jobs (squeue -u jn85). Account qtim only.
# Runs in parallel with the 4 h V2 smoke (Jay, Q7). Before sbatch, the log folder must exist:
#   mkdir -p /autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs
#   cd /autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/brain-group-rad && git pull --ff-only
#   sbatch --job-name=bgr-lt-mem --time=08:00:00 slurm/template_memory.sh
set -uo pipefail

PROJ="${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}"
REPO="${REPO:-$PROJ/brain-group-rad}"
DATA="${DATA:-$PROJ/data/npy_v3}"
SIF="${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}"
JOB_ID="${SLURM_JOB_ID:-manual}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch}"
CASCADE_FROM="${CASCADE_FROM:-$PROJ/results/r2_v3_gB/ckpt/last}"
LEVEL1_INIT="${LEVEL1_INIT:-$PROJ/results/r1_v3_gB/ckpt/last}"
STEPS="${STEPS:-16}"
VAL_EVERY="${VAL_EVERY:-8}"
CONFIG_TIMEOUT="${CONFIG_TIMEOUT:-2400}"
TIME_BUDGET_S="${TIME_BUDGET_S:-27000}"
ONLY="${ONLY:-}"
REFERENCE_JSON="${REFERENCE_JSON:-}"
BGR_DRY_RUN="${BGR_DRY_RUN:-}"
OUT="$PROJ/scratch/lt_mem/$JOB_ID"
RUNS="$OUT/runs"
STATUS="$OUT/status.tsv"

die() { echo "ERROR: $*" >&2; exit 2; }
need_uint() {   # need_uint <var name> <minimum>
    local v="${!1}"
    case "$v" in ''|*[!0-9]*|0?*) die "$1 must be an integer >= $2, got '$v'";; esac
    [ "$v" -ge "$2" ] || die "$1 must be an integer >= $2, got '$v'"
}
need_uint STEPS 2
need_uint VAL_EVERY 0
need_uint CONFIG_TIMEOUT 1
need_uint TIME_BUDGET_S 1

ALL_CONFIGS="v3_n16_c4 v3_n12_c4 v3_n8 v0 v2 v2_lim43500 v2_fp16 v2_c8 v2_fp16_c8 v1 v2_fdice v2_nojacgrad"
CONFIGS="$ALL_CONFIGS"
if [ -n "$ONLY" ]; then
    only_list=" ${ONLY//,/ } "
    for o in $only_list; do
        case " $ALL_CONFIGS " in *" $o "*) ;; *) die "unknown ONLY name '$o' (known: $ALL_CONFIGS)";; esac
    done
    CONFIGS=""
    for c in $ALL_CONFIGS; do
        case "$only_list" in *" $c "*) CONFIGS="$CONFIGS $c";; esac
    done
    CONFIGS="${CONFIGS# }"
fi

B_ARGS="--group-config B --lambda-smooth 15"
H_ARGS="--template-head h1 --lambda-fwd-ncc 1 --lambda-template-anchor 0.1"
# Review N2: r_level1.sh logs every 25 steps, so a 16-step config would log one record and the
# mean step time (Q5 rule for V3) would be one step's. EXTRA_ARGS comes last on the MAIN line and
# argparse keeps the last --log-every: records at steps 2, 4, ..., 16 (7 samples after step 2).
LOG_ARGS="--log-every 2"
# config_env <config>: sets CN (deform N), HEAD (status.tsv head label) and CENV (the r_level1.sh
# env assignments, one array element each).
config_env() {
    local c="$1" parts="deform" extra="$B_ARGS $H_ARGS" more=()
    CN=4
    HEAD=fp32c16
    case "$c" in
        v3_n16_c4) parts=template_head; CN=16; extra="$extra --template-reg-chunk 4" ;;
        v3_n12_c4) parts=template_head; CN=12; extra="$extra --template-reg-chunk 4" ;;
        v3_n8) parts=template_head; CN=8 ;;
        v0) extra="$B_ARGS"; HEAD=none ;;
        v2) ;;
        v2_lim43500) more=("TF_MEM_LIMIT_MB=43500") ;;
        v2_fp16) extra="$extra --template-head-dtype float16"; HEAD=fp16c16 ;;
        v2_c8) extra="$extra --template-head-channels 8"; HEAD=fp32c8 ;;
        v2_fp16_c8) extra="$extra --template-head-dtype float16 --template-head-channels 8"; HEAD=fp16c8 ;;
        v1) extra="$B_ARGS --lambda-fwd-ncc 1"; HEAD=none ;;
        v2_fdice) extra="$extra --lambda-fwd-dice 1" ;;
        v2_nojacgrad) extra="$extra --template-jacobian-grad false" ;;
        *) die "internal: unknown config $c" ;;
    esac
    CENV=("DATA=$DATA" "CASCADE_FROM=$CASCADE_FROM" "LEVEL1_INIT=$LEVEL1_INIT" "TASK_RATIO=deform:1"
          "BN_RECAL_BATCHES=0" "LR=1e-4" "WD=1e-1" "WARMUP=200" "VAL_GROUP_SIZE=4" "RESULTS=$RUNS"
          "RUN_NAME=$c" "STEPS=$STEPS" "VAL_EVERY=$VAL_EVERY" "CKPT_EVERY=0" "PROJECT_STEPS=$STEPS"
          "TRAIN_PARTS=$parts")
    # V3: no deform stage skip. An explicit all-zero spec instead of SKIP_DEFORM= (same behaviour):
    # the MAIN line is re-split into words below, which would drop an empty argument.
    if [ "$parts" = template_head ]; then CENV+=("DEFORM_N=$CN" "SKIP_DEFORM=4:0,2:0"); fi
    if [ "${#more[@]}" -gt 0 ]; then CENV+=("${more[@]}"); fi
    CENV+=("EXTRA_ARGS=$extra $LOG_ARGS")
}

SAFE_RE='^[A-Za-z0-9._/:,+=-]+$'
shq() { if [[ "$1" =~ $SAFE_RE ]]; then printf '%s' "$1"; else printf "'%s'" "${1//\'/\'\\\'\'}"; fi; }
env_text() {    # the CENV assignments as a copy-paste prefix
    local e out=""
    for e in "${CENV[@]}"; do out="$out ${e%%=*}=$(shq "${e#*=}")"; done
    printf '%s' "${out# }"
}

if [ "$BGR_DRY_RUN" = "1" ]; then
    for c in $CONFIGS; do
        config_env "$c"
        echo "CONFIG $c: $(env_text) bash slurm/r_level1.sh"
    done
    exit 0
fi

[ -f "$REPO/slurm/r_level1.sh" ] || die "$REPO/slurm/r_level1.sh not found (REPO=$REPO)"
[ -d "$CASCADE_FROM" ] || [ -f "$CASCADE_FROM.index" ] || \
    die "CASCADE_FROM $CASCADE_FROM is neither a checkpoint directory nor a prefix"
[ -d "$LEVEL1_INIT" ] || [ -f "$LEVEL1_INIT.index" ] || \
    die "LEVEL1_INIT $LEVEL1_INIT is neither a checkpoint directory nor a prefix"
[ -z "$REFERENCE_JSON" ] || [ -f "$REFERENCE_JSON" ] || die "REFERENCE_JSON $REFERENCE_JSON not found"
REF_ARGS=()
if [ -n "$REFERENCE_JSON" ]; then REF_ARGS=(--reference-json "$REFERENCE_JSON"); fi

mkdir -p "$RUNS" "$PROJ/scratch/keras" "$PROJ/scratch/cuda_cache"
export TMPDIR="$SCRATCH_ROOT/$JOB_ID"
mkdir -p "$TMPDIR"
export KERAS_HOME="$PROJ/scratch/keras"
export CUDA_CACHE_PATH="$PROJ/scratch/cuda_cache"
export PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_TMPDIR="$TMPDIR"
export SINGULARITYENV_KERAS_HOME="$KERAS_HOME"
export SINGULARITYENV_CUDA_CACHE_PATH="$CUDA_CACHE_PATH"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1

cd "$REPO" || die "cannot cd to $REPO"
echo "host $(hostname) | job $JOB_ID | repo $(git rev-parse --short HEAD 2>/dev/null || echo '?') | $(date -Is)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
echo "configs: $CONFIGS"
echo "cascade from $CASCADE_FROM | level1 init $LEVEL1_INIT | data $DATA | steps $STEPS | val every $VAL_EVERY | config timeout $CONFIG_TIMEOUT s | time budget $TIME_BUDGET_S s | out $OUT"

POLL_DEV="${CUDA_VISIBLE_DEVICES:-0}"
POLL_DEV="${POLL_DEV%%,*}"
POLL_PID=""
stop_poll() {
    if [ -n "$POLL_PID" ]; then
        kill "$POLL_PID" 2>/dev/null || true
        wait "$POLL_PID" 2>/dev/null || true
        POLL_PID=""
    fi
}
trap stop_poll EXIT

printf 'name\tlevel\tdtype\twidths\tn\tmax_pairs\trc\telapsed_s\tlog\n' > "$STATUS"
row() {   # row <name> <rc> <elapsed_s> (uses HEAD CN)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "1" "$HEAD" "d12hs" "$CN" "64" "$2" "$3" \
        "$RUNS/$1.log" >> "$STATUS"
}

for c in $CONFIGS; do
    config_env "$c"
    log="$RUNS/$c.log"
    if [ $((SECONDS + CONFIG_TIMEOUT)) -gt "$TIME_BUDGET_S" ]; then
        echo "=== $c skipped: time budget ($SECONDS s elapsed + $CONFIG_TIMEOUT s > $TIME_BUDGET_S s)"
        row "$c" -1 0
        continue
    fi
    # The recipe: the level script's dry-run MAIN line, in a clean environment.
    dry="$(env -i PATH="$PATH" HOME="${HOME:-/tmp}" PROJ="$PROJ" REPO="$REPO" SIF="$SIF" \
        SCRATCH_ROOT="$SCRATCH_ROOT" SLURM_JOB_ID="$JOB_ID" SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-3}" \
        "${CENV[@]}" BGR_DRY_RUN=1 bash "$REPO/slurm/r_level1.sh" 2>&1)"
    drc=$?
    main_line="$(printf '%s\n' "$dry" | grep '^MAIN: python ' | head -n 1)"
    if [ "$drc" -ne 0 ] || [ -z "$main_line" ]; then
        printf '%s\n' "$dry" > "$log"
        echo "=== $c: level-script dry run failed (rc $drc)"
        tail -n 5 "$log" || true
        if [ "$drc" -eq 0 ]; then drc=2; fi   # no MAIN line
        row "$c" "$drc" 0
        continue
    fi
    read -r -a ARGV <<< "${main_line#MAIN: python }"
    mkdir -p "$RUNS/$c"
    nvidia-smi -i "$POLL_DEV" --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits \
        -l 5 > "$RUNS/$c/gpu_poll.csv" 2>/dev/null &
    POLL_PID=$!
    t0=$SECONDS
    echo "=== $c start $(date -Is) (timeout $CONFIG_TIMEOUT s): $(env_text) bash slurm/r_level1.sh"
    timeout -k 60 "$CONFIG_TIMEOUT" singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast \
        "$SIF" python "${ARGV[@]}" > "$log" 2>&1 </dev/null
    rc=$?
    stop_poll
    secs=$((SECONDS - t0))
    row "$c" "$rc" "$secs"
    echo "=== $c rc $rc $secs s"
    if [ "$rc" -ne 0 ]; then tail -n 5 "$log" || true; fi
    rm -rf "$RUNS/$c/ckpt"
done

crc=0
singularity exec -B /autofs -B /cluster -B /space "$SIF" python scripts/collect_memory_runs.py --gpu-poll \
    --status "$STATUS" --runs "$RUNS" --out "$OUT/template_memory.json" --skip-steps 2 --job "$JOB_ID" \
    </dev/null || crc=$?
echo "finished collect_memory_runs exit code $crc"
src=0
singularity exec -B /autofs -B /cluster -B /space "$SIF" python scripts/template_memory_select.py \
    --memory-json "$OUT/template_memory.json" --out "$OUT/selection.json" ${REF_ARGS[@]+"${REF_ARGS[@]}"} \
    </dev/null || src=$?
echo "finished template_memory_select exit code $src after $SECONDS s $(date -Is)"
if [ "$crc" -ne 0 ]; then exit "$crc"; fi
exit "$src"
