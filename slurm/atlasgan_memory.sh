#!/bin/bash
#SBATCH --job-name=bgr-atlasgan-mem
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# Atlas-GAN baseline (unconditional, full resolution 160x224x192, LUMIR npy export): environment check,
# self-test, memory / speed probes and a short training smoke with a resume check, in tf10_nv.sif
# (TF 2.10, TF32 off). DO NOT submit without Jay's approval.
#
# 1. environment printout (python, TF, Keras, build CUDA / cuDNN, numpy, scipy, nibabel, GPU, TF32) and,
#    in a separate process, whether tensorflow_addons imports (expected: no; the vendored TFA 0.11.2
#    SpectralNormalization is used either way)
# 2. py_compile of baselines/atlasgan; the self-test (all groups; the upstream-equivalence group when
#    $ATLASGAN_DIR/src/networks.py exists), then group upstream at 160x192x160 (upstream networks.py
#    unmodified) on the GPU
# 3. probes, one process each, 10 training iterations (--avg-n 8): fp32 (faithful default) and
#    gen_outside_tape (--gen-outside-tape) -> $PROJ/scratch/atlasgan_mem/$SLURM_JOB_ID/probe_<cfg>.json
#    (status ok|oom|error, TF peak MiB, median iteration / D step / G step / data wait) + table.
#    Rule (plan D9): fp32 if its peak <= 45056 MiB (44 GiB), else gen_outside_tape, else report.
# 4. smoke $PROJ/results/atlasgan/smoke_$SLURM_JOB_ID: 100 iterations (checkpoint every 50, validation
#    on 4 val images at 100), then the identical command without --max-iters (resumes from ckpt-100,
#    runs to 200, validation at the end); train / val / resume records printed.
#
# One-time setup (login node; code only):
#   PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
#   git clone https://github.com/neel-dey/Atlas-GAN.git $PROJ/baselines/atlasgan/Atlas-GAN
#   git -C $PROJ/baselines/atlasgan/Atlas-GAN checkout 4f30012d742432c9f565c1676a2fce1342a61e1f
#
# Submit (from the repo clone, or REPO=<frozen code copy>):
#   sbatch slurm/atlasgan_memory.sh
#   CONFIGS=gen_outside_tape SKIP_SELFTEST=1 SMOKE_EXTRA=--gen-outside-tape sbatch slurm/atlasgan_memory.sh
#
# Environment overrides: PROJ, REPO, SIF, DATA (default $PROJ/data/npy_v3), ATLASGAN_DIR (default
# $PROJ/baselines/atlasgan/Atlas-GAN), CONFIGS (default "fp32 gen_outside_tape"), SKIP_SELFTEST (1 = skip
# the self-tests of step 2), SMOKE_EXTRA (extra train_atlasgan.py flags for the smoke, e.g.
# --gen-outside-tape), SCRATCH_ROOT (default /scratch), BGR_REPO_SHA (default: git rev-parse HEAD of REPO,
# else unknown), BGR_DRY_RUN (1 = print every 'RUN <step>: python ...' line and exit 0; nothing is run or
# written).
# Exit status: 0 when every step passed, else the status of the first failing step (a py_compile or
# self-test failure stops the job at once; an OOM probe exits 4).
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
ATLASGAN_DIR=${ATLASGAN_DIR:-$PROJ/baselines/atlasgan/Atlas-GAN}
CONFIGS=${CONFIGS:-"fp32 gen_outside_tape"}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
SMOKE_EXTRA=${SMOKE_EXTRA:-}
SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch}
BGR_DRY_RUN=${BGR_DRY_RUN:-}
JOB=${SLURM_JOB_ID:-manual}
OUTDIR=$PROJ/scratch/atlasgan_mem/$JOB
SMOKE=$PROJ/results/atlasgan/smoke_$JOB
TRAIN=baselines/atlasgan/train_atlasgan.py
SELFTEST=baselines/atlasgan/selftest.py

ENV_PY='from baselines.atlasgan import tfenv; tfenv.setup(); print("versions", tfenv.versions())'
TFA_PY='import tensorflow_addons as t; print("tensorflow_addons", t.__version__, "imports")'
TABLE_PY='import json, os, sys
d = sys.argv[1]
f = lambda v, fmt: "-" if v is None else fmt % v
print("%-18s %-6s %10s %8s %8s %8s %8s %14s" % ("config", "status", "peak MiB", "iter s", "D s", "G s", "data s",
                                                "200k iters h"))
for c in sys.argv[2:]:
    p = os.path.join(d, "probe_%s.json" % c)
    if not os.path.isfile(p):
        print("%-18s missing" % c)
        continue
    j = json.load(open(p))
    h = None if j.get("iter_s") is None else 200000 * j["iter_s"] / 3600.0
    print("%-18s %-6s %10s %8s %8s %8s %8s %14s" % (c, j["status"], f(j.get("peak_mib"), "%.0f"),
          f(j.get("iter_s"), "%.3f"), f(j.get("d_step_s"), "%.3f"), f(j.get("g_step_s"), "%.3f"),
          f(j.get("data_wait_s"), "%.3f"), f(h, "%.0f")))
    if j.get("error"):
        print("    %s" % j["error"][:300])
print("rule (plan D9): fp32 if its peak <= 45056 MiB (44 GiB), else gen_outside_tape, else report")'
METRICS_PY='import json, sys
f = lambda v, fmt="%.4f": "-" if v is None else fmt % v
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for r in recs:
    t = r.get("type")
    if t == "train":
        print("iter %6d  G %s (sim %s gan %s)  D %s (gp %s)  D %s s  G %s s  data %s s  nonfinite %d  peak %s MiB"
              % (r["iteration"], f(r["g_total"]), f(r["g_sim"]), f(r["g_gan"]), f(r["d_total"]), f(r["d_gp"], "%.2e"),
                 f(r["d_step_s"], "%.3f"), f(r["g_step_s"], "%.3f"), f(r["data_wait_s"], "%.3f"), r["nonfinite"],
                 f(r["gpu_peak_mib"], "%.0f")))
    elif t in ("val", "resume", "abort"):
        print(json.dumps(r))
print("checkpoints saved at", [r["iteration"] for r in recs if r.get("type") == "ckpt"])'

status=0
fail() {   # fail <status>: remember the first failing step
    if [ "$status" -eq 0 ] && [ "$1" -ne 0 ]; then status=$1; fi
}
run() {    # run <step> <python args...>: python in the container (cwd REPO); a dry run only prints
    local step="$1"
    shift
    if [ "$BGR_DRY_RUN" = "1" ]; then
        if [ "$1" = "-c" ]; then
            shift 2
            echo "RUN $step: python -c <inline>${*:+ $*}"
        else
            echo "RUN $step: python $*"
        fi
        return 0
    fi
    echo "=== $step $(date -Is)"
    singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
        bash -c 'cd "$1" && shift && python "$@"' ag "$REPO" "$@" </dev/null
}
cfg_flags() {
    case "$1" in
        fp32) echo "" ;;
        gen_outside_tape) echo "--gen-outside-tape" ;;
        *) return 1 ;;
    esac
}

if [ "$BGR_DRY_RUN" != "1" ]; then
    [ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
    [ -f "$SIF" ] || { echo "missing $SIF"; exit 2; }
    if [ -z "${BGR_REPO_SHA:-}" ]; then
        BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
    fi
    export BGR_REPO_SHA
    SCRATCH="$PROJ/scratch"
    mkdir -p "$OUTDIR" "$SCRATCH/keras" "$SCRATCH/cuda_cache"
    export TMPDIR="$SCRATCH_ROOT/$JOB"
    mkdir -p "$TMPDIR"
    export KERAS_HOME="$SCRATCH/keras"
    export CUDA_CACHE_PATH="$SCRATCH/cuda_cache"
    export PYTHONDONTWRITEBYTECODE=1
    export SINGULARITYENV_TMPDIR="$TMPDIR"
    export SINGULARITYENV_KERAS_HOME="$KERAS_HOME"
    export SINGULARITYENV_CUDA_CACHE_PATH="$CUDA_CACHE_PATH"
    export MPLCONFIGDIR="$SCRATCH/mplconfig"    # matplotlib config/font cache: never in $HOME
    export SINGULARITYENV_MPLCONFIGDIR="$MPLCONFIGDIR"
    export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
    echo "host $(hostname)  job $JOB  repo $REPO ($BGR_REPO_SHA)  data $DATA  $(date -Is)"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
fi

echo "== 1. environment"
run "environment" -c "$ENV_PY" || fail $?
if ! run "tensorflow_addons" -c "$TFA_PY"; then
    echo "tensorflow_addons does not import (expected: the vendored TFA 0.11.2 SpectralNormalization is used)"
fi

echo "== 2. py_compile + self-test"
PYF=("$REPO"/baselines/atlasgan/*.py "$REPO"/baselines/atlasgan/third_party/*.py
     "$REPO"/baselines/atlasgan/third_party/atlasgan_neeldey/*.py "$REPO"/baselines/atlasgan/third_party/tfa/*.py)
run "py_compile" -m py_compile "${PYF[@]}" || { rc=$?; echo "py_compile FAILED"; exit "$rc"; }
if [ "$SKIP_SELFTEST" != "1" ]; then
    ST=("$SELFTEST")
    if [ -f "$ATLASGAN_DIR/src/networks.py" ]; then
        ST+=(--atlasgan-dir "$ATLASGAN_DIR")
    else
        echo "NOTE: no Atlas-GAN clone at $ATLASGAN_DIR: the upstream-equivalence group is skipped"
    fi
    run "self-test" "${ST[@]}" || { rc=$?; echo "self-test FAILED"; exit "$rc"; }
    if [ -f "$ATLASGAN_DIR/src/networks.py" ]; then
        run "self-test upstream 160x192x160" "$SELFTEST" --groups upstream --atlasgan-dir "$ATLASGAN_DIR" \
            --upstream-grid 160x192x160 || { rc=$?; echo "self-test (upstream, 160x192x160) FAILED"; exit "$rc"; }
    fi
fi

echo "== 3. probes: $CONFIGS"
for cfg in $CONFIGS; do
    flags=$(cfg_flags "$cfg") || { echo "unknown probe config $cfg"; fail 2; continue; }
    # shellcheck disable=SC2086
    run "probe $cfg" "$TRAIN" --export-root "$DATA" --run-dir "$OUTDIR/run_$cfg" --probe-iters 10 \
        --probe-json "$OUTDIR/probe_$cfg.json" --avg-n 8 $flags || fail $?
done
# shellcheck disable=SC2086
run "probe table" -c "$TABLE_PY" "$OUTDIR" $CONFIGS || fail $?

echo "== 4. smoke: $SMOKE"
SMOKE_ARGS=(--export-root "$DATA" --run-dir "$SMOKE" --epochs 4 --steps-per-epoch 50 --ckpt-every 50 --val-every 100
            --val-max 4 --avg-n 16 --log-every 10)
# shellcheck disable=SC2206
SMOKE_ARGS+=($SMOKE_EXTRA)
run "smoke part 1" "$TRAIN" "${SMOKE_ARGS[@]}" --max-iters 100
rc1=$?
[ "$BGR_DRY_RUN" = "1" ] || echo "smoke part 1 (100 iterations) exit status $rc1"
fail "$rc1"
if [ "$rc1" -eq 0 ]; then
    run "smoke part 2" "$TRAIN" "${SMOKE_ARGS[@]}"
    rc2=$?
    [ "$BGR_DRY_RUN" = "1" ] || echo "smoke part 2 (resume to 200) exit status $rc2"
    fail "$rc2"
fi
run "smoke metrics" -c "$METRICS_PY" "$SMOKE/metrics.jsonl" || fail $?
echo "exit status $status"
exit "$status"
