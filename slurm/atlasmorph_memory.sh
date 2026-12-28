#!/bin/bash
#SBATCH --job-name=bgr-atlasmorph-mem
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs/%x-%j.err
#
# AtlasMorph baseline (AtlasMorph-Uncond: learned intensity + label-map template, full resolution
# 160x224x192): memory / speed probes and a short training smoke with a resume check, in tf10_nv.sif
# (TF 2.10). DO NOT submit without Jay's approval.
#
# 1. environment printout (python, TF, CUDA / cuDNN build, numpy, scipy, nibabel, GPU, TF32 state)
# 2. py_compile of baselines/atlasmorph and the synthetic CPU self-test (incl. the upstream
#    equivalence group when $UPSTREAM/voxelmorph exists)
# 3. probes, one process each, 10 training iterations (--init-n 8): b3_seg (batch 3, default),
#    b2_seg (batch 2), b1_seg (batch 1), b3_noseg (batch 3, --seg-weight 0)
#    -> $PROJ/scratch/atlasmorph_mem/$SLURM_JOB_ID/probe_<cfg>.json (status ok|oom|error, TF peak MiB,
#    median and mean step time of iterations >= 2, GPU name) + summary table. The probe runs the
#    training step itself; compare its mean with the train records' step_s on the same GPU model.
# 4. smoke run $PROJ/results/atlasmorph/smoke_$SLURM_JOB_ID: --iters 300 --val-every 100 --val-max 8
#    --ckpt-every 50 --init-n 8, first with --max-iters 200, then the identical command without it
#    (resumes from ckpt-200 to 300); prints the train / val / resume records.
# Decision rule (plan D7): train with the largest batch <= 3 with the label term whose probe has
# status ok and TF peak <= 44 GiB (45056 MiB); the smoke must pass with it. If b3_seg does not fit,
# rerun only the smoke with the fallback batch: CONFIGS="" SKIP_SELFTEST=1 SMOKE_EXTRA="--batch-size 2".
#
# One-time setup (login node; code only; clones used by the upstream self-test group):
#   PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
#   U=$PROJ/baselines/atlasmorph/upstream; mkdir -p $U
#   git clone https://github.com/voxelmorph/voxelmorph.git $U/voxelmorph
#   git -C $U/voxelmorph checkout 75ac2a2cd7298af3b3d563a3f0cfa000e410d099
#   git clone https://github.com/adalca/neurite.git $U/neurite
#   git -C $U/neurite checkout 40c0199098c390bde40bb8998dc437d5edc38871
#   git clone https://github.com/adalca/pystrum.git $U/pystrum
#   git -C $U/pystrum checkout d83bd99ce25e3c79789f6891c174c39ec7f5209b
#
# Submit (from the frozen code copy AMC=$PROJ/scratch/cascade_code/atlasmorph_<sha>):
#   REPO=$AMC sbatch slurm/atlasmorph_memory.sh
#   REPO=$AMC CONFIGS="b2_seg" SKIP_SELFTEST=1 sbatch slurm/atlasmorph_memory.sh     (subset of probes)
#
# Environment overrides: REPO, SIF, DATA (default $PROJ/data/npy_v3), UPSTREAM (default
# $PROJ/baselines/atlasmorph/upstream), CONFIGS (default "b3_seg b2_seg b1_seg b3_noseg"),
# SKIP_SELFTEST (1 = skip step 2), SMOKE_EXTRA (extra flags of the smoke run, e.g. --batch-size 2).
set -uo pipefail
PROJ=${PROJ:-/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg}
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
UPSTREAM=${UPSTREAM:-$PROJ/baselines/atlasmorph/upstream}
CONFIGS=${CONFIGS-"b3_seg b2_seg b1_seg b3_noseg"}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
SMOKE_EXTRA=${SMOKE_EXTRA:-}
JOB=${SLURM_JOB_ID:-manual}
OUTDIR=$PROJ/scratch/atlasmorph_mem/$JOB
SMOKE=$PROJ/results/atlasmorph/smoke_$JOB
TRAIN=baselines/atlasmorph/train_atlasmorph.py
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
mkdir -p "$OUTDIR" "$PROJ/scratch/keras" "$PROJ/scratch/cuda_cache"
export TMPDIR=/scratch/$JOB
mkdir -p "$TMPDIR"
export KERAS_HOME=$PROJ/scratch/keras
export CUDA_CACHE_PATH=$PROJ/scratch/cuda_cache
export PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_TMPDIR=$TMPDIR
export SINGULARITYENV_KERAS_HOME=$KERAS_HOME
export SINGULARITYENV_CUDA_CACHE_PATH=$CUDA_CACHE_PATH
export MPLCONFIGDIR=$PROJ/scratch/mplconfig    # matplotlib config/font cache (neurite imports pyplot): never in $HOME
export SINGULARITYENV_MPLCONFIGDIR=$MPLCONFIGDIR
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=1
export SINGULARITYENV_TF_CPP_MIN_LOG_LEVEL=1
export BGR_REPO_SHA
BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1 2>/dev/null) ($BGR_REPO_SHA)  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /scratch -B /autofs -B /cluster -B /space -B /vast "$SIF" \
        bash -c 'cd "$1" && shift && python "$@"' am "$REPO" "$@" </dev/null
}
cfg_flags() {
    case "$1" in
        b3_seg) echo "--batch-size 3" ;;
        b2_seg) echo "--batch-size 2" ;;
        b1_seg) echo "--batch-size 1" ;;
        b3_noseg) echo "--batch-size 3 --seg-weight 0" ;;
        *) return 1 ;;
    esac
}

echo "== environment"
run -c 'import sys, numpy, scipy, nibabel, tensorflow as tf
bi = tf.sysconfig.get_build_info()
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| CUDA", bi.get("cuda_version"),
      "| cuDNN", bi.get("cudnn_version"), "| numpy", numpy.__version__, "| scipy", scipy.__version__,
      "| nibabel", nibabel.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPUs", [tf.config.experimental.get_device_details(g).get("device_name") for g in gpus])
print("TF32 enabled by default:", tf.config.experimental.tensor_float_32_execution_enabled(), "(turned off by the code)")'
PYF=("$REPO"/baselines/atlasmorph/*.py "$REPO"/baselines/atlasmorph/third_party/*.py
     "$REPO"/baselines/atlasmorph/third_party/voxelmorph_tf/*.py)
run -m py_compile "${PYF[@]}" && echo "py_compile OK (${#PYF[@]} files)" || { echo "py_compile FAILED"; exit 3; }

if [ "$SKIP_SELFTEST" != "1" ]; then
    echo "== self-test (CPU)"
    ST=(baselines/atlasmorph/selftest.py --device cpu)
    [ -d "$UPSTREAM/voxelmorph" ] && ST+=(--upstream-dir "$UPSTREAM")
    run "${ST[@]}" || { echo "self-test FAILED"; exit 3; }
fi

echo "== probes: $CONFIGS"
for cfg in $CONFIGS; do
    flags=$(cfg_flags "$cfg") || { echo "unknown probe config $cfg"; continue; }
    echo "-- probe $cfg ($flags)"
    # shellcheck disable=SC2086
    run "$TRAIN" --export-root "$DATA" --run-dir "$OUTDIR/run_$cfg" --probe-iters 10 \
        --probe-json "$OUTDIR/probe_$cfg.json" --init-n 8 $flags
    echo "probe $cfg exit status $?"
done
if [ -n "$CONFIGS" ]; then
    # shellcheck disable=SC2086
    run -c 'import json, os, sys
d = sys.argv[1]
print("%-10s %-6s %12s %8s %8s %8s  %-14s  %s" % ("config", "status", "TF peak MiB", "step s", "mean s", "data s",
      "fits 45056 MiB", "GPU"))
for c in sys.argv[2:]:
    p = os.path.join(d, "probe_%s.json" % c)
    if not os.path.isfile(p):
        print("%-10s missing" % c)
        continue
    j = json.load(open(p))
    f = lambda v, fmt: ("-" if v is None else fmt % v)
    fits = j["status"] == "ok" and j["peak_mib"] is not None and j["peak_mib"] <= 45056
    print("%-10s %-6s %12s %8s %8s %8s  %-14s  %s" % (c, j["status"], f(j["peak_mib"], "%.0f"), f(j["step_s"], "%.2f"),
          f(j.get("step_s_mean"), "%.2f"), f(j["data_wait_s"], "%.2f"), "yes" if fits else "no",
          (j.get("versions") or {}).get("gpu_name")))' "$OUTDIR" $CONFIGS
fi

echo "== smoke: $SMOKE"
SMOKE_ARGS=(--export-root "$DATA" --run-dir "$SMOKE" --iters 300 --val-every 100 --val-max 8 --ckpt-every 50
            --init-n 8)
# shellcheck disable=SC2206
SMOKE_ARGS+=($SMOKE_EXTRA)
run "$TRAIN" "${SMOKE_ARGS[@]}" --max-iters 200
rc1=$?
echo "smoke part 1 (200 iterations) exit status $rc1"
rc2=1
if [ "$rc1" -eq 0 ]; then
    run "$TRAIN" "${SMOKE_ARGS[@]}"
    rc2=$?
    echo "smoke part 2 (resume to 300) exit status $rc2"
fi
if [ -f "$SMOKE/metrics.jsonl" ]; then
    run -c 'import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
for r in recs:
    if r.get("type") == "train":
        print("iter %5d  total %.6f  image %.6f  seg %s  mean %.3g  grad %.4g  step %.2f s  data %.2f s  peak %s MiB"
              % (r["iteration"], r["total"], r["image"], r["seg"], r["mean"], r["grad"], r["step_s"],
                 r["data_wait_s"], r["gpu_peak_mib"]))
    elif r.get("type") in ("val", "resume", "nonfinite"):
        print(json.dumps(r))' "$SMOKE/metrics.jsonl"
fi
rc=$rc1
[ "$rc" -eq 0 ] && rc=$rc2
echo "exit status $rc"
exit $rc
