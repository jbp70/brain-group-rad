#!/bin/bash
#SBATCH --job-name=bgr-aladdin-mem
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
# Aladdin baseline (learned atlas, full resolution 160x224x192): memory / speed probes and a short
# training smoke with a resume check, in pt_nv.sif (PyTorch). DO NOT submit without Jay's approval.
#
# 1. environment printout (python, torch, CUDA, cuDNN, numpy, scipy, nibabel, GPU)
# 2. py_compile of baselines/aladdin and the synthetic CPU self-test (incl. the upstream
#    equivalence group when $ALADDIN_DIR exists)
# 3. probes, one process each, 10 training iterations at batch 2 (--init-atlas-max 32):
#    fp32 (faithful default), fp32_ckpt (--grad-ckpt), amp (--amp), amp_ckpt (--amp --grad-ckpt),
#    fp32_nondet (--deterministic false) -> $PROJ/scratch/aladdin_mem/$SLURM_JOB_ID/probe_<cfg>.json
#    (status ok|oom, peak allocated/reserved MiB, median step time) + summary table
# 4. smoke run $PROJ/results/aladdin/smoke_$SLURM_JOB_ID: 100 iterations (atlas update every 25,
#    validation on 8 val images every 4 updates, checkpoint every 2 updates), then the identical
#    command to 200 iterations (resumes from ckpt/last.pt); peak memory and step times printed.
#
# One-time setup (login node; code only):
#   PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
#   git clone https://github.com/uncbiag/Aladdin.git $PROJ/baselines/aladdin/Aladdin
#   git -C $PROJ/baselines/aladdin/Aladdin checkout 19eed35ba5e1c0255ffdd32398f275d7a69e2f7d
#
# Submit (from the repo clone):
#   sbatch slurm/aladdin_memory.sh
#   CONFIGS="fp32 amp" SKIP_SELFTEST=1 sbatch slurm/aladdin_memory.sh      (subset of probes)
#
# Environment overrides: REPO, SIF, DATA (default $PROJ/data/npy_v3), ALADDIN_DIR, CONFIGS
# (default "fp32 fp32_ckpt amp amp_ckpt fp32_nondet"), SKIP_SELFTEST (1 = skip step 2),
# SMOKE_EXTRA (extra flags for the smoke run, e.g. --grad-ckpt if fp32 does not fit).
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/brain-group-rad}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
ALADDIN_DIR=${ALADDIN_DIR:-$PROJ/baselines/aladdin/Aladdin}
CONFIGS=${CONFIGS:-"fp32 fp32_ckpt amp amp_ckpt fp32_nondet"}
SKIP_SELFTEST=${SKIP_SELFTEST:-0}
SMOKE_EXTRA=${SMOKE_EXTRA:-}
JOB=${SLURM_JOB_ID:-manual}
OUTDIR=$PROJ/scratch/aladdin_mem/$JOB
SMOKE=$PROJ/results/aladdin/smoke_$JOB
TRAIN=baselines/aladdin/train_aladdin.py
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
mkdir -p "$OUTDIR"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export BGR_REPO_SHA
BGR_REPO_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        al "$REPO" "$@" </dev/null
}
cfg_flags() {
    case "$1" in
        fp32) echo "" ;;
        fp32_ckpt) echo "--grad-ckpt" ;;
        amp) echo "--amp" ;;
        amp_ckpt) echo "--amp --grad-ckpt" ;;
        fp32_nondet) echo "--deterministic false" ;;
        *) return 1 ;;
    esac
}

echo "== environment"
run -c 'import sys, torch, numpy, scipy, nibabel
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| cuDNN", torch.backends.cudnn.version(), "| numpy", numpy.__version__, "| scipy", scipy.__version__,
      "| nibabel", nibabel.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU", p.name, "%.0f MiB" % (p.total_memory / 2.0 ** 20))
else:
    print("no CUDA device visible")'
PYF=("$REPO"/baselines/aladdin/*.py "$REPO"/baselines/aladdin/third_party/*.py
     "$REPO"/baselines/aladdin/third_party/aladdin_uncbiag/*.py)
run -m py_compile "${PYF[@]}" && echo "py_compile OK (${#PYF[@]} files)" || { echo "py_compile FAILED"; exit 3; }

if [ "$SKIP_SELFTEST" != "1" ]; then
    echo "== self-test (CPU)"
    ST=(baselines/aladdin/selftest.py --device cpu)
    [ -d "$ALADDIN_DIR/code" ] && ST+=(--aladdin-dir "$ALADDIN_DIR")
    run "${ST[@]}" || { echo "self-test FAILED"; exit 3; }
fi

echo "== probes: $CONFIGS"
for cfg in $CONFIGS; do
    flags=$(cfg_flags "$cfg") || { echo "unknown probe config $cfg"; continue; }
    echo "-- probe $cfg ($flags)"
    # shellcheck disable=SC2086
    run "$TRAIN" --export-root "$DATA" --run-dir "$OUTDIR/run_$cfg" --probe-iters 10 \
        --probe-json "$OUTDIR/probe_$cfg.json" --init-atlas-max 32 $flags
    echo "probe $cfg exit status $?"
done
run -c 'import json, os, sys
d = sys.argv[1]
print("%-12s %-6s %12s %12s %8s %8s" % ("config", "status", "alloc MiB", "reserved MiB", "step s", "data s"))
for c in sys.argv[2:]:
    p = os.path.join(d, "probe_%s.json" % c)
    if not os.path.isfile(p):
        print("%-12s missing" % c)
        continue
    j = json.load(open(p))
    f = lambda v, fmt: ("-" if v is None else fmt % v)
    print("%-12s %-6s %12s %12s %8s %8s" % (c, j["status"], f(j["peak_allocated_mib"], "%.0f"),
          f(j["peak_reserved_mib"], "%.0f"), f(j["step_s"], "%.2f"), f(j["data_wait_s"], "%.2f")))' \
    "$OUTDIR" $CONFIGS

echo "== smoke: $SMOKE"
SMOKE_ARGS=(--export-root "$DATA" --run-dir "$SMOKE" --iters-per-atlas-update 25 --val-every-updates 4
            --ckpt-every-updates 2 --init-atlas-max 32 --val-max 8)
# shellcheck disable=SC2206
SMOKE_ARGS+=($SMOKE_EXTRA)
run "$TRAIN" "${SMOKE_ARGS[@]}" --max-iters 100
rc1=$?
echo "smoke part 1 (100 iterations) exit status $rc1"
run "$TRAIN" "${SMOKE_ARGS[@]}" --max-iters 200
rc2=$?
echo "smoke part 2 (resume to 200) exit status $rc2"
run -c 'import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
tr = [r for r in recs if r.get("type") == "train"]
for r in tr:
    print("iter %5d  loss %.5f  step %.2f s  data %.2f s  peak alloc %s MiB  reserved %s MiB  nonfinite %d"
          % (r["iteration"], r["loss"], r["step_s"], r["data_wait_s"], r["gpu_peak_allocated_mib"],
             r["gpu_peak_reserved_mib"], r["nonfinite"]))
for r in recs:
    if r.get("type") in ("val", "resume"):
        print(json.dumps(r))' "$SMOKE/metrics.jsonl"
rc=$rc1
[ "$rc" -eq 0 ] && rc=$rc2
echo "exit status $rc"
exit $rc
