#!/usr/bin/env bash
# Run the unit tests locally in WSL.
#
# Usage (from Windows PowerShell):
#   wsl -d Ubuntu bash /mnt/e/Research/Brain_Registration_Projects/brain-group-rad/tests/run_tests_wsl.sh
#
# 1. Python 3.8 syntax check of models/, data_loading/, runtime/, main.py, tests/ and tests/gpu/
#    plus the TF-free numpy references, in the bgr_preproc38 env (Python 3.8, numpy 1.21.1,
#    scipy 1.4.1, no TF), as a stand-in for the container's Python 3.8.10. TF-free imports of
#    runtime.args / runtime.schedulers and `main.py --help`. `bash -n` on the GPU runner scripts
#    and the SLURM scripts. The TF-free unit tests (memory model, width presets, step times,
#    SLURM scripts) with a check that TensorFlow was not imported.
# 2. The full unittest suite in the tf_gpu env (TF 2.10, Python 3.9). That env crashes when the
#    GPU is hidden, so CUDA_VISIBLE_DEVICES is left alone. Neither env has nvidia.dali, so the
#    DALI-dependent tests skip. tests/gpu/ (DALI GPU verification) is not part of discovery.
#    Every test module runs in its own process (GPU memory held over between modules filled the
#    6 GB limit in one process); the GPU memory-measurement classes are skipped in their module
#    (BGR_DEFER_MEMORY_TESTS=1) and run last, each in a fresh process.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
source ~/miniconda3/etc/profile.d/conda.sh
export PYTHONDONTWRITEBYTECODE=1

PYFILES="models/*.py data_loading/*.py runtime/*.py main.py tests/*.py tests/gpu/*.py scripts/memory_model.py scripts/step_times_from_metrics.py slurm/sweep_level4.py scripts/summarize_runs.py scripts/collect_memory_runs.py scripts/synth_preview.py scripts/compare_synth_eval.py scripts/compare_tta.py scripts/compare_checkpoint_parts.py scripts/make_subsets.py scripts/template_loo.py scripts/template_detail.py scripts/template_memory_select.py scripts/template_ncurve_table.py scripts/adni_tau_mni.py scripts/pet_template_eval.py scripts/figure_atlas.py baselines/multimorph/run_multimorph_group.py baselines/ants/run_ants_groupwise.py predict.py eval_synth.py inference/*.py evaluation/*.py"
# Login-node helpers (retrain-prereqs design 7.4): Python 3.6 syntax, stdlib only.
PY36FILES="slurm/sweep_level4.py scripts/summarize_runs.py"
status=0
echo "=== [1/2] py3.8 syntax check + numpy references (bgr_preproc38) ==="
conda activate bgr_preproc38
python --version
python -c "import numpy, scipy; print('numpy', numpy.__version__, '| scipy', scipy.__version__)"
python -m py_compile $PYFILES && echo "py_compile OK" || status=1
python - $PYFILES <<'EOF' || status=1
import ast, sys
for f in sorted(sys.argv[1:]):
    ast.parse(open(f).read(), f, feature_version=(3, 8))
print("ast feature_version=(3, 8) OK (%d files)" % len(sys.argv[1:]))
EOF
python - $PY36FILES <<'EOF' || status=1
import ast, sys
for f in sorted(sys.argv[1:]):
    ast.parse(open(f).read(), f, feature_version=(3, 6))
print("ast feature_version=(3, 6) OK (%d login-node helpers)" % len(sys.argv[1:]))
EOF
python tests/np_reference.py || status=1
python -c "import data_loading.params, data_loading.dali_loader as d; print('data_loading imports without TF/DALI; DALI_AVAILABLE =', d.DALI_AVAILABLE)" || status=1
python -c "import runtime.args, runtime.schedulers, sys; assert 'tensorflow' not in sys.modules; print('runtime.args / runtime.schedulers import without TF')" || status=1
python main.py --help >/dev/null && echo "main.py --help OK (no TF)" || status=1
python -c "import sys, eval_synth; assert 'tensorflow' not in sys.modules" && python eval_synth.py --help >/dev/null && echo "eval_synth.py --help OK (no TF)" || status=1
for s in tests/gpu/run_verify_glacier.sh tests/gpu/run_overfit_glacier.sh slurm/train_debug.sh slurm/m7_three_task.sh slurm/m8_memory.sh slurm/m8_level2_cascade.sh slurm/m9_memory.sh slurm/m9_level1_cascade.sh slurm/m10_batch_memory.sh slurm/m10_batch_memory_capped.sh slurm/m11_random_sources.sh slurm/m11_fp32_width_memory.sh slurm/r_level4.sh slurm/r_level2.sh slurm/r_level1.sh slurm/predict_mindboggle.sh slurm/predict_mindboggle_multi.sh slurm/tta_mindboggle.sh slurm/compare_tta.sh slurm/eval_mindboggle.sh slurm/verify_synth.sh slurm/synth_preview.sh slurm/eval_synth.sh slurm/r_cascade.sh slurm/fgi_memory.sh slurm/r_level1_scratch.sh slurm/template_memory.sh slurm/template_eval_arm.sh slurm/template_ncurve_predict.sh slurm/template_ncurve_eval.sh slurm/adni_tau_mni.sh slurm/multimorph_group.sh slurm/ants_groupwise.sh slurm/pet_template_eval.sh; do
    bash -n "$s" && echo "bash -n $s OK" || status=1
done
# TF-free unit tests (milestone 9: memory model, width presets, step times, SLURM scripts) in the
# py3.8 env; TensorFlow must not be imported.
python - <<'EOF' || status=1
import sys, unittest
names = ["tests.test_memory_model", "tests.test_width_presets", "tests.test_step_times", "tests.test_slurm_scripts",
         "tests.test_sweep_tools", "tests.test_collect_memory_runs", "tests.test_predict_store",
         "tests.test_predict_levels", "tests.test_compare_tta", "tests.test_template_config",
         "tests.test_template_tools", "tests.test_adni_tau_mni", "tests.test_pet_baselines", "tests.test_pet_template_eval"]
result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(names))
assert "tensorflow" not in sys.modules, "tensorflow was imported by the TF-free tests"
print("TF-free tests OK without TF (%d tests)" % result.testsRun if result.wasSuccessful() else "TF-free tests FAILED")
sys.exit(0 if result.wasSuccessful() else 1)
EOF
conda deactivate

echo "=== [2/2] unittest suite (tf_gpu) ==="
conda activate tf_gpu
export TF_CPP_MIN_LOG_LEVEL=3
# 8 GB GTX 1080 under WSL: with memory growth, cuDNN autotune workspaces push TF to the last GB,
# where WSL pages GPU memory to host RAM and full-width steps take minutes. A 512 MB workspace cap
# keeps them at ~1 s, and a fixed 6 GB TF memory limit (tests/tf_setup.py) keeps TF out of the
# last GB (milestone-4 report). Local only; the cluster GPUs have 40-48 GB.
export TF_CUDNN_WORKSPACE_LIMIT_IN_MB=512
export BGR_TF_GPU_LIMIT_MB=6000
# cuDNN autotune off: on this GTX 1080 the first full-width backward pass of a process with
# autotune on returned 512 NaN entries in the encoder l3 conv-kernel gradient (all later calls
# and the CPU were finite; .agents/tasks/milestone-4/diag_nan_grad.py), which made
# TestGradients flaky. Local only.
export TF_CUDNN_USE_AUTOTUNE=0
python -c "import sys, tensorflow as tf, numpy, scipy; print('python', sys.version.split()[0], '| tf', tf.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__)" 2>&1 | grep -v "cuBLAS factory"
python -c "import nibabel" || { echo "tf_gpu needs nibabel (pip install nibabel==3.1.1)"; status=1; }
start=$(date +%s)
# One process per test module (retrain-prereqs integration): in a single `discover` process the
# GPU memory held over from earlier modules filled the 6000 MB limit after ~640 tests (OOMs on
# 30 MB tensors in test_group_net, the level-2 validation-memory test, the pair-recompute growth
# bound), while every module passes in a fresh process. The GPU memory-measurement classes are
# also skipped inside their module (BGR_DEFER_MEMORY_TESTS=1, tests/tf_setup.py) and run last,
# each in its own process, since their peaks depend on what ran before them in the process.
outdir=$(mktemp -d)
n_run=0; n_skip=0; n_bad=0; bad_mods=""
run_one() {   # run_one <unittest name> <defer 0|1>
    local name="$1" log="$outdir/$1.log" rc_one
    if [ "$2" = "1" ]; then
        BGR_DEFER_MEMORY_TESTS=1 python -m unittest "$name" -v > "$log" 2>&1
    else
        python -m unittest "$name" -v > "$log" 2>&1
    fi
    rc_one=$?
    grep -v "cuBLAS factory" "$log"
    local ran skip
    ran=$(sed -n 's/^Ran \([0-9]*\) tests\{0,1\} in .*/\1/p' "$log" | tail -n 1)
    skip=$(sed -n 's/.*skipped=\([0-9]*\).*/\1/p' "$log" | tail -n 1)
    n_run=$((n_run + ${ran:-0})); n_skip=$((n_skip + ${skip:-0}))
    echo "--- $name: exit code $rc_one, ${ran:-0} tests, ${skip:-0} skipped"
    if [ "$rc_one" -ne 0 ]; then n_bad=$((n_bad + 1)); bad_mods="$bad_mods $name"; status=1; fi
}
for f in tests/test_*.py; do
    m="${f%.py}"; run_one "${m//\//.}" 1
done
for t in tests.test_pair_recompute.TestPairRecomputeMemory tests.test_val_chunk.TestValidationMemory tests.test_template_split.TestSplitMemory; do
    run_one "$t" 0
done
rm -rf "$outdir"
echo "unittest summary: $((n_run - 3)) tests ($((n_skip - 3)) skipped; the 3 deferred memory tests are counted once, as run in their own process), $n_bad failing invocation(s):${bad_mods:- none}"
echo "suite status: $status, unittest wall time: $(( $(date +%s) - start )) s"
find "$REPO/models" "$REPO/data_loading" "$REPO/runtime" "$REPO/tests" -name "__pycache__" -type d -prune -exec rm -rf {} +
exit $status
