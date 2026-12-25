#!/usr/bin/env bash
# Local checks of the AtlasMorph baseline in WSL (two conda envs).
#
# Usage (from Windows PowerShell):
#   wsl -d Ubuntu env UPSTREAM_DIR=/mnt/e/.../atlasmorph_upstream bash /mnt/e/.../baselines/atlasmorph/run_selftest_wsl.sh
# UPSTREAM_DIR (optional) = directory with the clones voxelmorph/ (dev-tensorflow 75ac2a2),
# neurite/ (v0.2, 40c0199) and pystrum/ (d83bd99); enables the upstream-equivalence group.
#
# 1. tf_gpu (TF 2.10, Python 3.9): versions, py_compile of baselines/atlasmorph, the synthetic CPU
#    self-test, python -m unittest tests.test_atlasmorph_baseline (TF self-test groups as subprocesses)
# 2. bgr_preproc38 (Python 3.8, numpy 1.21.1, no TF): ast feature_version (3, 8) of every
#    baselines/atlasmorph .py file + tests/test_atlasmorph_baseline.py, the unittest (TF tests skip)
# Exit status 0 only if every step passed.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
export PYTHONDONTWRITEBYTECODE=1
set +u
status=0
PYFILES=$(find baselines/atlasmorph -name "*.py" | sort)

echo "=== [1/2] tf_gpu: versions + py_compile + self-test + unittest ==="
conda activate tf_gpu
export TF_CPP_MIN_LOG_LEVEL=3 TF_CUDNN_WORKSPACE_LIMIT_IN_MB=512 BGR_TF_GPU_LIMIT_MB=6000 TF_CUDNN_USE_AUTOTUNE=0
python -c "import sys, tensorflow as tf, numpy, scipy, nibabel; print('python', sys.version.split()[0], '| tensorflow', tf.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| nibabel', nibabel.__version__)" || status=1
# shellcheck disable=SC2086
python -m py_compile $PYFILES && echo "py_compile OK ($(echo $PYFILES | wc -w) files)" || status=1
start=$(date +%s)
python baselines/atlasmorph/selftest.py --device cpu ${UPSTREAM_DIR:+--upstream-dir "$UPSTREAM_DIR"} || status=1
echo "self-test wall time $(( $(date +%s) - start )) s"
start=$(date +%s)
python -m unittest tests.test_atlasmorph_baseline -v || status=1
echo "unittest (tf_gpu) wall time $(( $(date +%s) - start )) s"
conda deactivate
unset BGR_TF_GPU_LIMIT_MB TF_CUDNN_WORKSPACE_LIMIT_IN_MB TF_CUDNN_USE_AUTOTUNE

echo "=== [2/2] bgr_preproc38: py3.8 syntax + unittest (TF tests skip) ==="
conda activate bgr_preproc38
python --version
# shellcheck disable=SC2086
python - $PYFILES tests/test_atlasmorph_baseline.py <<'EOF' || status=1
import ast, sys
for f in sorted(sys.argv[1:]):
    ast.parse(open(f).read(), f, feature_version=(3, 8))
print("ast feature_version=(3, 8) OK (%d files)" % len(sys.argv[1:]))
EOF
python -m unittest tests.test_atlasmorph_baseline -v || status=1
conda deactivate

find "$REPO/baselines/atlasmorph" -name "__pycache__" -type d -prune -exec rm -rf {} +   # from py_compile
echo "run_selftest_wsl status: $status"
exit $status
