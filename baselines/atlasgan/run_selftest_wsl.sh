#!/usr/bin/env bash
# Local checks of the Atlas-GAN baseline in WSL (two conda envs).
#
# Usage (from Windows PowerShell):
#   wsl -d Ubuntu env ATLASGAN_DIR=/mnt/e/.../Atlas-GAN bash /mnt/e/.../baselines/atlasgan/run_selftest_wsl.sh
# ATLASGAN_DIR (optional) = clone of https://github.com/neel-dey/Atlas-GAN at 4f30012 (enables the
# upstream-equivalence group of the self-test and tests.test_atlasgan_baseline's test_upstream).
#
# 1. tf_gpu (TF 2.10, Python 3.9, local GPU with a 6000 MB logical limit): py_compile of baselines/atlasgan,
#    the self-test (all groups), python -m unittest tests.test_atlasgan_baseline
# 2. bgr_preproc38 (Python 3.8, numpy 1.21.1, no TF): ast feature_version (3, 8) of every baselines/atlasgan
#    .py file + tests/test_atlasgan_baseline.py, the unittest (TF tests skip)
# Exit status 0 only if every step passed.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
export PYTHONDONTWRITEBYTECODE=1
set +u
status=0
PYFILES=$(find baselines/atlasgan -name "*.py" | sort)

echo "=== [1/2] tf_gpu: py_compile + self-test + unittest ==="
conda activate tf_gpu
export TF_CPP_MIN_LOG_LEVEL=3 TF_CUDNN_WORKSPACE_LIMIT_IN_MB=512 BGR_TF_GPU_LIMIT_MB=6000 TF_CUDNN_USE_AUTOTUNE=0
python -c "import sys, tensorflow as tf, numpy, scipy, nibabel; print('python', sys.version.split()[0], '| tf', tf.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| nibabel', nibabel.__version__, '| GPUs', len(tf.config.list_physical_devices('GPU')))"
# shellcheck disable=SC2086
python -m py_compile $PYFILES && echo "py_compile OK" || status=1
start=$(date +%s)
python baselines/atlasgan/selftest.py ${ATLASGAN_DIR:+--atlasgan-dir "$ATLASGAN_DIR"} || status=1
echo "self-test wall time $(( $(date +%s) - start )) s"
start=$(date +%s)
python -m unittest tests.test_atlasgan_baseline -v || status=1
echo "unittest (tf_gpu) wall time $(( $(date +%s) - start )) s"
conda deactivate

echo "=== [2/2] bgr_preproc38: py3.8 syntax + unittest (TF tests skip) ==="
conda activate bgr_preproc38
python --version
# shellcheck disable=SC2086
python - $PYFILES tests/test_atlasgan_baseline.py <<'EOF' || status=1
import ast, sys
for f in sorted(sys.argv[1:]):
    with open(f) as fh:
        ast.parse(fh.read(), f, feature_version=(3, 8))
print("ast feature_version=(3, 8) OK (%d files)" % len(sys.argv[1:]))
EOF
python -m unittest tests.test_atlasgan_baseline -v || status=1
conda deactivate

find "$REPO/baselines/atlasgan" -name "__pycache__" -type d -prune -exec rm -rf {} +   # from py_compile
echo "run_selftest_wsl status: $status"
exit $status
