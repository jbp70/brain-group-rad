#!/usr/bin/env bash
# Local checks of the Aladdin baseline in WSL (three conda envs).
#
# Usage (from Windows PowerShell):
#   wsl -d Ubuntu env ALADDIN_DIR=/mnt/d/.../Aladdin bash /mnt/d/.../baselines/aladdin/run_selftest_wsl.sh
# ALADDIN_DIR (optional) = clone of https://github.com/uncbiag/Aladdin at 19eed35 (enables the
# upstream-equivalence group of the self-test).
#
# 1. pt_gpu (torch 1.8.1, Python 3.9): py_compile of baselines/aladdin, the synthetic CPU self-test,
#    python -m unittest tests.test_aladdin_baseline
# 2. bgr_preproc38 (Python 3.8, numpy 1.21.1, no torch): ast feature_version (3, 8) of every
#    baselines/aladdin .py file + tests/test_aladdin_baseline.py, the unittest (torch tests skip)
# 3. tf_gpu (TF 2.10, no torch): python -m unittest tests.test_aladdin_baseline tests.test_miriad_eval
# Exit status 0 only if every step passed.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
export PYTHONDONTWRITEBYTECODE=1
set +u
status=0
PYFILES=$(find baselines/aladdin -name "*.py" | sort)

echo "=== [1/3] pt_gpu: py_compile + self-test + unittest ==="
conda activate pt_gpu
python -c "import sys, torch, numpy, scipy, nibabel; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| nibabel', nibabel.__version__)"
# shellcheck disable=SC2086
python -m py_compile $PYFILES && echo "py_compile OK" || status=1
start=$(date +%s)
python baselines/aladdin/selftest.py --device cpu ${ALADDIN_DIR:+--aladdin-dir "$ALADDIN_DIR"} || status=1
echo "self-test wall time $(( $(date +%s) - start )) s"
start=$(date +%s)
python -m unittest tests.test_aladdin_baseline -v || status=1
echo "unittest (pt_gpu) wall time $(( $(date +%s) - start )) s"
conda deactivate

echo "=== [2/3] bgr_preproc38: py3.8 syntax + unittest (torch tests skip) ==="
conda activate bgr_preproc38
python --version
# shellcheck disable=SC2086
python - $PYFILES tests/test_aladdin_baseline.py <<'EOF' || status=1
import ast, sys
for f in sorted(sys.argv[1:]):
    ast.parse(open(f).read(), f, feature_version=(3, 8))
print("ast feature_version=(3, 8) OK (%d files)" % len(sys.argv[1:]))
EOF
python -m unittest tests.test_aladdin_baseline -v || status=1
conda deactivate

echo "=== [3/3] tf_gpu: unittest test_aladdin_baseline + test_miriad_eval ==="
conda activate tf_gpu
export TF_CPP_MIN_LOG_LEVEL=3
python -m unittest tests.test_aladdin_baseline tests.test_miriad_eval -v || status=1
conda deactivate

find "$REPO/baselines/aladdin" -name "__pycache__" -type d -prune -exec rm -rf {} +   # from py_compile
echo "run_selftest_wsl status: $status"
exit $status
