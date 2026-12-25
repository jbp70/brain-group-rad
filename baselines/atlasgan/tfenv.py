"""TensorFlow process setup for the Atlas-GAN baseline (Python 3.8, TF 2.10).

``setup()`` once per process, before the first GPU op: TF32 off (models/precision.py: A100 TF32
silently degrades float32 matmul / convolutions) and GPU memory growth, or, when
``BGR_TF_GPU_LIMIT_MB`` > 0 (local WSL tests, like tests/tf_setup.py), a fixed logical-device memory
limit instead.
"""
import contextlib
import os
import platform
import sys

import tensorflow as tf

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_STATE = {"done": False}


def setup():
    """Idempotent process setup (TF32 off, memory growth or BGR_TF_GPU_LIMIT_MB). Ignores
    'already initialised' errors (e.g. when tests/tf_setup.py configured the devices first)."""
    if _STATE["done"]:
        return
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from models.precision import configure_tf_precision
    limit = int(os.environ.get("BGR_TF_GPU_LIMIT_MB", "0") or 0)
    configure_tf_precision(tf32=False, memory_growth=not limit)
    if limit > 0:
        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.set_logical_device_configuration(
                    gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=limit)])
            except (RuntimeError, ValueError):
                pass  # already initialised
    _STATE["done"] = True


def has_gpu():
    return bool(tf.config.list_physical_devices("GPU"))


def device_scope(device="auto"):
    """'auto' -> default placement, 'cpu' -> /CPU:0, 'gpu' -> /GPU:0 (RuntimeError without a GPU)."""
    if device == "auto":
        return contextlib.nullcontext()
    if device == "cpu":
        return tf.device("/CPU:0")
    if device == "gpu":
        if not has_gpu():
            raise RuntimeError("--device gpu requested but TensorFlow sees no GPU")
        return tf.device("/GPU:0")
    raise ValueError("device must be auto, cpu or gpu, got %r" % (device,))


def gpu_peak_mib():
    """Peak TF GPU memory of GPU:0 in MiB since the last reset_peak(), None without a GPU."""
    if not has_gpu():
        return None
    try:
        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2.0 ** 20
    except (ValueError, RuntimeError):
        return None


def reset_peak():
    """Reset the GPU:0 peak counter (no-op without a GPU or without the API)."""
    fn = getattr(tf.config.experimental, "reset_memory_stats", None)
    if fn is None or not has_gpu():
        return
    try:
        fn("GPU:0")
    except (ValueError, RuntimeError):
        pass


def versions():
    """Software / hardware versions for run records."""
    out = {"python": platform.python_version(), "tensorflow": tf.__version__,
           "keras": getattr(tf.keras, "__version__", None)}
    for name in ("numpy", "scipy", "nibabel"):
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = None
    try:
        info = tf.sysconfig.get_build_info()
        out["cuda_build"] = info.get("cuda_version")
        out["cudnn_build"] = info.get("cudnn_version")
    except Exception:  # noqa: BLE001  (CPU-only builds)
        out["cuda_build"] = out["cudnn_build"] = None
    gpus = tf.config.list_physical_devices("GPU")
    out["gpu"] = None
    if gpus:
        try:
            out["gpu"] = tf.config.experimental.get_device_details(gpus[0]).get("device_name")
        except Exception:  # noqa: BLE001
            out["gpu"] = gpus[0].name
    out["n_gpus"] = len(gpus)
    out["tf32"] = bool(tf.config.experimental.tensor_float_32_execution_enabled())
    return out
