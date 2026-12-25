"""Minimal stand-in for the two tensorflow_addons layers imported by Atlas-GAN's src/networks.py.

``SpectralNormalization`` is the TFA v0.11.2 implementation (spectral_normalization.py, Apache-2.0,
typeguard decorator removed). ``InstanceNormalization`` is only used by Atlas-GAN with
``normreg=True`` (not used in the paper) and is not provided: tensorflow_addons cannot be installed
in tf10_nv.sif (TFA 0.11.2 targets TF 2.2 / 2.3).
"""
from .spectral_normalization import SpectralNormalization

__all__ = ["SpectralNormalization", "InstanceNormalization"]


class InstanceNormalization(object):
    """Placeholder: constructing it raises NotImplementedError."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "InstanceNormalization is only used with normreg=True, which the Atlas-GAN paper does not use; "
            "tensorflow_addons is not in tf10_nv.sif")
