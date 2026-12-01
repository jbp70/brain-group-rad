"""Configuration records of the on-demand learned template (TF-free).

Learned-template design (`.agents/tasks/learned-template/design.md` v1.2) sections 5, 6.3 and 11.
The dataclasses live here, without TensorFlow, so `runtime.args`, main.py's resume guard, the run
checker and the scripts can build and compare the records without importing TF (the
`data_loading.params.SynthConfig` pattern). `models.template_head` re-exports
`TemplateHeadConfig`.

* `TemplateHeadConfig`: the H1 head (variant 'h1' only; 8-16 channels; n_hidden 3x3x3 convs +
  one zero-initialised output conv; LeakyReLU slope; dtype 'float32' or 'float16' (hidden convs
  in mixed_float16, output conv float32); He-normal seed).
* `TemplateConfig`: everything the training step needs (head, head config, loss weights, the
  forward-template mode, the Jacobian gradient switch, the trained parts, the V3 chunk size).
  ``to_record()`` is the config.json ``template`` record of design 6.3 (written only when the
  template is on); ``from_record`` is its inverse.
"""
import dataclasses
import math
from typing import Optional

HEADS = ("none", "h1")
HEAD_VARIANTS = ("h1",)
HEAD_DTYPES = ("float32", "float16")
FWD_MODES = ("loo", "inclusive")
RECORD_VERSION = 1
HEAD_CHANNELS_RANGE = (8, 16)
# Same values as runtime.args.TRAIN_PARTS (runtime.args imports this module; a test keeps them equal).
TRAIN_PARTS = ("all", "deform", "template_head")


def _jsonable(v):
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v


def _untuple(v):
    if isinstance(v, list):
        return tuple(_untuple(x) for x in v)
    return v


@dataclasses.dataclass
class TemplateHeadConfig:
    """H1 template head (design 5)."""
    variant: str = "h1"              # only H1 is implemented; H2 is a documented future option
    channels: int = 16               # 8-16 (D2)
    n_hidden: int = 3                # hidden 3x3x3 convs (+ 1 output conv); receptive field 9 voxels
    negative_slope: float = 0.01     # LeakyReLU, as the network
    dtype: str = "float32"           # 'float16' = memory fallback (hidden convs fp16, output conv float32)
    seed: int = 0

    def __post_init__(self):
        if self.variant not in HEAD_VARIANTS:
            raise ValueError("TemplateHeadConfig.variant must be one of %s, got %r" % (HEAD_VARIANTS, self.variant))
        lo, hi = HEAD_CHANNELS_RANGE
        if isinstance(self.channels, bool) or not isinstance(self.channels, int) or not lo <= self.channels <= hi:
            raise ValueError("TemplateHeadConfig.channels must be an int in [%d, %d], got %r"
                             % (lo, hi, self.channels))
        if isinstance(self.n_hidden, bool) or not isinstance(self.n_hidden, int) or self.n_hidden < 1:
            raise ValueError("TemplateHeadConfig.n_hidden must be an int >= 1, got %r" % (self.n_hidden,))
        if not (isinstance(self.negative_slope, (int, float)) and math.isfinite(float(self.negative_slope))
                and float(self.negative_slope) >= 0):
            raise ValueError("TemplateHeadConfig.negative_slope must be finite and >= 0, got %r"
                             % (self.negative_slope,))
        if self.dtype not in HEAD_DTYPES:
            raise ValueError("TemplateHeadConfig.dtype must be one of %s, got %r" % (HEAD_DTYPES, self.dtype))
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("TemplateHeadConfig.seed must be an int, got %r" % (self.seed,))

    def to_record(self):
        """JSON-safe dict (dataclasses.asdict; tuples become lists)."""
        return _jsonable(dataclasses.asdict(self))

    @classmethod
    def from_record(cls, rec):
        """Inverse of `to_record`: unknown keys -> ValueError, lists -> tuples."""
        if not isinstance(rec, dict):
            raise ValueError("template head record must be a dict, got %r" % (rec,))
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(rec) - names)
        if unknown:
            raise ValueError("unknown template head record keys %s (known %s)" % (unknown, sorted(names)))
        return cls(**{k: _untuple(v) for k, v in rec.items()})


@dataclasses.dataclass
class TemplateConfig:
    """Learned-template training configuration (design 4.2 / 4.4 / 6.3 / 11)."""
    head: str = "none"                                  # 'none' (V1) | 'h1' (V2 / V3)
    head_config: Optional[TemplateHeadConfig] = None    # required iff head == 'h1'
    lambda_fwd_ncc: float = 0.0
    lambda_fwd_dice: float = 0.0
    lambda_anchor: float = 0.1
    fwd_mode: str = "loo"                               # 'loo' (training default) | 'inclusive'
    jacobian_grad: bool = True                          # False: w = stop_gradient(relu(J))
    train_parts: str = "all"
    reg_chunk: int = 0                                  # V3 chunked eval forward (FEAT-003)

    def __post_init__(self):
        if self.head not in HEADS:
            raise ValueError("TemplateConfig.head must be one of %s, got %r" % (HEADS, self.head))
        if isinstance(self.head_config, dict):
            self.head_config = TemplateHeadConfig.from_record(self.head_config)
        if self.head == "h1" and not isinstance(self.head_config, TemplateHeadConfig):
            raise ValueError("TemplateConfig.head 'h1' needs a TemplateHeadConfig, got %r" % (self.head_config,))
        if self.head == "none" and self.head_config is not None:
            raise ValueError("TemplateConfig.head 'none' takes no head_config, got %r" % (self.head_config,))
        for k in ("lambda_fwd_ncc", "lambda_fwd_dice", "lambda_anchor"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or v < 0:
                raise ValueError("TemplateConfig.%s must be finite and >= 0, got %r" % (k, v))
            setattr(self, k, float(v))
        if self.fwd_mode not in FWD_MODES:
            raise ValueError("TemplateConfig.fwd_mode must be one of %s, got %r" % (FWD_MODES, self.fwd_mode))
        if not isinstance(self.jacobian_grad, bool):
            raise ValueError("TemplateConfig.jacobian_grad must be a bool, got %r" % (self.jacobian_grad,))
        if self.train_parts not in TRAIN_PARTS:
            raise ValueError("TemplateConfig.train_parts must be one of %s, got %r" % (TRAIN_PARTS, self.train_parts))
        if isinstance(self.reg_chunk, bool) or not isinstance(self.reg_chunk, int) or self.reg_chunk < 0:
            raise ValueError("TemplateConfig.reg_chunk must be an int >= 0, got %r" % (self.reg_chunk,))

    @property
    def atlas_default(self):
        """Atlas predict uses by default for a checkpoint with this record (design 6.3 / 9.1)."""
        return "learned" if self.head == "h1" else "jacw"

    def to_record(self):
        """The config.json ``template`` record (design 6.3)."""
        return {"version": RECORD_VERSION, "head": self.head,
                "head_config": None if self.head_config is None else self.head_config.to_record(),
                "lambda_fwd_ncc": self.lambda_fwd_ncc, "lambda_fwd_dice": self.lambda_fwd_dice,
                "lambda_anchor": self.lambda_anchor, "fwd_mode": self.fwd_mode,
                "jacobian_grad": self.jacobian_grad, "train_parts": self.train_parts,
                "reg_chunk": self.reg_chunk, "atlas_default": self.atlas_default}

    @classmethod
    def from_record(cls, rec):
        """Inverse of `to_record`: unknown keys or a version other than 1 -> ValueError;
        ``atlas_default`` must agree with the head."""
        if not isinstance(rec, dict):
            raise ValueError("template record must be a dict, got %r" % (rec,))
        rec = dict(rec)
        version = rec.pop("version", None)
        if version != RECORD_VERSION:
            raise ValueError("template record version must be %d, got %r" % (RECORD_VERSION, version))
        atlas_default = rec.pop("atlas_default", None)
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(rec) - names)
        if unknown:
            raise ValueError("unknown template record keys %s (known %s)" % (unknown, sorted(names)))
        hc = rec.get("head_config")
        if hc is not None:
            rec["head_config"] = TemplateHeadConfig.from_record(hc)
        cfg = cls(**rec)
        if atlas_default is not None and atlas_default != cfg.atlas_default:
            raise ValueError("template record atlas_default %r does not match head %r (expected %r)"
                             % (atlas_default, cfg.head, cfg.atlas_default))
        return cfg
