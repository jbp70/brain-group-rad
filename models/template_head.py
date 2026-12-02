"""H1 template head of the on-demand learned template (learned-template design section 5).

A separate small Keras model (not a part of `GroupRegLevelModel`, design K1): ``n_hidden``
Conv3D(C, 3, 'same', bias, He-normal seeded with ``config.seed + layer index``) each followed by
LeakyReLU(negative_slope), then Conv3D(1, 3, 'same') with a ZERO kernel and bias, so the head
outputs exactly 0 at initialisation (Delta = 0, T_G = A_J at step 0). No normalisation layers.
Parameters at C 16: 1,744 + 6,928 + 6,928 + 433 = 16,033.

Input: the normalised group statistics [1, X, Y, Z, 4] float32 (`runtime.template.head_inputs`);
output [1, X, Y, Z, 1] float32 (multiplied by the scale s and the support by the caller,
`runtime.template.apply_head`). dtype 'float32': every layer float32; 'float16' (memory
fallback): the hidden layers run under the 'mixed_float16' policy (input cast to float16 by
Keras), the last hidden output is cast to float32 and the output conv is float32. Independent
of the global Keras policy: the model itself carries the 'float32' policy, so under a global
'mixed_float16' (AMP training) Keras does not autocast the head input to float16 at the model
boundary (implementation review M1; the predict loader builds the head under a float32 policy).

The constructor ends with one call on ``tf.zeros([1, 8, 8, 8, 4])`` so every variable exists
before a `tf.recompute_grad` block traces it and before a checkpoint restore.
"""
import tensorflow as tf

from models.template_config import TemplateHeadConfig  # noqa: F401  (re-exported, design 5 name)

N_INPUT_CHANNELS = 4


class TemplateHead(tf.keras.Model):
    """H1: n_hidden x (Conv3D(C, 3) + LeakyReLU) + Conv3D(1, 3) with a zero kernel and bias."""

    def __init__(self, config=None, name="template_head"):
        super().__init__(name=name, dtype="float32")
        self.config = TemplateHeadConfig() if config is None else config
        cfg = self.config
        hidden_dtype = "mixed_float16" if cfg.dtype == "float16" else "float32"
        self.hidden = []
        self.acts = []
        for k in range(int(cfg.n_hidden)):
            self.hidden.append(tf.keras.layers.Conv3D(
                int(cfg.channels), 3, padding="same", use_bias=True,
                kernel_initializer=tf.keras.initializers.HeNormal(seed=int(cfg.seed) + k),
                bias_initializer="zeros", dtype=hidden_dtype, name="conv%d" % k))
            self.acts.append(tf.keras.layers.LeakyReLU(alpha=float(cfg.negative_slope), dtype=hidden_dtype,
                                                       name="act%d" % k))
        self.out_conv = tf.keras.layers.Conv3D(1, 3, padding="same", use_bias=True, kernel_initializer="zeros",
                                               bias_initializer="zeros", dtype="float32", name="out")
        self(tf.zeros([1, 8, 8, 8, N_INPUT_CHANNELS], tf.float32))

    def call(self, x):
        h = tf.convert_to_tensor(x)
        for conv, act in zip(self.hidden, self.acts):
            h = act(conv(h))
        return self.out_conv(tf.cast(h, tf.float32))
