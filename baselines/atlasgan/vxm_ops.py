"""The voxelmorph / neurite operations used by Atlas-GAN, written for TensorFlow 2 (Python 3.8).

Atlas-GAN (neel-dey/Atlas-GAN at 4f30012) imports SpatialTransformer, VecInt, RescaleTransform (layers),
NCC, NonSquareNCC, Grad (losses), MeanStream_old and LocalParamWithInput from a 2021 snapshot of
voxelmorph and neurite bundled in its ext/ folder (GPLv3 file headers). This module is our own code,
written from a behaviour specification of those functions; no source was copied. The self-test group
``upstream`` (baselines/atlasgan/selftest.py, check U5, and the model / training-step checks U2-U4, U8)
compares it with the bundled snapshot.

Conventions (as voxelmorph): volumes [B, *S, C]; displacements [B, *S, 3] in voxels on the output grid,
channel d = array axis d ('ij' indexing); SpatialTransformer pulls, out(x) = vol(x + u(x)), with linear
interpolation and edge clamping outside the grid. Only the options Atlas-GAN uses are implemented
(linear interpolation, 'ij' indexing, no fill value, dense transforms, scaling and squaring).
"""
import itertools

import numpy as np
import tensorflow as tf

__all__ = ["interpn", "transform", "integrate_ss", "resize", "SpatialTransformer", "VecInt", "RescaleTransform",
           "MeanStreamOld", "LocalParamWithInput", "NCC", "NonSquareNCC", "Grad"]


# ------------------------------------------------------------------ interpolation / warping
def interpn(vol, loc):
    """Linear interpolation of ``vol`` [S0, S1, S2, C] (or [S0, S1, S2]) at ``loc`` [*T, 3] (float32
    voxel coordinates along the array axes) -> [*T, C].

    Per axis: c = clip(loc, 0, S - 1), i0 = clip(floor(loc), 0, S - 1), i1 = clip(i0 + 1, 0, S - 1);
    the lower corner gets the weight i1 - c, the upper corner 1 - (i1 - c), so points outside the grid
    take the edge value. The 8 corners are summed in itertools.product([0, 1], repeat=3) order."""
    vol = tf.convert_to_tensor(vol)
    if vol.shape.rank == 3:
        vol = vol[..., None]
    if vol.shape.rank != 4:
        raise ValueError("interpn: vol must be [S0, S1, S2(, C)], got %s" % (vol.shape,))
    dims = vol.shape.as_list()
    size, nch = dims[:3], dims[3]
    if any(s is None for s in dims):
        raise ValueError("interpn: vol needs a static shape, got %s" % (vol.shape,))
    loc = tf.cast(loc, tf.float32)
    if loc.shape[-1] != 3:
        raise ValueError("interpn: loc must be [..., 3], got %s" % (loc.shape,))
    floor = tf.floor(loc)
    clipped, lower, upper = [], [], []
    for d in range(3):
        top = float(size[d] - 1)
        clipped.append(tf.clip_by_value(loc[..., d], 0.0, top))
        lower.append(tf.clip_by_value(floor[..., d], 0.0, top))
        upper.append(tf.clip_by_value(lower[d] + 1.0, 0.0, top))
    w_lower = [upper[d] - clipped[d] for d in range(3)]  # corner bit 0
    w_upper = [1.0 - w for w in w_lower]  # corner bit 1
    weights = (w_lower, w_upper)
    index = ([tf.cast(f, tf.int32) for f in lower], [tf.cast(f, tf.int32) for f in upper])
    flat = tf.reshape(vol, [-1, nch])
    out = None
    for corner in itertools.product([0, 1], repeat=3):
        i, j, k = (index[corner[d]][d] for d in range(3))
        flat_index = i * (size[1] * size[2]) + j * size[2] + k  # C order
        w = weights[corner[0]][0] * weights[corner[1]][1] * weights[corner[2]][2]
        term = w[..., None] * tf.gather(flat, flat_index)
        out = term if out is None else out + term
    return out


def _grid(size):
    return tf.meshgrid(*[tf.range(int(n)) for n in size], indexing="ij")


def transform(vol, disp):
    """Pull one volume [*S, C] through a displacement [*T, 3] (voxels, on the output grid T):
    out(x) = vol(x + disp(x))."""
    disp = tf.convert_to_tensor(disp)
    size = disp.shape.as_list()[:-1]
    if len(size) != 3 or any(s is None for s in size):
        raise ValueError("transform: disp must be [S0, S1, S2, 3] with a static shape, got %s" % (disp.shape,))
    grid = _grid(size)
    loc = tf.stack([tf.cast(grid[d], tf.float32) + disp[..., d] for d in range(3)], -1)
    return interpn(vol, loc)


def integrate_ss(vel, nb_steps):
    """Scaling and squaring of one stationary velocity [*S, 3]: v / 2^n, then n times v = v + v(x + v)."""
    disp = vel / (2 ** nb_steps)
    for _ in range(nb_steps):
        disp = disp + transform(disp, disp)
    return disp


def resize(vol, zoom):
    """Resize one volume [*S, C] by ``zoom`` (new size int(S * zoom)) with align-corners sampling:
    output index y samples the input at y * (S - 1) / (new - 1)."""
    vol = tf.convert_to_tensor(vol)
    size = vol.shape.as_list()[:3]
    new = [int(s * zoom) for s in size]
    lin = [tf.linspace(0.0, s - 1.0, n) for s, n in zip(size, new)]
    return interpn(vol, tf.stack(tf.meshgrid(*lin, indexing="ij"), -1))


def _check_options(interp_method="linear", indexing="ij", fill_value=None):
    if interp_method != "linear":
        raise ValueError("only interp_method='linear' is implemented, got %r" % (interp_method,))
    if indexing != "ij":
        raise ValueError("only indexing='ij' is implemented, got %r" % (indexing,))
    if fill_value is not None:
        raise ValueError("only fill_value=None (edge clamp) is implemented, got %r" % (fill_value,))


class SpatialTransformer(tf.keras.layers.Layer):
    """call([vol [B, *S, C], disp [B, *T, 3]]) -> [B, *T, C]: out(x) = vol(x + disp(x)) per batch item."""

    def __init__(self, interp_method="linear", indexing="ij", fill_value=None, **kwargs):
        _check_options(interp_method, indexing, fill_value)
        super().__init__(**kwargs)
        self.interp_method, self.indexing, self.fill_value = interp_method, indexing, fill_value

    def get_config(self):
        config = super().get_config()
        config.update(interp_method=self.interp_method, indexing=self.indexing, fill_value=self.fill_value)
        return config

    def call(self, inputs):
        if len(inputs) != 2:
            raise ValueError("SpatialTransformer expects [vol, disp], got %d inputs" % len(inputs))
        vol, disp = inputs
        return tf.map_fn(lambda a: transform(a[0], a[1]), (vol, disp), fn_output_signature=tf.float32)


class VecInt(tf.keras.layers.Layer):
    """Scaling-and-squaring integration of a stationary velocity [B, *S, 3] -> displacement [B, *S, 3]."""

    def __init__(self, indexing="ij", method="ss", int_steps=7, **kwargs):
        _check_options(indexing=indexing)
        if method not in ("ss", "scaling_and_squaring"):
            raise ValueError("only method='ss' (scaling and squaring) is implemented, got %r" % (method,))
        super().__init__(**kwargs)
        self.indexing, self.method, self.int_steps = indexing, method, int(int_steps)

    def get_config(self):
        config = super().get_config()
        config.update(indexing=self.indexing, method=self.method, int_steps=self.int_steps)
        return config

    def call(self, inputs):
        return tf.map_fn(lambda v: integrate_ss(v, self.int_steps), inputs, fn_output_signature=tf.float32)


class RescaleTransform(tf.keras.layers.Layer):
    """Rescale a dense displacement [B, *S, 3] by ``zoom_factor``: resize the field (align corners) and
    multiply its values (zoom < 1: resize first; zoom >= 1: multiply first, as voxelmorph)."""

    def __init__(self, zoom_factor, interp_method="linear", **kwargs):
        _check_options(interp_method)
        super().__init__(**kwargs)
        self.zoom_factor, self.interp_method = zoom_factor, interp_method

    def get_config(self):
        config = super().get_config()
        config.update(zoom_factor=self.zoom_factor, interp_method=self.interp_method)
        return config

    def _resize(self, trf):
        return tf.map_fn(lambda v: resize(v, self.zoom_factor), trf, fn_output_signature=tf.float32)

    def call(self, inputs):
        trf = inputs
        if trf.shape.rank != 5:
            raise ValueError("RescaleTransform: only dense [B, X, Y, Z, 3] fields, got %s" % (trf.shape,))
        if self.zoom_factor < 1:
            return self._resize(trf) * self.zoom_factor
        return self._resize(trf * self.zoom_factor)


# ------------------------------------------------------------------ parameter / stream layers
class MeanStreamOld(tf.keras.layers.Layer):
    """Running mean of its input over the stream of calls (neurite MeanStream_old semantics).

    Weights, in this order: cap (scalar Variable, created before Layer.__init__ as upstream, so the
    order is [cap, mean, count] for set_weights / checkpoints), mean (input_shape[1:]), count ([1]).
    Every call updates the stream while the layer is ``trainable``, whatever the ``training`` flag:
    n = count + B, a = B / min(n, cap), mean = mean (1 - a) + (sum(x) / B) a, output
    min(1, n / cap) * mean (broadcast over the batch). A non-trainable layer returns
    min(1, count / cap) * mean without updating."""

    def __init__(self, cap=100, **kwargs):
        self.cap = tf.Variable(cap, dtype="float32", trainable=False)
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.mean = self.add_weight(name="mean", shape=input_shape[1:], initializer="zeros", trainable=False)
        self.count = self.add_weight(name="count", shape=[1], initializer="zeros", trainable=False)
        super().build(input_shape)

    def call(self, x):
        if self.trainable:
            this_sum = tf.reduce_sum(x, 0)
            this_bs = tf.cast(tf.shape(x)[0], tf.float32)
            new_count = self.count + this_bs
            alpha = this_bs / tf.minimum(new_count, self.cap)
            new_mean = self.mean * (1 - alpha) + (this_sum / this_bs) * alpha
            self.count.assign(new_count)
            self.mean.assign(new_mean)
            return tf.minimum(1.0, new_count / self.cap) * new_mean[None]
        return tf.minimum(1.0, self.count / self.cap) * self.mean[None]

    def compute_output_shape(self, input_shape):
        return input_shape


class LocalParamWithInput(tf.keras.layers.Layer):
    """A trainable tensor of ``shape`` repeated over the batch of its (otherwise ignored) input
    (Atlas-GAN gen_config 'voxelmorph' only; not used by the paper configuration)."""

    def __init__(self, shape, initializer="RandomNormal", mult=1.0, **kwargs):
        super().__init__(**kwargs)
        self.shape = tuple(shape)
        self.initializer = initializer
        self.biasmult = mult

    def build(self, input_shape):
        self.kernel = self.add_weight(name="kernel", shape=self.shape, initializer=self.initializer, trainable=True)
        super().build(input_shape)

    def call(self, x):
        xslice = tf.reshape(x, [tf.shape(x)[0], -1])[:, 0:1]
        b = xslice * tf.zeros((1,)) + tf.ones((1,))
        params = tf.reshape(self.kernel * self.biasmult, [-1])[None, ...]
        return tf.reshape(tf.matmul(b, params), [-1] + list(self.shape))

    def compute_output_shape(self, input_shape):
        return (input_shape[0],) + self.shape


# ------------------------------------------------------------------ losses
def _batch_mean(t):
    return tf.reduce_mean(tf.reshape(t, [tf.shape(t)[0], -1]), axis=-1)


class NCC(object):
    """Squared local normalised cross-correlation over a box window (default 9^3); ``loss`` = -ncc,
    one value per batch item. Window sums by a ones-filter conv3d (SAME padding)."""

    def __init__(self, win=None, eps=1e-5):
        self.win = win
        self.eps = eps

    def _moments(self, I, J):
        ndims = len(I.get_shape().as_list()) - 2
        if ndims != 3:
            raise ValueError("NCC: 3-D volumes [B, X, Y, Z, C] only, got %s" % (I.shape,))
        if self.win is None:
            self.win = [9] * ndims
        win = [int(w) for w in self.win]
        in_ch = J.get_shape().as_list()[-1]
        filt = tf.ones(win + [in_ch, 1])
        strides = [1] * (ndims + 2)

        def box(x):
            return tf.nn.conv3d(x, filt, strides, "SAME")

        I_sum, J_sum = box(I), box(J)
        I2_sum, J2_sum, IJ_sum = box(I * I), box(J * J), box(I * J)
        win_size = float(np.prod(win) * in_ch)
        u_I = I_sum / win_size
        u_J = J_sum / win_size
        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size
        return cross, I_var, J_var

    def ncc(self, I, J):
        cross, I_var, J_var = self._moments(I, J)
        return _batch_mean(cross * cross / (I_var * J_var + self.eps))

    def loss(self, y_true, y_pred):
        return -self.ncc(y_true, y_pred)


class NonSquareNCC(NCC):
    """Local NCC without squaring: cross / (sqrt(max(I_var + eps, 0)) sqrt(max(J_var + eps, 0)) + eps)
    (the square roots clamp at 0 like keras.backend.sqrt); default eps 1e-3. Not used in the paper."""

    def __init__(self, win=None, eps=1e-3):
        super().__init__(win=win, eps=eps)

    def ncc(self, I, J):
        cross, I_var, J_var = self._moments(I, J)
        I_std = tf.sqrt(tf.maximum(I_var + self.eps, 0.0))
        J_std = tf.sqrt(tf.maximum(J_var + self.eps, 0.0))
        return _batch_mean(cross / (I_std * J_std + self.eps))


class Grad(object):
    """Mean forward-difference penalty of a field [B, *S, C]: per spatial axis the l1 (|d|) or l2 (d^2)
    of the forward difference, averaged per batch item; the axis means are summed and divided by the
    number of axes, times ``loss_mult`` if set. ``loss(_, y_pred)`` -> one value per batch item."""

    def __init__(self, penalty="l1", loss_mult=None):
        self.penalty = penalty
        self.loss_mult = loss_mult

    @staticmethod
    def _diffs(y):
        ndims = len(y.get_shape().as_list()) - 2
        out = []
        for d in range(1, ndims + 1):
            hi = [slice(None)] * (ndims + 2)
            lo = [slice(None)] * (ndims + 2)
            hi[d] = slice(1, None)
            lo[d] = slice(None, -1)
            out.append(y[tuple(hi)] - y[tuple(lo)])
        return out

    def loss(self, _, y_pred):
        if self.penalty == "l1":
            dif = [tf.abs(f) for f in self._diffs(y_pred)]
        elif self.penalty == "l2":
            dif = [f * f for f in self._diffs(y_pred)]
        else:
            raise ValueError("penalty must be 'l1' or 'l2', got %r" % (self.penalty,))
        grad = tf.add_n([_batch_mean(f) for f in dif]) / len(dif)
        if self.loss_mult is not None:
            grad *= self.loss_mult
        return grad
