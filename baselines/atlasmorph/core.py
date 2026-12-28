"""AtlasMorph core (TensorFlow 2.10): device setup, the model, loss terms, the TF2 training step,
inference helpers and checkpoints. Imports TensorFlow at module level (TF-free code must not import it).

Model (plan D2, AtlasMorph-Uncond): the vendored VoxelMorph ``TemplateCreation`` (upstream layer names)
plus our label-map template.

    x = subject image [B, X, Y, Z, 1]
    atlas  = LocalParamWithInput 'atlas' [X, Y, Z, 1]           learned intensity template
    U-Net(concat[atlas, x]) -> 'vxm_dense_flow' SVF (full res, voxels) -> 'vxm_dense_flow_resize' (half
      res) -> scaling and squaring of v ('vxm_dense_flow_int') and -v ('vxm_dense_neg_flow',
      'vxm_dense_neg_flow_int'), 7 steps -> 'vxm_dense_diffflow' / 'vxm_dense_neg_diffflow' (full res)
      = pos_flow (subject grid, subject -> template) / neg_flow (template grid, template -> subject)
    y_source = SpatialTransformer(atlas, pos_flow)   template warped to the subject
    y_target = SpatialTransformer(x, neg_flow)       subject warped to the template
    mean_stream = MeanStream(neg_flow, cap)          running mean of the recent neg flows (centrality)
    label template (n_classes > 0): logits = TemplateParam 'seg_template' [1, X, Y, Z, C] (ONE shared
      volume), prob = softmax(logits), y_seg = SharedVolumeWarp(prob, pos_flow) [B, X, Y, Z, C] (each
      sample's interpolation recomputed in the backward pass instead of kept, tf.recompute_grad)

Losses (config.LossConfig, plan D3), from the training outputs [y_source, mean_stream, pos_flow (, y_seg)]:
image = MSE().loss(x, y_source) (scalar voxel mean) or the batch mean of NCC().loss; seg = voxel mean of
Keras' sparse categorical cross-entropy (y_seg vs train18 labels incl. background), computed from the
true-class probability (seg_ce; seg_ce_keras = the Keras call, kept as the reference); mean = MSE().loss(0,
mean_stream); grad = batch mean of Grad('l2', loss_mult=2).loss(pos_flow); total = sum of weight x term.

Training (plan D4): a tf.function step with a GradientTape over train_model(x, training=True), so the
MeanStream state updates inside the step (the paper's running average); Adam applies the gradients
only when the loss and every gradient are finite.
"""
import os
import platform
import sys

import numpy as np
import tensorflow as tf

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402  (numpy/scipy only)
from models import precision as MP  # noqa: E402
from baselines.atlasmorph import config as CFG  # noqa: E402
from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_losses as VL  # noqa: E402
from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_networks as VN  # noqa: E402
from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_utils as VU  # noqa: E402

KL = tf.keras.layers
LOGIT_EPS = 1e-3  # initial label-template logits = log(p + LOGIT_EPS)
INTEGRATION_LAYERS = ("vxm_dense_flow_resize", "vxm_dense_neg_flow", "vxm_dense_flow_int",
                      "vxm_dense_neg_flow_int", "vxm_dense_diffflow", "vxm_dense_neg_diffflow")

_DEVICE = {}


# ------------------------------------------------------------------ device
def setup_device(device, deterministic=False, threads=0):
    """The first TF calls of the process (as inference/predict.setup_device). Idempotent: the first
    call configures the process and later calls with the same device return at once (a different
    device raises RuntimeError). cpu: hide the GPUs inside TF (tf.config.set_visible_devices, never
    CUDA_VISIBLE_DEVICES), TF32 off, no memory growth; gpu: TF32 off with memory growth, or a fixed
    logical-device limit from env BGR_TF_GPU_LIMIT_MB (local tests). ``deterministic``:
    tf.config.experimental.enable_op_determinism(); ``threads`` > 0: intra/inter-op threads.
    Returns the visible device names."""
    if _DEVICE:
        if _DEVICE["device"] != device:
            raise RuntimeError("TF device already configured as %r; cannot switch to %r"
                               % (_DEVICE["device"], device))
        return list(_DEVICE["visible"])
    if device not in ("cpu", "gpu"):
        raise ValueError("device must be 'cpu' or 'gpu', got %r" % (device,))
    if threads and int(threads) > 0:
        tf.config.threading.set_intra_op_parallelism_threads(int(threads))
        tf.config.threading.set_inter_op_parallelism_threads(int(threads))
    limit = 0
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        MP.configure_tf_precision(tf32=False, memory_growth=False)
    else:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise RuntimeError("no GPU visible (use --device cpu)")
        limit = int(os.environ.get("BGR_TF_GPU_LIMIT_MB", "0") or 0)
        MP.configure_tf_precision(tf32=False, memory_growth=limit <= 0)
        if limit > 0:
            for g in gpus:
                tf.config.set_logical_device_configuration(
                    g, [tf.config.LogicalDeviceConfiguration(memory_limit=limit)])
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    visible = [d.name for d in tf.config.get_visible_devices()]
    _DEVICE.update(device=device, deterministic=bool(deterministic), threads=int(threads or 0),
                   gpu_limit_mb=limit or None, visible=visible)
    return list(visible)


def device_info():
    return dict(_DEVICE)


def is_oom(exc):
    if isinstance(exc, tf.errors.ResourceExhaustedError):
        return True
    s = str(exc).lower()
    return "out of memory" in s or "oom when allocating" in s


# ------------------------------------------------------------------ our layers (label-map template)
class TemplateParam(KL.Layer):
    """Learned per-voxel parameter volume of shape [1, *shape] (one shared volume, NOT broadcast to
    the batch). It is called on the model input only to place it in the functional graph; the input
    values are ignored."""

    def __init__(self, shape, initializer="zeros", **kwargs):
        super().__init__(**kwargs)
        self.vol_shape = tuple(int(s) for s in shape)
        self.initializer = initializer

    def build(self, input_shape):
        self.kernel = self.add_weight(name="kernel", shape=(1,) + self.vol_shape, initializer=self.initializer,
                                      trainable=True)
        super().build(input_shape)

    def call(self, x):
        return tf.identity(self.kernel)

    def compute_output_shape(self, input_shape):
        return (1,) + self.vol_shape

    def get_config(self):
        config = super().get_config().copy()
        config.update({"shape": self.vol_shape})
        return config


class SharedVolumeWarp(KL.Layer):
    """Warp ONE volume [1, X, Y, Z, C] by every displacement field of a batch [B, X, Y, Z, 3] ->
    [B, X, Y, Z, C], with the vendored vxm_utils.transform (linear, fill_value None = nearest
    extrapolation, i.e. SpatialTransformer's sampling). Numerically equal to SpatialTransformer on a
    broadcast copy of the volume, without materialising B copies of the C-channel volume.
    ``recompute`` True (default): each sample's warp is wrapped in tf.recompute_grad, so a gradient
    tape keeps only its inputs and the backward pass recomputes the interpolation, instead of keeping
    the 8 corner gathers [X, Y, Z, C] per sample from the forward pass; same values and gradients.
    False: the plain map_fn (the reference)."""

    def __init__(self, recompute=True, **kwargs):
        super().__init__(**kwargs)
        self.recompute = bool(recompute)

    def call(self, inputs):
        vol, flows = inputs
        v = vol[0]

        def warp(vv, f):
            return VU.transform(vv, f, interp_method="linear", fill_value=None)

        if self.recompute:
            warp = tf.recompute_grad(warp)
        return tf.map_fn(lambda f: warp(v, f), flows, fn_output_signature=vol.dtype)

    def get_config(self):
        config = super().get_config().copy()
        config.update({"recompute": self.recompute})
        return config

    def compute_output_shape(self, input_shape):
        vol_shape, flow_shape = input_shape
        return (flow_shape[0],) + tuple(flow_shape[1:-1]) + (vol_shape[-1],)


# ------------------------------------------------------------------ model
class AtlasMorphModel(object):
    """Vendored TemplateCreation (+ label template when n_classes > 0) and the functional models
    built on its layers:

    train_model:     x -> [y_source, mean_stream, pos_flow (, y_seg)]   (training outputs)
    infer_model:     x -> [pos_flow, neg_flow, y_target (, y_seg)]      (inference)
    val_model:       x -> [y_source, pos_flow, neg_flow (, y_seg)]      (validation)
    integrate_model: svf [B, X, Y, Z, 3] -> [pos_flow, neg_flow] through the network's own resize /
                     negate / integrate / rescale layers (INTEGRATION_LAYERS)
    """

    def __init__(self, shape, n_classes=CFG.N_CLASSES, mean_cap=CFG.MEAN_CAP):
        self.shape = tuple(int(s) for s in shape)
        if len(self.shape) != 3 or any(s % CFG.SHAPE_MULTIPLE for s in self.shape):
            raise ValueError("shape must be 3 sizes divisible by %d, got %s" % (CFG.SHAPE_MULTIPLE, self.shape))
        self.n_classes = int(n_classes)
        self.mean_cap = mean_cap
        self.tc = VN.TemplateCreation(self.shape, nb_unet_features=[list(CFG.ENC_NF), list(CFG.DEC_NF)],
                                      mean_cap=mean_cap, int_steps=CFG.INT_STEPS,
                                      int_resolution=CFG.INT_RESOLUTION)
        src = self.tc.inputs[0]
        y_source, y_target, mean_stream, pos_flow = self.tc.outputs
        neg_flow = self.tc.references.neg_flow
        train_out = [y_source, mean_stream, pos_flow]
        infer_out = [pos_flow, neg_flow, y_target]
        val_out = [y_source, pos_flow, neg_flow]
        self.seg_layer = None
        if self.n_classes > 0:
            self.seg_layer = TemplateParam(self.shape + (self.n_classes,), name="seg_template")
            prob = KL.Softmax(axis=-1, name="seg_template_prob")(self.seg_layer(src))
            y_seg = SharedVolumeWarp(name="seg_transformer")([prob, pos_flow])
            for lst in (train_out, infer_out, val_out):
                lst.append(y_seg)
        self.train_model = tf.keras.Model(src, train_out, name="atlasmorph_train")
        self.infer_model = tf.keras.Model(src, infer_out, name="atlasmorph_infer")
        self.val_model = tf.keras.Model(src, val_out, name="atlasmorph_val")
        svf = tf.keras.Input(shape=self.shape + (3,), name="svf_input")
        lay = dict((n, self.tc.get_layer(n)) for n in INTEGRATION_LAYERS)
        flow = lay["vxm_dense_flow_resize"](svf)
        neg = lay["vxm_dense_neg_flow"](flow)
        pos = lay["vxm_dense_flow_int"](flow)
        neg = lay["vxm_dense_neg_flow_int"](neg)
        pos = lay["vxm_dense_diffflow"](pos)
        neg = lay["vxm_dense_neg_diffflow"](neg)
        self.integrate_model = tf.keras.Model(svf, [pos, neg], name="atlasmorph_integrate")
        self._infer_fn = None
        self._val_fn = None

    # ---- templates
    @property
    def atlas_layer(self):
        return self.tc.references.atlas_layer

    @property
    def mean_stream_layer(self):
        return self.tc.get_layer("mean_stream")

    def set_templates(self, img, prob=None):
        """Intensity template [X, Y, Z] and (with a label template) class probabilities
        [X, Y, Z, C] -> logits log(prob + LOGIT_EPS)."""
        a = np.asarray(img, np.float32).reshape(self.shape + (1,))
        self.atlas_layer.set_weights([a])
        if prob is not None:
            if self.seg_layer is None:
                raise ValueError("this model has no label template (n_classes 0)")
            p = np.asarray(prob, np.float32).reshape(self.shape + (self.n_classes,))
            self.seg_layer.kernel.assign(np.log(p + LOGIT_EPS)[None])

    def template(self):
        """Learned intensity template [X, Y, Z] float32."""
        return np.asarray(self.atlas_layer.get_weights()[0], np.float32)[..., 0]

    def seg_prob(self):
        """Learned label template probabilities [X, Y, Z, C] float32 (None without a label template)."""
        if self.seg_layer is None:
            return None
        return tf.nn.softmax(self.seg_layer.kernel, axis=-1).numpy()[0].astype(np.float32)

    # ---- compiled forward passes (inference mode)
    def infer_fn(self, x):
        if self._infer_fn is None:
            self._infer_fn = tf.function(lambda t: self.infer_model(t, training=False))
        return self._infer_fn(x)

    def val_fn(self, x):
        if self._val_fn is None:
            self._val_fn = tf.function(lambda t: self.val_model(t, training=False))
        return self._val_fn(x)


# ------------------------------------------------------------------ losses
def seg_ce_keras(labels, y_seg):
    """Reference form of the label term (the original code; seg_ce is used for training): voxel mean
    of Keras' sparse categorical cross-entropy from probabilities (clipped to [1e-7, 1 - 1e-7],
    background included). It keeps three float32 tensors of the full [B, X, Y, Z, C] size until the
    backward pass (the two clip_by_value outputs and the fused cross-entropy's backprop, which reuses
    the buffer of the log). labels [B, X, Y, Z] int, y_seg [B, X, Y, Z, C]."""
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(tf.cast(labels, tf.int32), y_seg))


def seg_ce(labels, y_seg):
    """Voxel mean of Keras' sparse categorical cross-entropy from probabilities (seg_ce_keras), computed
    from the true-class probability. Keras clips the probabilities, q = clip(y_seg, eps, 1 - eps) with
    eps = tf.keras.backend.epsilon() (1e-7), and takes the softmax cross-entropy of log q, which
    renormalises the clipped probabilities:

        loss = mean over voxels of  log S - log q_y,    S = sum_c q_c,   y = true class (background incl.)

    Same value and gradient as seg_ce_keras up to float32 rounding. The gradient is the one TF derives
    for the Keras form, written out (custom gradient): d loss / d y_c = (m_c / S - [c = y] m_y / q_y) / n,
    m_c = 1 where eps <= y_c <= 1 - eps (where clip_by_value passes the gradient), n = number of voxels.
    The backward keeps y_seg (alive anyway as the warp output) and four [B, X, Y, Z] tensors; the forward
    has one transient full-size tensor (the clipped probabilities, summed at once) and the backward
    builds the gradient (one full-size tensor) from boolean masks. labels [B, X, Y, Z] int in [0, C)
    (not range-checked on GPU; data.load_labels checks them), y_seg [B, X, Y, Z, C]. The labels are
    int64 inside: TF's GPU kernels of int32 Equal / Mul / Add run in host memory (on the CPU)."""
    return _true_class_ce(y_seg, tf.cast(labels, tf.int64))


@tf.custom_gradient
def _true_class_ce(y_seg, labels):
    eps = tf.constant(tf.keras.backend.epsilon(), y_seg.dtype)  # as Keras: _constant_to_tensor(epsilon(), dtype)
    hi = 1 - eps                                                 # as Keras: 1 - epsilon_
    q_sum = tf.reduce_sum(tf.clip_by_value(y_seg, eps, hi), axis=-1)
    n_cls = tf.shape(y_seg, out_type=tf.int64)[-1]
    flat = tf.range(tf.size(labels, out_type=tf.int64), dtype=tf.int64) * n_cls + tf.reshape(labels, [-1])
    y_true = tf.reshape(tf.gather(tf.reshape(y_seg, [-1]), flat), tf.shape(labels))
    q_true = tf.clip_by_value(y_true, eps, hi)
    loss = tf.reduce_mean(tf.math.log(q_sum) - tf.math.log(q_true))

    def grad(upstream):
        g = upstream / tf.cast(tf.size(labels), y_seg.dtype)
        zero = tf.zeros([], y_seg.dtype)
        other = g / q_sum
        d_seg = tf.where(tf.logical_and(y_seg >= eps, y_seg <= hi), other[..., None], zero)
        d_true = tf.where(tf.logical_and(y_true >= eps, y_true <= hi), other - g / q_true, zero)
        is_true = tf.equal(labels[..., None], tf.range(n_cls, dtype=tf.int64))
        return tf.where(is_true, d_true[..., None], d_seg), None

    return loss, grad


def loss_terms(outputs, imgs, labels, cfg):
    """Loss terms of training outputs [y_source, mean_stream, pos_flow (, y_seg)] (plan D3). Returns a
    dict of scalar tensors image, mean, grad, (seg,) total; seg is computed when the outputs have a
    label template and cfg.seg_weight > 0."""
    y_source, mean_stream, pos_flow = outputs[0], outputs[1], outputs[2]
    if cfg.image_loss == "mse":
        image = VL.MSE().loss(imgs, y_source)
    else:
        image = tf.reduce_mean(VL.NCC().loss(imgs, y_source))
    mean = VL.MSE().loss(0.0, mean_stream)
    grad = tf.reduce_mean(VL.Grad("l2", loss_mult=2).loss(None, pos_flow))
    terms = {"image": image, "mean": mean, "grad": grad}
    total = cfg.image_weight * image + cfg.mean_weight * mean + cfg.grad_weight * grad
    if cfg.seg_weight > 0:
        if len(outputs) < 4 or labels is None:
            raise ValueError("seg_weight > 0 needs a label template (y_seg) and labels")
        terms["seg"] = seg_ce(labels, outputs[3])
        total = total + cfg.seg_weight * terms["seg"]
    terms["total"] = total
    return terms


# ------------------------------------------------------------------ optimizer / train step
def ensure_optimizer_slots(opt, variables):
    """Create the Adam slots / iteration counter / hyperparameters now (before a checkpoint restore
    or the first traced step)."""
    if hasattr(opt, "_create_all_weights"):  # Keras OptimizerV2 (the tf.keras.optimizers.Adam of TF 2.10)
        opt._create_all_weights(list(variables))
    elif hasattr(opt, "build"):  # the newer Keras optimizer
        opt.build(list(variables))


def make_train_step(model, opt, cfg):
    """tf.function (imgs [B, X, Y, Z, 1] float32, labels [B, X, Y, Z] uint8 or None) ->
    (terms dict, finite bool). Computes the loss and the gradients of every trainable variable of
    train_model under training=True and applies them with Adam only when the loss and all gradients
    are finite (tf.cond); otherwise nothing is updated except the MeanStream state of the forward."""
    tm = model.train_model
    variables = list(tm.trainable_variables)
    ensure_optimizer_slots(opt, variables)
    use_labels = model.n_classes > 0 and cfg.seg_weight > 0

    @tf.function
    def step(imgs, labels):
        with tf.GradientTape() as tape:
            outputs = tm(imgs, training=True)
            terms = loss_terms(outputs, imgs, labels if use_labels else None, cfg)
        grads = tape.gradient(terms["total"], variables)
        pairs = [(g, v) for g, v in zip(grads, variables) if g is not None]
        flags = [tf.reduce_all(tf.math.is_finite(terms["total"]))]
        flags += [tf.reduce_all(tf.math.is_finite(g)) for g, _ in pairs]
        finite = tf.reduce_all(tf.stack(flags))

        def apply():
            opt.apply_gradients(pairs)
            return tf.constant(True)

        tf.cond(finite, apply, lambda: tf.constant(False))
        return terms, finite

    return step


# ------------------------------------------------------------------ inference helpers
def _batch1(img, shape):
    return tf.constant(np.asarray(img, np.float32).reshape((1,) + tuple(shape) + (1,)))


def infer(model, img):
    """One image [X, Y, Z] -> dict(pos [X, Y, Z, 3], neg [X, Y, Z, 3] (voxels), moved [X, Y, Z]
    (= y_target, VoxelMorph's own warp of the image into template space), seg_prob [X, Y, Z, C] or
    None (the label template warped to the image)), numpy float32."""
    out = model.infer_fn(_batch1(img, model.shape))
    return {"pos": out[0].numpy()[0], "neg": out[1].numpy()[0], "moved": out[2].numpy()[0, ..., 0],
            "seg_prob": out[3].numpy()[0] if len(out) > 3 else None}


def val_forward(model, img):
    """One image [X, Y, Z] -> dict(y_source [X, Y, Z], pos, neg [X, Y, Z, 3], seg_prob or None)."""
    out = model.val_fn(_batch1(img, model.shape))
    return {"y_source": out[0].numpy()[0, ..., 0], "pos": out[1].numpy()[0], "neg": out[2].numpy()[0],
            "seg_prob": out[3].numpy()[0] if len(out) > 3 else None}


def fold_pct(fwd_vox):
    """% of template-grid voxels with det(Jacobian) <= 0 of the canonical fwd field (= neg_flow)."""
    return 100.0 * float(np.mean(F.jacobian_det(np.asarray(fwd_vox, np.float32)) <= 0))


# ------------------------------------------------------------------ checkpoints
def make_checkpoint(model, opt, iteration):
    """tf.train.Checkpoint of the training model (all weights incl. both templates and the MeanStream
    mean / count), the optimizer and the int64 iteration variable."""
    return tf.train.Checkpoint(model=model.train_model, optimizer=opt, iteration=iteration)


def checkpoint_manager(ckpt, run_dir):
    """CheckpointManager(<run>/ckpt, max_to_keep=1); save(checkpoint_number=iteration) -> ckpt-<iteration>."""
    return tf.train.CheckpointManager(ckpt, os.path.join(run_dir, "ckpt"), max_to_keep=1, checkpoint_name="ckpt")


def latest_checkpoint(path):
    """Checkpoint prefix: ``path`` itself when it is a prefix (has .index), else the latest in the
    directory ``path`` (None when there is none)."""
    if path and os.path.isfile(path + ".index"):
        return path
    if path and os.path.isdir(path):
        return tf.train.latest_checkpoint(path)
    return None


def restore(ckpt, prefix, expect_partial=False):
    status = ckpt.restore(prefix)
    if expect_partial:
        status.expect_partial()
    else:
        status.assert_existing_objects_matched()
    return status


# ------------------------------------------------------------------ memory / versions
def gpu_reset():
    if not tf.config.list_logical_devices("GPU"):
        return False
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
        return True
    except (ValueError, RuntimeError):
        return False


def gpu_peak_mib():
    """TF peak GPU memory of GPU:0 in MiB (None on CPU)."""
    if not tf.config.list_logical_devices("GPU"):
        return None
    try:
        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2.0 ** 20
    except (ValueError, RuntimeError):
        return None


def versions():
    import nibabel
    import scipy
    v = {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__,
         "scipy": scipy.__version__, "nibabel": nibabel.__version__,
         "tf32": bool(tf.config.experimental.tensor_float_32_execution_enabled()), "device": dict(_DEVICE)}
    try:
        bi = tf.sysconfig.get_build_info()
        v.update(cuda=bi.get("cuda_version"), cudnn=bi.get("cudnn_version"))
    except Exception:  # noqa: BLE001  (CPU-only builds)
        pass
    try:
        gpus = tf.config.get_visible_devices("GPU")
        if gpus:
            v["gpu_name"] = tf.config.experimental.get_device_details(gpus[0]).get("device_name")
    except Exception:  # noqa: BLE001
        pass
    return v
