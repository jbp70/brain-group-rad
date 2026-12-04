#!/usr/bin/env python
"""Local GPU memory of the learned-template deform step (lt-memfix step 1, "measure first").

Not part of unittest discovery. One configuration per process (the allocator keeps memory
across configurations, see measure_level_memory.py --isolate), e.g. in WSL tf_gpu:

    python tests/gpu/measure_template_memory.py --level 2 --widths narrow --config v2 \
        --mode trainer --profile true --out .agents/tmp/ltmem/l2_narrow.json

What runs: the level-`--level` cascade deform step of the learned-template arms on synthetic data
(`fd.synthetic_deform_group`, 19 one-hot channels), with the level-1 recipe knobs of
slurm/r_level1.sh: AMP (mixed_float16 + LossScaleOptimizer), deform decoder float32_fine,
gradient checkpointing full, lean sampler, lean losses, split group conv, pair recompute,
min pairs n (4 pairs at N 4), max pairs 64, Dice 1/1 + LNCC 1/1 + smoothness 15, group config B,
BN statistics frozen, --train-parts deform (deform decoder [+ head] trained), --task-grad-norm 12.
Level 2 has a random float32 level-4 `FrozenStage` (the trainable tape is the same as level 1's:
the frozen chain only changes how U / U_inv are produced outside the tape); level 4 has none.

Configs (template part only; v0 = no template = the reference):
  v0           no template terms
  v1           forward LNCC with A_J, no head (lambda_fwd_ncc 1)
  v2           H1 head float32 C16 + anchor 0.1
  v2_fp16      v2, head float16
  v2_c8        v2, head 8 channels
  v2_fdice     v2 + forward Dice 1
  v2_nojacgrad v2, --template-jacobian-grad false

Modes:
  trainer  the production `Trainer.train_step` (runtime/run.py) with --backward single (the
           single tape of 311bc8c, the step-1 numbers) or split (the lt-memfix default)
  single   prototype of the same single-tape step (sanity: should match 'trainer')
  two      prototype of the two-pass backward (pass 1 = deform losses, pass 2 = recomputed decoder
           forward + composition + forward-template terms; pass 2 starts after every pass-1
           gradient exists, by control dependency); gradients summed before one apply
  pass1    prototype pass 1 only (existing losses; should match v0)
  pass2    prototype pass 2 only (template loss only, incl. the decoder forward / backward)
  split    prototype of the split variant: ONE model forward (tape over the model and the cascade
           composition), the existing losses' backward to the fields (u, u_inv) only, then (control
           dependency on those field gradients) the template loss's backward to the fields and the
           head, then ONE decoder backward with the summed field gradients (output_gradients)
  gradcheck / gradcheck_split  float32 (no AMP): gradients of 'single' vs 'two' / 'split' at the
           same weights (no apply; SVF head and template head output conv set to small random
           values so the decoder gradients are not all zero); max relative error per variable and
           the global relative error

Peak = `tf.config.experimental.get_memory_info('GPU:0')['peak']` over --steps measured steps
after --warmup steps (reset in between); resident = 'current' after the warm-up (weights, slots,
batch, frozen stage). With --profile true one more step runs under `tf.profiler` (host tracer
level 3); the xplane MemoryAllocation / MemoryDeallocation events of the GPU BFC allocator are
replayed to get the live tensors at the in-step peak and, at the moments the backward of the
pair-recompute chain allocates, the live bytes per component (op-name classes, `CLASSES`).

JSON (--out, merged by key level/widths/config/mode): peak_mb, resident_mb, warmup_peak_mb,
step_ms, n_pairs, voxels, profile {peak_bytes, live_by_class, top live tensors, during pair
backward: max per class}.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from models.precision import configure_tf_precision  # noqa: E402

MB = float(2 ** 20)
CONFIGS = ("v0", "v1", "v2", "v2_fp16", "v2_c8", "v2_fdice", "v2_nojacgrad")
MODES = ("trainer", "single", "two", "split", "pass1", "pass2", "gradcheck", "gradcheck_split")
D12HS = dict(filters=(16, 64, 128, 192, 256, 384), decoder_widths=(128, 96, 64, 16, 8))
# Op-name classes of the live-tensor table, first match wins (substring of the tf_op stat).
CLASSES = (
    ("tpl_bwd", ("gradient_tape/learned_template", "learned_template/gradients", "gradients/learned_template")),
    ("tpl_fwd", ("learned_template",)),
    ("pair_bwd", ("gradient_tape/pair_recompute", "pair_recompute/gradients", "gradients/pair_recompute")),
    ("pair_fwd", ("pair_recompute",)),
    ("decoder_bwd", ("gradient_tape/deform_decoder", "gradient_tape/group_reg", "gradient_tape/model")),
    ("decoder_fwd", ("deform_decoder",)),
    ("other_bwd", ("gradient_tape", "gradients")),
)


def install_scopes():
    """Name-scope patches for the profile attribution (op names only; no numerical / memory
    change): (1) `tf.recompute_grad` = a copy of TF 2.10's implementation whose backward
    recomputation runs under the absolute scope 'rgbwd/<forward scope>/' (TF's own leaves those
    ops unscoped at the root, where they cannot be told apart); (2) `runtime.losses.deform_loss`
    under the scope 'deform_loss' (the existing losses; `Trainer` calls it via the module)."""
    from tensorflow.python.eager import backprop
    from tensorflow.python.eager import context
    from tensorflow.python.eager import tape as tape_lib
    from tensorflow.python.framework import dtypes
    from tensorflow.python.framework import ops
    from tensorflow.python.ops import array_ops
    from tensorflow.python.ops import gen_array_ops
    from tensorflow.python.ops import math_ops
    from tensorflow.python.ops import variable_scope
    from tensorflow.python.ops.custom_gradient import custom_gradient
    from tensorflow.python.ops.unconnected_gradients import UnconnectedGradients
    from tensorflow.python.util import nest
    from tensorflow.python.util import tf_decorator
    from runtime import losses

    def recompute_grad(f):
        @custom_gradient
        def inner(*args, **kwargs):
            current_var_scope = variable_scope.get_variable_scope()
            fwd_scope = ops.get_name_scope() or "root"
            with tape_lib.stop_recording():
                result = f(*args, **kwargs)

            def grad_wrapper(*wrapper_args, variables=None):
                @custom_gradient
                def inner_recompute_grad(*dresult):
                    with ops.name_scope("rgbwd/%s/" % fwd_scope):
                        with backprop.GradientTape() as t:
                            id_args = nest.map_structure(gen_array_ops.identity, args)
                            if not context.executing_eagerly():
                                elem = math_ops.reduce_max(array_ops.reshape(dresult[0], [-1])[:1])
                                elem_bool = math_ops.cast(elem, dtypes.bool)
                                dresult_dep = array_ops.where_v2(elem_bool == elem_bool, 0., float("nan"))
                                id_args = nest.map_structure(lambda x: x + math_ops.cast(dresult_dep, x.dtype),
                                                             id_args)
                            t.watch(id_args)
                            if variables is not None:
                                t.watch(variables)
                            with variable_scope.variable_scope(current_var_scope):
                                recomputed_result = f(*id_args, **kwargs)
                        kw_vars = list(variables) if variables is not None else []
                        grads = t.gradient(recomputed_result, list(id_args) + kw_vars, output_gradients=dresult,
                                           unconnected_gradients=UnconnectedGradients.ZERO)

                    def transpose(*t_args, **t_kwargs):
                        raise NotImplementedError("recompute_grad transpose")
                    return (grads[:len(id_args)], grads[len(id_args):]), transpose
                return inner_recompute_grad(*wrapper_args)
            return result, grad_wrapper
        return tf_decorator.make_decorator(f, inner)

    tf.recompute_grad = recompute_grad
    orig = losses.deform_loss

    def deform_loss(*a, **k):
        with tf.name_scope("deform_loss"):
            return orig(*a, **k)
    losses.deform_loss = deform_loss


def configure_gpu(limit_mb):
    if limit_mb and limit_mb > 0:
        configure_tf_precision(tf32=False, memory_growth=False)
        gpus = tf.config.list_physical_devices("GPU")
        tf.config.set_visible_devices(gpus[:1], "GPU")      # one GPU (the local box has two)
        for gpu in gpus[:1]:
            tf.config.set_logical_device_configuration(
                gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=int(limit_mb))])
    else:
        configure_tf_precision(tf32=False, memory_growth=True)


def peak_mb():
    return tf.config.experimental.get_memory_info("GPU:0")["peak"] / MB


def current_mb():
    return tf.config.experimental.get_memory_info("GPU:0")["current"] / MB


def template_cfg(config):
    from models.template_config import TemplateConfig, TemplateHeadConfig
    if config == "v0":
        return None
    if config == "v1":
        return TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")
    hc = {"v2_fp16": dict(dtype="float16"), "v2_c8": dict(channels=8)}.get(config, {})
    kw = {"v2_fdice": dict(lambda_fwd_dice=1.0), "v2_nojacgrad": dict(jacobian_grad=False)}.get(config, {})
    return TemplateConfig(head="h1", head_config=TemplateHeadConfig(**hc), lambda_fwd_ncc=1.0, lambda_anchor=0.1,
                          train_parts="deform", **kw)


def model_config(widths):
    from models.config import ModelConfig
    from tests.runtime_helpers import NARROW, TINY
    kw = dict(deform_decoder=True, dropout=0.0, group_config="B")
    if widths == "narrow":
        kw.update(NARROW)
    elif widths == "tiny":
        kw.update(TINY)
        kw["dropout"] = 0.0
    elif widths == "d12hs":
        kw.update(D12HS)
    else:
        raise ValueError("widths must be narrow | tiny | d12hs, got %r" % widths)
    kw["group_config"] = "B"
    return ModelConfig(**kw)


def build(level, widths, config, n, amp, seed=0, backward="single"):
    """(trainer, batch tuple, group) of one configuration."""
    from data_loading import params as P
    from models import cascade as CS
    from models import transforms as tfm
    from models.group_net import GroupRegLevelModel
    from models.template_head import TemplateHead
    from runtime import fixed_data as fd
    from runtime import optimizers as O
    from runtime.run import Trainer, TrainConfig
    from runtime.schedulers import ScheduleConfig

    group = fd.synthetic_deform_group(level, n, seed=seed)
    shape = tuple(P.LEVEL_SHAPE[level])
    mask = np.asarray(group["base_labels"]).reshape(shape) > 0
    S = tfm.brain_second_moment(mask, P.LEVEL_SPACING[level])
    cfg_m = model_config(widths)
    frozen = None
    if level != 4:
        with CS._float32_policy():
            m4 = GroupRegLevelModel(CS.FROZEN_LEVEL, cfg_m, gradient_checkpointing="none").build_model(2)
        frozen = CS.FrozenStage(m4)
    if amp:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    model = GroupRegLevelModel(level, cfg_m, gradient_checkpointing="full", lean_sampler=True,
                               split_group_conv=True, deform_decoder_dtype="float32_fine").build_model(2)
    model.set_bn_stats_frozen(True)
    tcfg = template_cfg(config)
    head = TemplateHead(tcfg.head_config) if tcfg is not None and tcfg.head == "h1" else None
    cfg = TrainConfig(level=level, group_size=n, deform_group_size=n, steps=1000, val_every=0, log_every=1,
                      task_ratio={"deform": 1.0}, seed=seed, amp=bool(amp), lambda_pdice=1.0, lambda_dice_tmpl=1.0,
                      lambda_ncc_tmpl=1.0, lambda_ncc_pair=1.0, lambda_smooth=15.0, p_pdice=0.1, min_pairs="n",
                      max_pairs=64, pair_recompute=True, lean_sampler=True, lean_losses=True, task_grad_norm=12.0,
                      train_parts="deform", template=tcfg, template_backward=backward,
                      schedule=ScheduleConfig("constant", base_lr=1e-4, total_steps=1000, warmup_steps=0))
    opt = O.make_optimizer("adam", lr=1e-4, amp=bool(amp))
    tr = Trainer(model, opt, {"deform": fd.FixedGroupSource(group["batch"])}, S, cfg, cascade=frozen,
                 template_head=head)
    batch = tuple(tf.constant(x) for x in group["batch"])
    return tr, batch, group


# ---------------------------------------------------------------------------- prototype steps
def make_proto(tr, mode):
    """tf.function(images, labels) -> dict of the prototype step (module docstring, modes)."""
    from models import cascade as CS
    from models import diffeo
    from runtime import losses
    from runtime import template as TPL
    from runtime.run import DEFORM, num_pairs_static

    model, opt, cfg = tr.model, tr.optimizer, tr.cfg
    amp = bool(cfg.amp) and not mode.startswith("gradcheck")
    tcfg, head = tr.template_cfg, tr.template_head
    tpl_on = tcfg is not None
    fdice = tpl_on and tcfg.lambda_fwd_dice > 0
    ncc_kw = dict(lambda_dice_tmpl=float(cfg.lambda_dice_tmpl), lambda_ncc_tmpl=float(cfg.lambda_ncc_tmpl),
                  lambda_ncc_pair=float(cfg.lambda_ncc_pair), ncc_window=tr.ncc_window, lean_sampler=True,
                  lean_losses=True, pair_recompute=True,
                  n_pairs=num_pairs_static(tr._group_size(DEFORM), cfg.p_pdice, cfg.min_pairs, int(cfg.max_pairs)))
    lam_p, lam_s, order = float(cfg.lambda_pdice), float(cfg.lambda_smooth), int(cfg.smooth_order)
    tvars = list(tr._train_vars)
    cascade = tr.cascade

    def scale(x):
        return opt.get_scaled_loss(x) if amp else x

    def forward(x_in, U, U_inv):
        out = model(x_in, task=DEFORM, training=True)
        if cascade is not None:
            u, u_inv = diffeo.compose_cascade(U, U_inv, out["u"], out["u_inv"], lean=True)
            out = dict(out, u=u, u_inv=u_inv, u_res=out["u"])
        return out

    def tpl_loss(out, batch, warped_img, warped_onehot):
        with tf.name_scope(TPL.NAME_SCOPE):
            t = TPL.forward_terms(out["u"], out["u_inv"], warped_img, batch["images"], batch["labels"], head, tcfg,
                                  tr.ncc_window, warped_onehot=warped_onehot,
                                  onehot=batch["onehot"] if fdice else None, grad_fields=True)
            extra = [tf.constant(tcfg.lambda_fwd_ncc, tf.float32) * t["fwd_ncc_loss"]]
            if fdice:
                extra.append(tf.constant(tcfg.lambda_fwd_dice, tf.float32) * t["fwd_dice_loss"])
            if head is not None and tcfg.lambda_anchor > 0:
                extra.append(tf.constant(tcfg.lambda_anchor, tf.float32) * t["anchor"])
            return tf.add_n(extra)

    def tape_cm():
        return tf.GradientTape(watch_accessed_variables=False)

    def body(images, labels):
        batch = tr._pp_call(DEFORM, [images, labels])
        x = batch["images"]
        U = U_inv = None
        x_in = x
        if cascade is not None:
            prev = cascade.deform(x)
            U, U_inv = prev["U"], prev["U_inv"]
            x_in = CS.prewarp_deform(x, U)

        def single():
            kw = dict(ncc_kw, return_warped=tpl_on, return_warped_onehot=fdice)
            with tape_cm() as tape:
                tape.watch(tvars)
                out = forward(x_in, U, U_inv)
                terms = losses.deform_loss(out, batch, lam_p, lam_s, order, **kw)
                loss = terms["loss"]
                if tpl_on:
                    loss = loss + tpl_loss(out, batch, terms.pop("_warped_img"), terms.pop("_warped_onehot", None))
                scaled = scale(loss)
            return tape.gradient(scaled, tvars), loss

        def pass1():
            with tape_cm() as tape:
                tape.watch(tvars)
                out = forward(x_in, U, U_inv)
                terms = losses.deform_loss(out, batch, lam_p, lam_s, order, **ncc_kw)
                scaled = scale(terms["loss"])
            return tape.gradient(scaled, tvars), terms["loss"]

        def pass2(deps):
            with tf.control_dependencies(deps):
                x2 = tf.identity(x_in)
                U2 = None if U is None else tf.identity(U)
                Ui2 = None if U_inv is None else tf.identity(U_inv)
            with tape_cm() as tape:
                tape.watch(tvars)
                out = forward(x2, U2, Ui2)
                u = tf.cast(out["u"], tf.float32)
                img = tf.cast(batch["images"], tf.float32)
                W = diffeo.warp(img, u, lean=True, lean_images_grad=False)
                woh = None
                if fdice:
                    woh = diffeo.warp(tf.cast(batch["onehot"], tf.float32), u, lean=True, lean_images_grad=False)
                loss = tpl_loss(out, batch, W, woh)
                scaled = scale(loss)
            return tape.gradient(scaled, tvars), loss

        def split():
            # One model forward (tape tm), the existing losses' backward to the fields (u, u_inv),
            # then (control dependency on those field gradients) the template loss's backward to
            # the fields and the head, then ONE decoder backward with the summed field gradients.
            # dL/dtheta = (du/dtheta)^T (g1_u + g2_u) + (du_inv/dtheta)^T (g1_ui + g2_ui).
            with tape_cm() as tm:
                tm.watch(tvars)
                out = forward(x_in, U, U_inv)
            u, ui = out["u"], out["u_inv"]
            with tape_cm() as t1:
                t1.watch([u, ui])
                terms = losses.deform_loss(dict(out, u=u, u_inv=ui), batch, lam_p, lam_s, order, **ncc_kw)
                s1 = scale(terms["loss"])
            g1u, g1ui = t1.gradient(s1, [u, ui])
            with tf.control_dependencies([g1u, g1ui]):
                u2, ui2 = tf.identity(u), tf.identity(ui)
                b2 = dict(batch, images=tf.identity(batch["images"]), labels=tf.identity(batch["labels"]))
                if fdice:
                    b2["onehot"] = tf.identity(batch["onehot"])
            hvars = [] if head is None else list(head.trainable_variables)
            with tape_cm() as t2:
                t2.watch([u2, ui2] + hvars)
                img = tf.cast(b2["images"], tf.float32)
                W = diffeo.warp(img, tf.cast(u2, tf.float32), lean=True, lean_images_grad=False)
                woh = None
                if fdice:
                    woh = diffeo.warp(tf.cast(b2["onehot"], tf.float32), tf.cast(u2, tf.float32), lean=True,
                                      lean_images_grad=False)
                l2 = tpl_loss(dict(out, u=u2, u_inv=ui2), b2, W, woh)
                s2 = scale(l2)
            g2 = t2.gradient(s2, [u2, ui2] + hvars)
            gdec = tm.gradient([u, ui], tvars, output_gradients=[g1u + g2[0], g1ui + g2[1]])
            hgrad = {v.ref(): g for v, g in zip(hvars, g2[2:])}
            grads = [hgrad.get(v.ref(), g) if g is None else g for v, g in zip(tvars, gdec)]
            return grads, terms["loss"] + l2

        if mode in ("trainer", "single"):
            grads, loss = single()
        elif mode == "pass1":
            grads, loss = pass1()
        elif mode == "pass2":
            grads, loss = pass2([])
        elif mode in ("split", "gradcheck_split"):
            grads, loss = split()
            if mode == "gradcheck_split":
                gs, ls = single()
                return {"loss_two": loss, "loss_single": ls, "g_two": [g for g in grads],
                        "g_single": [g for g in gs]}
        else:                                     # two / gradcheck
            g1, l1 = pass1()
            deps = [g for g in g1 if g is not None]
            g2, l2 = pass2(deps)
            grads = []
            for a, b in zip(g1, g2):
                grads.append(a if b is None else (b if a is None else a + b))
            loss = l1 + l2
            if mode == "gradcheck":
                gs, ls = single()
                return {"loss_two": loss, "loss_single": ls, "g_two": [g for g in grads],
                        "g_single": [g for g in gs]}
        pairs = [(g, v) for g, v in zip(grads, tvars) if g is not None]
        gs = [g for g, _ in pairs]
        if amp:
            gs = opt.get_unscaled_gradients(gs)
        gnorm = tf.linalg.global_norm(gs)
        gs = [g * (12.0 / tf.maximum(gnorm, 1e-12)) for g in gs]
        opt.apply_gradients(zip(gs, [v for _, v in pairs]))
        return {"loss": loss, "grad_norm": gnorm}

    return tf.function(body)


# ---------------------------------------------------------------------------- profile replay
def _stats(ev, sm):
    st = {}
    for s in ev.stats:
        key = sm[s.metadata_id].name
        kind = s.WhichOneof("value")
        if kind is None:
            continue
        v = getattr(s, kind)
        if kind == "ref_value":
            v = sm[v].name
        elif kind == "bytes_value":
            v = v.decode("utf-8", "replace")
        st[key] = v
    return st


def classify(op):
    op = str(op or "")
    for name, keys in CLASSES:
        if any(k in op for k in keys):
            return name
    return "other_fwd" if op else "unknown"


def memory_events(logdir):
    from tensorflow.core.profiler.protobuf import xplane_pb2
    files = glob.glob(os.path.join(logdir, "plugins", "profile", "*", "*.xplane.pb"))
    if not files:
        raise RuntimeError("no xplane.pb under %s" % logdir)
    xs = xplane_pb2.XSpace()
    with open(sorted(files)[-1], "rb") as f:
        xs.ParseFromString(f.read())
    events = []
    for plane in xs.planes:
        em, sm = plane.event_metadata, plane.stat_metadata
        for line in plane.lines:
            for ev in line.events:
                name = em[ev.metadata_id].name
                if name not in ("MemoryAllocation", "MemoryDeallocation"):
                    continue
                st = _stats(ev, sm)
                if "GPU" not in str(st.get("allocator_name", "")).upper():
                    continue
                events.append((line.timestamp_ns * 1000 + ev.offset_ps, name == "MemoryAllocation", st))
    events.sort(key=lambda e: e[0])
    return events


DTYPES = {1: "f32", 19: "f16", 3: "i32", 4: "u8", 9: "i64", 10: "bool", 0: "?"}
PAIR_BWD = "rgbwd/deform_loss/pair_recompute"   # pair-chain backward recomputation (install_scopes)


def group_of(op):
    """Finer component of an op name: 'B:' (backward, gradient_tape/...) or 'F:' + the first name
    component (+ the second for learned_template / pair_recompute)."""
    op = str(op or "")
    if not op:
        return "unknown"
    tag = "F:"
    for pre, t in (("gradient_tape/", "B:"), ("rgbwd/", "R:")):
        if op.startswith(pre):
            tag, op = t, op[len(pre):]
            break
    parts = [p for p in op.split("/") if p not in ("rgbwd", "gradient_tape")]
    if len(parts) < 2:                 # an op at the root scope (no scope component)
        return tag + "root"
    key = parts[0]
    if key == "group_reg_level_model":
        key = "model/" + parts[1] if len(parts) > 2 and parts[1] in ("encoder", "deform_decoder", "linear_decoder") \
            else "model"
    elif key == "deform_loss" and len(parts) > 2 and parts[1] == "pair_recompute":
        key = "pair_recompute"
    key = key.split("-")[0]
    if key.startswith("ArithmeticOptimizer") or key.startswith("LayoutOptimizer"):
        key = "grappler"
    return tag + key


def _row(r):
    return {"mb": r[0] / MB, "op": r[1], "shape": r[2], "dtype": DTYPES.get(int(r[3]) if str(r[3]).isdigit() else -1,
                                                                         str(r[3])), "region": r[4]}


def _by(snapshot, fn):
    out = {}
    for nb, op, _, _, _ in snapshot.values():
        k = fn(op)
        out[k] = out.get(k, 0) + nb
    return {k: v / MB for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def replay(events, top=40, n_timeline=120):
    """Live tensors at the in-step peak of bytes_allocated and at the largest bytes_allocated
    while the pair-recompute backward allocates; a coarse timeline."""
    live = {}
    peak, peak_i = -1, -1
    pb, pb_i = -1, -1
    for i, (_, alloc, st) in enumerate(events):
        b = int(st.get("bytes_allocated", 0))
        if b > peak:
            peak, peak_i = b, i
        if alloc and PAIR_BWD in str(st.get("tf_op", "")) and b > pb:
            pb, pb_i = b, i
    snaps = {}
    first_bytes = None
    every = max(len(events) // n_timeline, 1)
    timeline = []
    for i, (_, alloc, st) in enumerate(events):
        addr = st.get("addr")
        if alloc:
            live[addr] = (int(st.get("allocation_bytes", st.get("requested_bytes", 0))), str(st.get("tf_op", "")),
                          str(st.get("tensor_shape", "")), str(st.get("data_type", "")), str(st.get("region_type", "")))
            if first_bytes is None:
                first_bytes = int(st.get("bytes_allocated", 0)) - live[addr][0]
        else:
            live.pop(addr, None)
        if i in (peak_i, pb_i):
            snaps[i] = (dict(live), str(st.get("tf_op", "")), int(st.get("bytes_allocated", 0)))
        if i % every == 0:
            timeline.append([i, round(int(st.get("bytes_allocated", 0)) / MB, 1), group_of(st.get("tf_op")),
                             str(st.get("tf_op", ""))[:90]])

    def describe(i):
        snap, op, b = snaps[i]
        tracked = sum(r[0] for r in snap.values())
        by_group = _by(snap, group_of)
        per_group = {}
        for g in list(by_group)[:10]:
            rows = sorted((r for r in snap.values() if group_of(r[1]) == g), key=lambda r: -r[0])[:15]
            per_group[g] = [[round(r[0] / MB, 2), r[1][:110]] for r in rows]
        return {"bytes_allocated_mb": b / MB, "op": op, "untracked_mb": (b - tracked) / MB,
                "by_group_mb": by_group, "by_class_mb": _by(snap, classify), "per_group_top": per_group,
                "top_live": [_row(r) for r in sorted(snap.values(), key=lambda r: -r[0])[:top]]}

    if peak_i < 0:
        return None
    # Lifetimes (event index of allocation / deallocation) of the large allocations, and the first
    # backward event (op name under gradient_tape/).
    big = max(peak // 400, 1)
    open_ = {}
    lifetimes = []
    bwd_start = None
    for i, (_, alloc, st) in enumerate(events):
        addr = st.get("addr")
        op = str(st.get("tf_op", ""))
        if alloc:
            if bwd_start is None and op.startswith("gradient_tape/"):
                bwd_start = i
            nb = int(st.get("allocation_bytes", st.get("requested_bytes", 0)))
            if nb >= big:
                open_[addr] = [op, i, None, nb / MB]
        elif addr in open_:
            rec = open_.pop(addr)
            rec[2] = i
            lifetimes.append(rec)
    lifetimes.extend(open_.values())
    lifetimes.sort(key=lambda r: r[1])
    # Activity window (first / last allocation event) and the max live bytes per group.
    windows = {}
    live2 = {}
    cur = {}
    gmax = {}
    tpl = tot = 0
    stack = {"max_total": [0, 0, -1], "max_existing": [0, 0, -1], "max_template": [0, 0, -1]}

    def is_tpl(g):
        return "learned_template" in g
    for i, (_, alloc, st) in enumerate(events):
        addr = st.get("addr")
        if alloc:
            g = group_of(st.get("tf_op"))
            nb = int(st.get("allocation_bytes", st.get("requested_bytes", 0)))
            w = windows.setdefault(g, [i, i, 0])
            w[1] = i
            w[2] += 1
            live2[addr] = (g, nb)
            cur[g] = cur.get(g, 0) + nb
            gmax[g] = max(gmax.get(g, 0), cur[g])
            tot += nb
            tpl += nb if is_tpl(g) else 0
        elif addr in live2:
            g, nb = live2.pop(addr)
            cur[g] -= nb
            tot -= nb
            tpl -= nb if is_tpl(g) else 0
        for key, val in (("max_total", tot), ("max_existing", tot - tpl), ("max_template", tpl)):
            if val > stack[key][0] or (key == "max_total" and val == stack[key][0] and stack[key][2] < 0):
                stack[key] = [val, tpl, i]
    # [tracked live bytes of the criterion, template-attributable bytes then, event index]
    stack = {k: {"value_mb": v[0] / MB, "template_mb": v[1] / MB, "index": v[2]} for k, v in stack.items()}
    out = {"n_events": len(events), "start_in_use_mb": (first_bytes or 0) / MB, "peak": describe(peak_i),
           "peak_index": peak_i, "bwd_start_index": bwd_start, "timeline": timeline,
           "stacking": stack,
           "groups": {g: {"first": w[0], "last": w[1], "n_alloc": w[2], "max_live_mb": round(gmax.get(g, 0) / MB, 2)}
                      for g, w in sorted(windows.items(), key=lambda kv: kv[1][0])},
           "lifetimes": [[r[0][:120], r[1], r[2], round(r[3], 2)] for r in lifetimes]}
    if pb_i >= 0:
        out["pair_bwd"] = describe(pb_i)
    return out


def profile_step(run_step, logdir):
    tf.config.experimental.reset_memory_stats("GPU:0")
    opts = tf.profiler.experimental.ProfilerOptions(host_tracer_level=3, python_tracer_level=0,
                                                    device_tracer_level=0)
    tf.profiler.experimental.start(logdir, options=opts)
    try:
        run_step()
    finally:
        tf.profiler.experimental.stop()
    return replay(memory_events(logdir))


# ---------------------------------------------------------------------------- main
def merge_write(path, rec):
    data = {"results": []}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    key = ("level", "widths", "config", "mode", "n")
    data["results"] = [r for r in data["results"] if tuple(r.get(k) for k in key) != tuple(rec.get(k) for k in key)]
    data["results"].append(rec)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level", type=int, choices=(4, 2), default=2)
    ap.add_argument("--widths", default="narrow", choices=("narrow", "tiny", "d12hs"))
    ap.add_argument("--config", default="v0", choices=CONFIGS)
    ap.add_argument("--mode", default="trainer", choices=MODES)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--gpu-memory-limit-mb", type=int, default=6000)
    ap.add_argument("--profile", default="false", choices=("true", "false"))
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--scopes", default=None, choices=("true", "false"),
                    help="name-scope patches for the attribution (install_scopes); default = --profile")
    ap.add_argument("--backward", default="single", choices=("single", "split"),
                    help="TrainConfig.template_backward of the trainer mode (default single = the "
                         "step-1 'trainer' numbers; split = the lt-memfix production step)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    configure_gpu(a.gpu_memory_limit_mb)
    if (a.scopes or a.profile) == "true":
        install_scopes()
    from data_loading import params as P
    amp = not a.mode.startswith("gradcheck")
    rec = {"level": a.level, "widths": a.widths, "config": a.config, "mode": a.mode, "n": a.n, "amp": amp,
           "backward": a.backward,
           "voxels": int(np.prod(P.LEVEL_SHAPE[a.level])), "limit_mb": a.gpu_memory_limit_mb}
    try:
        tr, batch, _ = build(a.level, a.widths, a.config, a.n, amp, backward=a.backward)
        if a.mode == "trainer":
            def run_step():
                return tr.train_step("deform", batch)
        else:
            fn = make_proto(tr, a.mode)

            def run_step():
                out = fn(batch[0], batch[1])
                return {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in out.items()
                        if not isinstance(v, list)} if not a.mode.startswith("gradcheck") else out
        if a.mode.startswith("gradcheck"):
            # Non-zero SVF head (and template head output conv): the zero inits would make every
            # upstream decoder gradient exactly 0 and the comparison empty.
            rng = np.random.default_rng(11)
            heads = [tr.model.deform_decoder.svf_head]
            if tr.template_head is not None:
                heads.append(tr.template_head.out_conv)
            for layer in heads:
                layer.kernel.assign(rng.normal(scale=0.02, size=layer.kernel.shape).astype(np.float32))
            out = run_step()
            errs = []
            gmax = max(float(np.max(np.abs(g.numpy()))) for g in out["g_single"] if g is not None)
            sq_d = sq_1 = 0.0
            for v, g1, g2 in zip(tr._train_vars, out["g_single"], out["g_two"]):
                if g1 is None and g2 is None:
                    continue
                g1, g2 = g1.numpy().astype(np.float64), g2.numpy().astype(np.float64)
                sq_d += float(np.sum((g1 - g2) ** 2))
                sq_1 += float(np.sum(g1 ** 2))
                m1 = float(np.max(np.abs(g1)))
                if m1 < 1e-6 * gmax:          # numerically zero (e.g. the centred SVF bias)
                    continue
                errs.append((float(np.max(np.abs(g1 - g2)) / m1), v.name, m1))
            errs.sort(reverse=True)
            rec.update(status="ok", loss_single=float(out["loss_single"]), loss_two=float(out["loss_two"]),
                       max_rel_err=errs[0][0] if errs else None, worst=errs[:5], n_grads=len(errs),
                       global_rel_err=float(np.sqrt(sq_d / max(sq_1, 1e-300))))
            print(json.dumps({k: rec[k] for k in ("loss_single", "loss_two", "max_rel_err", "global_rel_err",
                                                  "n_grads", "worst")}, indent=1))
        else:
            tf.config.experimental.reset_memory_stats("GPU:0")
            for _ in range(max(a.warmup, 1)):
                run_step()
            rec["warmup_peak_mb"] = peak_mb()
            rec["resident_mb"] = current_mb()
            tf.config.experimental.reset_memory_stats("GPU:0")
            times = []
            for _ in range(a.steps):
                t0 = time.time()
                r = run_step()
                _ = float(r["loss"])
                times.append((time.time() - t0) * 1e3)
            rec["peak_mb"] = peak_mb()
            rec["step_ms"] = float(np.median(times)) if times else None
            rec["status"] = "ok"
            if a.profile == "true":
                logdir = tempfile.mkdtemp(prefix="ltmem_prof_")
                try:
                    rec["profile"] = profile_step(run_step, logdir)
                    rec["profile_peak_mb"] = peak_mb()
                finally:
                    shutil.rmtree(logdir, ignore_errors=True)
    except tf.errors.ResourceExhaustedError as e:
        rec["status"] = "oom"
        rec["error"] = str(e).strip().splitlines()[0][:400]
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        rec["status"] = "error"
        rec["error"] = repr(e)[:400]
    merge_write(a.out, rec)
    brief = {k: rec.get(k) for k in ("level", "widths", "config", "mode", "status", "resident_mb", "warmup_peak_mb",
                                     "peak_mb", "step_ms", "error")}
    print("RESULT " + json.dumps(brief))
    return 0


if __name__ == "__main__":
    sys.exit(main())
