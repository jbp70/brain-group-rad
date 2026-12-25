"""Synthetic self-test of the Atlas-GAN baseline (TensorFlow 2.10; no data, no weights).

Groups (``--groups g1,g2``, default all):

  convention  convert.py roles / units / shapes; vxm_ops SpatialTransformer == evaluation.fields.warp
              (interior); VecInt(5) of a linear SVF == a matrix power; RescaleTransform(2) of a linear
              field (align corners); fwd / inv of a smooth SVF are inverse; a tiny generator:
              TemplateFields inv == the generator's 'flowup' field, moved template == generator
              output 0, template == output 2 and 0 outside the clip mask, no MeanStream change.
  ops         interpn edge clamp, integer-shift warp, NCC / Grad sanity values, MeanStreamOld stream
              arithmetic and weight order, SpectralNormalization == a numpy power iteration.
  augment     translation bounds, per-iteration draws (determinism, frequencies, ranges), vendored
              disc_augment flips and translations == numpy.
  upstream    only with --atlasgan-dir <clone of neel-dey/Atlas-GAN at 4f30012> (default env
              ATLASGAN_DIR; else skipped): the PRISTINE upstream code imported under TF 2.10 with
              runtime shims vs ours. U0 file hashes; U1 imports; U2-U4 paper-config generator and
              discriminator (weights, forward, one training call incl. the in-place spectral-norm and
              MeanStream updates); U5 vxm_ops vs the bundled voxelmorph / neurite; U6 losses; U7
              augmentation; U8 one D + one G step vs train_script.py's own step functions (exactly 6
              random draws per trace of the D step: fakes and reals share the left-right flip and the
              translation; the first call traces twice because it creates the Adam slots); U9
              UPSTREAM.diff current. Grid --upstream-grid (default 96x112x80; sizes must be multiples
              of 16 above train_script.py's TensorBoard slice indices (80, 96, 70)).
  train       train_atlasgan.main on a fake npy export (4 train / 2 val images, 32x48x32, tiny networks,
              12 iterations, always on the CPU so runs are deterministic): run files and records,
              linear average, MeanStream count (2 per iteration, unchanged by validation), spectral norms
              of the discriminator kernels, --max-iters 6 + resume == uninterrupted run (every
              checkpointed tensor: G, D, Adam slots, iteration), refusals (changed settings,
              --conditional), probe JSON, gen_outside_tape D step == default D step.
  predict     predict_atlasgan.run on 4 synthetic subjects made from a template with known smooth fields
              (field_fn instead of the network): file layout, dtypes, inv file == known field, atlas ==
              template, moved vs template NCC, TF vs scipy moved, `evaluation check-convention` (best xyz
              +++ mm unswapped, unambiguous), `evaluation run --pairs 2 --forward-metrics`; then the real
              path: predict_atlasgan.main with the tiny trained checkpoint of tiny_run (CPU), --ckpt of a
              permanent copy, refusals (grid mismatch, missing checkpoint: exit 2).

    python baselines/atlasgan/selftest.py [--device auto|cpu|gpu] [--atlasgan-dir <clone>] [--groups ...]
    python baselines/atlasgan/selftest.py --atlasgan-dir <clone> --write-upstream-diff
Prints one PASS/FAIL line per check and 'SELF-TEST PASSED' (exit 0) or 'SELF-TEST FAILED' (exit 1).
"""
import argparse
import ast
import contextlib
import csv
import difflib
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from baselines.atlasgan import tfenv  # noqa: E402  (imports tensorflow)
from baselines.atlasgan import convert as C  # noqa: E402
from baselines.atlasgan import data as D  # noqa: E402
# numpy helpers of the Aladdin self-test (that module imports no torch at import time)
from baselines.aladdin.selftest import blob_image, brain_like, interior, make_fake_export, smooth_field  # noqa: E402,F401

GROUPS = ("convention", "ops", "augment", "upstream", "train", "predict")
SHAPE = (32, 48, 32)  # divisible by 16 (four stride-2 levels)
# group train / tiny_run: 4 epochs x 3 steps = 12 iterations of tiny networks on the CPU (deterministic)
TRAIN_ARGS = ["--shape", "32x48x32", "--g-ch", "4", "--d-ch", "4", "--avg-n", "4", "--epochs", "4",
              "--steps-per-epoch", "3", "--ckpt-every", "3", "--keep-every", "6", "--val-every", "6", "--val-max", "2",
              "--log-every", "3", "--workers", "0", "--device", "cpu"]
TINY_ITERS = 12
UPSTREAM_GRID = (96, 112, 80)
UPSTREAM_FULL_GRID = (160, 192, 160)  # upstream networks.py literals, unmodified
TB_SLICES = (80, 96, 70)  # train_script.py gen_train_step TensorBoard slice indices
VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "atlasgan_neeldey")
DIFF_PATH = os.path.join(VENDOR_DIR, "UPSTREAM.diff")
SHIM_ROOTS = ("neurite", "voxelmorph", "src", "pynd", "pytools", "tensorflow_addons")
# upstream TensorBoard scalar tag -> our step-loss key (U8)
TB_TAGS = {"total_losses/total_disc_loss": "d_total", "gan_losses/disc_loss": "d_loss", "regularizers/gp": "d_gp",
           "total_losses/gen_total_loss": "g_total", "gan_losses/gen_gan_loss": "g_gan",
           "regularizers/gen_smooth_loss": "g_smooth", "regularizers/gen_mag_loss": "g_mag",
           "regularizers/gen_movmag_loss": "g_movmag", "regularizers/gen_tv_loss": "g_tv",
           "registration_losses/gen_sim_loss": "g_sim"}


class Checker(object):
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, cond, val=""):
        cond = bool(cond)
        self.ok &= cond
        self.n += 1
        print("%-66s %s  (%s)" % (name, "PASS" if cond else "FAIL", val), flush=True)
        return cond

    def info(self, name, val=""):
        print("%-66s INFO  (%s)" % (name, val), flush=True)


# ------------------------------------------------------------------ small helpers
def _np(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def _rel(a, b):
    """max |a - b| / max |b| (exact equality needed when b == 0)."""
    a = _np(a).astype(np.float64)
    b = _np(b).astype(np.float64)
    if a.shape != b.shape:
        return float("inf")
    if not a.size:
        return 0.0
    d = float(np.abs(a - b).max())
    s = float(np.abs(b).max())
    return d / s if s > 0 else (0.0 if d == 0 else float("inf"))


def _read_lf(path):
    with open(path, "rb") as f:
        return f.read().replace(b"\r\n", b"\n").decode("utf-8")


def _sha256_lf(path):
    return hashlib.sha256(_read_lf(path).encode("utf-8")).hexdigest()


def _vars_match(vars_a, vars_b):
    """Per variable max |a - b| <= 1e-6 + 1e-4 max |b| -> (ok, n, worst ratio diff / tolerance, worst name)."""
    if len(vars_a) != len(vars_b):
        return False, 0, float("inf"), "count %d vs %d" % (len(vars_a), len(vars_b))
    ok, worst, name = True, 0.0, ""
    for a, b in zip(vars_a, vars_b):
        x, y = _np(a).astype(np.float64), _np(b).astype(np.float64)
        if x.shape != y.shape:
            return False, len(vars_a), float("inf"), "shape %s vs %s" % (x.shape, y.shape)
        if not x.size:
            continue
        d = float(np.abs(x - y).max())
        tol = 1e-6 + 1e-4 * float(np.abs(y).max())
        if d > tol:
            ok = False
        if d / tol >= worst:
            worst, name = d / tol, getattr(a, "name", "?")
    return ok, len(vars_a), worst, name


def _ramp(shape):
    """[1, *shape, 1] float32 with unique, exactly representable values (C order index)."""
    return np.arange(int(np.prod(shape)), dtype=np.float32).reshape((1,) + tuple(shape) + (1,))


def _shift_np(x, t):
    """out[i] = x[i + t] along axes 1..3 of [B, X, Y, Z, C], zeros outside."""
    out = np.zeros_like(x)
    src, dst = [slice(None)] * 5, [slice(None)] * 5
    for d, s in enumerate(t):
        n = x.shape[d + 1]
        if s >= 0:
            src[d + 1], dst[d + 1] = slice(s, n), slice(0, n - s)
        else:
            src[d + 1], dst[d + 1] = slice(0, n + s), slice(-s, n)
    out[tuple(dst)] = x[tuple(src)]
    return out


def _flip_np(x, choice, lr_u):
    """Expected disc_augment flips: axis 3 when lr_u > 0.5, then choice 1 axis 1, 2 axis 2, 3 axes 1 + 2."""
    y = x[:, :, :, ::-1] if lr_u > 0.5 else x
    if choice == 1:
        y = y[:, ::-1]
    elif choice == 2:
        y = y[:, :, ::-1]
    elif choice == 3:
        y = y[:, ::-1, ::-1]
    return np.ascontiguousarray(y)


# ------------------------------------------------------------------ group convention
def group_convention(chk, **_):
    import tensorflow as tf
    from evaluation import fields as F
    from baselines.atlasgan import model as M
    from baselines.atlasgan import vxm_ops as V
    rng = np.random.RandomState(0)
    tf.random.set_seed(0)  # reproducible network initialisation
    shape = SHAPE
    # (a) convert.py
    inv = rng.normal(0, 1, shape + (3,)).astype(np.float32)
    fwd = rng.normal(0, 1, shape + (3,)).astype(np.float32)
    cv = C.vxm_to_canonical(inv[None], fwd, (1.0, 2.0, 3.0))
    sp = np.array([1.0, 2.0, 3.0], np.float32)
    ok = (np.array_equal(cv["inv_vox"], inv) and np.array_equal(cv["fwd_vox"], fwd) and
          np.abs(cv["fwd_mm"] - fwd * sp).max() < 1e-6 and np.abs(cv["inv_mm"] - inv * sp).max() < 1e-6 and
          all(v.dtype == np.float32 and v.shape == shape + (3,) for v in cv.values()))
    chk("convert: roles kept (inv = +v, fwd = -v), mm = vox x spacing (1, 2, 3)", ok, sorted(cv))
    bad = 0
    for a, b in ((inv[..., :2], fwd), (inv, fwd[:, :-1]), (np.stack([inv, inv]), fwd), (inv[0], fwd[0])):
        try:
            C.vxm_to_canonical(a, b, (1, 1, 1))
        except ValueError:
            bad += 1
    chk("convert: bad shapes refused (ValueError), CONVENTION_FLAGS xyz +++ mm",
        bad == 4 and C.CONVENTION_FLAGS == "--components xyz --signs +++ --units mm" and
        np.allclose(C.spacing_of(np.diag([1.0, 2.0, 3.0, 1.0])), [1, 2, 3]), "%d/4 refused" % bad)
    # (b) SpatialTransformer == evaluation.fields.warp
    img = blob_image(rng, shape)
    disp = smooth_field(rng, shape, 3.0)
    out = V.SpatialTransformer()([tf.constant(img[None, ..., None]), tf.constant(disp[None])]).numpy()[0, ..., 0]
    m = interior(shape, disp)
    err = float(np.abs(out - F.warp(img, disp, 1))[m].max())
    chk("SpatialTransformer == evaluation.fields.warp (interior, 3-voxel field)", err <= 1e-4 and m.mean() > 0.5,
        "max %.2e, %.0f %% voxels" % (err, 100 * m.mean()))
    # (c) VecInt(5) of a linear SVF on the half grid
    half = tuple(n // 2 for n in shape)
    gh = np.moveaxis(np.indices(half), 0, -1).astype(np.float64)
    ch = (np.array(half, np.float64) - 1) / 2.0
    L = rng.normal(size=(3, 3))
    L *= 0.1 / np.linalg.norm(L, 2)
    v = ((gh - ch) @ L.T).astype(np.float32)
    u = V.VecInt(method="ss", int_steps=5)(tf.constant(v[None])).numpy()[0]
    want = (gh - ch) @ (np.linalg.matrix_power(np.eye(3) + L / 32.0, 32) - np.eye(3)).T
    m = interior(half, u, margin=4)
    err = float(np.abs(u - want)[m].max())
    chk("VecInt(5) of a linear SVF == ((I + L/32)^32 - I)(x - c) (interior)", err <= 1e-3 and m.sum() >= 100,
        "max %.2e vox on %d voxels, |u| max %.2f" % (err, m.sum(), np.abs(want).max()))
    # (d) RescaleTransform(2) of a linear half field (align corners)
    Mh = rng.normal(0, 0.2, (3, 3))
    uh = ((gh - ch) @ Mh.T).astype(np.float32)
    upf = V.RescaleTransform(2.0)(tf.constant(uh[None])).numpy()[0]
    s = (np.array(half, np.float64) - 1) / (np.array(shape, np.float64) - 1)
    gf = np.moveaxis(np.indices(shape), 0, -1).astype(np.float64)
    want = 2.0 * ((gf * s - ch) @ Mh.T)
    err = float(np.abs(upf - want).max())
    chk("RescaleTransform(2) of linear u == 2 M (y s - c_h), s = (n_h - 1)/(n_f - 1)", err <= 1e-4 and
        upf.shape == shape + (3,), "max %.2e vox, shape %s" % (err, upf.shape))
    # (e) inverse consistency of fwd / inv (TemplateFields.integrate of a tiny generator)
    gen = M.build_generator(shape, g_ch=4)
    tfields = M.TemplateFields(gen)
    vel = smooth_field(rng, half, 1.0)
    inv_f, fwd_f = (t.numpy()[0] for t in tfields.integrate(vel[None]))
    e1 = F.norm_mm(F.compose(fwd_f, inv_f), (1, 1, 1))[interior(shape, fwd_f, margin=4)]
    e2 = F.norm_mm(F.compose(inv_f, fwd_f), (1, 1, 1))[interior(shape, inv_f, margin=4)]
    chk("fwd / inv inverse: interior mean |compose(fwd, inv)|, |compose(inv, fwd)|", max(e1.mean(), e2.mean()) < 0.05,
        "%.4f / %.4f vox (max %.3f / %.3f), |inv| max %.2f" % (e1.mean(), e2.mean(), e1.max(), e2.max(),
                                                              np.abs(inv_f).max()))
    # (f) tiny generator: TemplateFields == the generator's own outputs
    avg, _ = brain_like(rng, shape)
    img = blob_image(rng, shape)
    x5 = [tf.constant(img[None, ..., None]), tf.constant(avg[None, ..., None])]
    vel_layer = gen.get_layer("vel_field")
    v0 = tf.keras.Model(gen.inputs, vel_layer.output)(x5, training=False).numpy()
    kern, bias = vel_layer.get_weights()
    vel_layer.set_weights([kern * (1.5 / float(np.abs(v0).max())), bias])  # |vel| max 1.5 half voxels
    flowup = tf.keras.Model(gen.inputs, gen.get_layer("flowup").output)(x5, training=False).numpy()[0]
    ms = gen.get_layer("mean_stream")
    outs = [t.numpy()[0] for t in gen(x5, training=False)]
    ms_before = (ms.mean.numpy().copy(), ms.count.numpy().copy())
    fd = tfields.fields(img, avg)
    tpl = tfields.template(avg)
    ms_same = np.array_equal(ms.mean.numpy(), ms_before[0]) and np.array_equal(ms.count.numpy(), ms_before[1])
    # relative tolerances: TemplateFields runs as a tf.function graph, the generator calls eagerly (GPU
    # graph optimisations change float32 rounding at the 1e-7 level)
    e_inv = _rel(fd["inv_vox"], flowup)
    e_mt = _rel(fd["moved_template"], outs[0][..., 0])
    e_t = max(_rel(fd["template"], outs[2][..., 0]), _rel(tpl, outs[2][..., 0]))
    chk("TemplateFields inv == generator 'flowup' field (sub-model)", e_inv <= 1e-5,
        "max rel %.1e, |inv| max %.2f vox" % (e_inv, np.abs(flowup).max()))
    chk("TemplateFields moved_template == generator output 0", e_mt <= 1e-5, "max rel %.1e" % e_mt)
    chk("TemplateFields template (fields and template(avg)) == generator output 2", e_t <= 1e-5,
        "max rel %.1e" % e_t)
    mask = avg <= 0.01
    chk("template == 0 where avg <= 0.01 (clip mask)", mask.any() and np.all(fd["template"][mask] == 0),
        "%d voxels" % mask.sum())
    e_mv = float(np.abs(fd["moved"] - tfields.warp(img, fd["fwd_vox"])).max())
    m = interior(shape, fd["fwd_vox"])
    e_sc = float(np.abs(fd["moved"] - F.warp(img, fd["fwd_vox"], 1))[m].max())
    chk("moved == warp(img, fwd) == evaluation.fields.warp (interior)", e_mv <= 1e-6 and e_sc <= 1e-4,
        "max %.1e / %.1e" % (e_mv, e_sc))
    chk("TemplateFields calls leave the MeanStream state unchanged", ms_same,
        "count %s" % ms.count.numpy())


# ------------------------------------------------------------------ group ops
def group_ops(chk, **_):
    import tensorflow as tf
    from baselines.atlasgan import vxm_ops as V
    from baselines.atlasgan.third_party.tfa import SpectralNormalization
    rng = np.random.RandomState(1)
    tf.random.set_seed(1)  # reproducible Conv3D / spectral-norm initialisation
    # interpn: edge clamp outside the grid
    size = (5, 6, 7)
    vol = rng.normal(size=size + (2,)).astype(np.float32)
    pts = np.array([[-3.0, -1.0, -2.5], [9.0, 10.0, 11.0], [-1.0, 2.0, 100.0], [4.0, -7.0, 3.0], [2.0, 3.0, -0.5],
                    [0.0, 5.0, 6.0]], np.float32)
    got = V.interpn(tf.constant(vol), tf.constant(pts)).numpy()
    idx = np.clip(pts, 0, np.array(size) - 1).astype(int)
    want = vol[idx[:, 0], idx[:, 1], idx[:, 2]]
    chk("interpn: points outside the grid take the clamped edge value (exact)", np.array_equal(got, want),
        "max %.1e" % np.abs(got - want).max())
    # integer-shift transform == numpy shift with edge replication
    vol3 = rng.normal(size=(6, 7, 8)).astype(np.float32)
    t = (1, -2, 0)
    disp = np.broadcast_to(np.array(t, np.float32), (6, 7, 8, 3)).copy()
    got = V.transform(tf.constant(vol3), tf.constant(disp)).numpy()[..., 0]
    want = vol3[np.ix_(*[np.clip(np.arange(n) + t[d], 0, n - 1) for d, n in enumerate(vol3.shape)])]
    chk("transform with an integer shift == numpy shift, edge replication (exact)", np.array_equal(got, want), "")
    # NCC(9): affine invariance in the interior (windows inside the grid; the SAME zero padding breaks the
    # offset invariance at the border), scale invariance of the loss, lower for independent images.
    # Unsmoothed noise: a small local variance under a large mean loses float32 digits in the
    # sum-of-squares formula (upstream has the same formula).
    shp = (1, 26, 28, 24, 1)
    I = tf.constant(rng.uniform(size=shp).astype(np.float32))
    J = tf.constant(rng.uniform(size=shp).astype(np.float32))
    ncc = V.NCC(win=[9] * 3)
    a, b, c = (float(ncc.loss(I, X)[0]) for X in (I, 2.0 * I, J))

    def cc_map(X, Y):
        cross, ivar, jvar = ncc._moments(X, Y)
        return (cross * cross / (ivar * jvar + ncc.eps)).numpy()[0, 4:-4, 4:-4, 4:-4, 0]

    e_aff = float(np.abs(cc_map(I, 2.0 * I + 1.0) - cc_map(I, I)).max())
    chk("NCC(9): loss(I, I) == loss(I, 2I) < loss(I, J); cc(I, 2I + 1) == cc(I, I) inside",
        abs(a - b) <= 1e-4 and a < c and e_aff <= 1e-4, "%.5f, %.5f, %.5f; interior max %.1e" % (a, b, c, e_aff))
    # Grad of a ramp of slope s along axis 1: l2 -> s^2 / 3, l1 -> |s| / 3
    s = 0.7
    ramp = tf.constant((s * np.arange(10, dtype=np.float32))[None, :, None, None, None] * np.ones((1, 10, 6, 5, 1),
                                                                                                    np.float32))
    g2 = float(V.Grad("l2").loss(None, ramp)[0])
    g1 = float(V.Grad("l1").loss(None, ramp)[0])
    chk("Grad('l2') of a ramp of slope 0.7 == 0.49 / 3 (l1: 0.7 / 3)", abs(g2 - s * s / 3) <= 1e-6 and
        abs(g1 - s / 3) <= 1e-6, "%.7f, %.7f" % (g2, g1))
    # MeanStreamOld, cap 2, three calls (batch sizes 1, 2, 1)
    msl = V.MeanStreamOld(cap=2)
    xs = [rng.normal(size=(bs, 3, 4, 5, 3)).astype(np.float32) for bs in (1, 2, 1)]
    outs = [msl(tf.constant(x)).numpy() for x in xs]
    mean, count, want = np.zeros((3, 4, 5, 3)), 0.0, []
    for x in xs:
        bs = x.shape[0]
        n = count + bs
        alpha = bs / min(n, 2.0)
        mean = mean * (1 - alpha) + x.sum(0) / bs * alpha
        count = n
        want.append(min(1.0, n / 2.0) * mean[None])
    err = max(float(np.abs(o - w).max()) for o, w in zip(outs, want))
    order = [w is ref for w, ref in zip(msl.weights, (msl.cap, msl.mean, msl.count))]
    chk("MeanStreamOld(cap 2) over 3 calls == hand computation; weights [cap, mean, count]",
        err <= 1e-6 and len(msl.weights) == 3 and all(order) and float(msl.count.numpy()[0]) == 4.0,
        "max %.1e, count %s, weights %s" % (err, msl.count.numpy(), [w.name for w in msl.weights]))
    msl.trainable = False
    before = (msl.mean.numpy().copy(), msl.count.numpy().copy())
    o4 = msl(tf.constant(xs[0])).numpy()
    chk("MeanStreamOld trainable=False: no update, returns min(1, count/cap) mean",
        np.array_equal(msl.mean.numpy(), before[0]) and np.array_equal(msl.count.numpy(), before[1]) and
        float(np.abs(o4 - min(1.0, count / 2.0) * mean[None]).max()) <= 1e-6, "")
    # SpectralNormalization(Conv3D(4, 3)) == numpy power iteration
    conv = tf.keras.layers.Conv3D(4, 3)
    sn = SpectralNormalization(conv)
    x = tf.constant(rng.normal(size=(1, 6, 6, 6, 2)).astype(np.float32))
    sn(x, training=False)  # builds, no normalisation
    w0, u0 = conv.kernel.numpy().copy(), sn.u.numpy().copy()
    sn(x, training=True)
    w1, u1 = conv.kernel.numpy().copy(), sn.u.numpy().copy()
    w = w0.reshape(-1, 4).astype(np.float64)
    vv = u0.astype(np.float64) @ w.T
    vv /= np.linalg.norm(vv)
    uu = vv @ w
    uu /= np.linalg.norm(uu)
    sigma = float((vv @ w) @ uu.T)
    rw, ru = _rel(w1, w0 / sigma), _rel(u1, uu)
    sn(x, training=False)
    same = np.array_equal(conv.kernel.numpy(), w1) and np.array_equal(sn.u.numpy(), u1)
    chk("SpectralNormalization: training call -> W0 / sigma, u updated (numpy power iteration)",
        rw <= 1e-5 and ru <= 1e-5 and not np.array_equal(u0, u1), "sigma %.4f, rel W %.1e u %.1e" % (sigma, rw, ru))
    chk("SpectralNormalization: training=False call changes nothing", same, "")


# ------------------------------------------------------------------ group augment
def group_augment(chk, **_):
    import tensorflow as tf
    from baselines.atlasgan.third_party.atlasgan_neeldey import discriminator_augmentations as A
    full = (160, 224, 192)
    shapes = (full, SHAPE, UPSTREAM_FULL_GRID)
    got = tuple(D.translation_bounds(s) for s in shapes)
    tfb = tuple(tuple(int(b) for b in tf.cast(tf.cast(tf.constant(s), tf.float32) * D.AUG_RATIO + 0.5, tf.int32).numpy())
                for s in shapes)
    chk("translation_bounds: 160x224x192 (8, 11, 10), 32x48x32 (2, 2, 2), == TF formula",
        got[:2] == ((8, 11, 10), (2, 2, 2)) and got == tfb, "%s / TF %s" % (got, tfb))
    a = D.iteration_draws(33, 7, 100, full)
    b = D.iteration_draws(33, 7, 100, full)
    c = D.iteration_draws(33, 8, 100, full)
    keys = ("d_target", "d_real", "g_target", "real_choice", "fake_choice", "lr_u", "shifts")
    kinds = all((a[k].dtype, a[k].shape) == (np.dtype(dt), sh) for k, dt, sh in (
        ("d_target", "int64", (1,)), ("d_real", "int64", (1,)), ("g_target", "int64", (1,)),
        ("real_choice", "int32", (1,)), ("fake_choice", "int32", (1,)), ("lr_u", "float32", (1,)),
        ("shifts", "int32", (1, 3))))
    chk("iteration_draws: deterministic per (seed, iteration), new per iteration",
        tuple(sorted(a)) == tuple(sorted(keys)) and all(np.array_equal(a[k], b[k]) for k in keys) and
        any(not np.array_equal(a[k], c[k]) for k in keys) and kinds, "dtypes / shapes %s" % kinds)
    n_it, n_img = 4000, 50
    draws = [D.iteration_draws(33, t, n_img, full, batch_size=2) for t in range(n_it)]
    rc = np.concatenate([d["real_choice"] for d in draws])
    fc = np.concatenate([d["fake_choice"] for d in draws])
    lr = np.concatenate([d["lr_u"] for d in draws])
    sh = np.concatenate([d["shifts"] for d in draws])
    idx = np.concatenate([d[k] for d in draws for k in ("d_target", "d_real", "g_target")])
    f_rc = [float(np.mean(rc == k)) for k in range(4)]
    f_fc = [float(np.mean(fc == k)) for k in range(4)]
    f_lr = float(np.mean(lr > 0.5))
    bounds = D.translation_bounds(full)
    ok_sh = all(set(sh[:, d].tolist()) == set(range(-s, s + 1)) for d, s in enumerate(bounds))
    chk("iteration_draws over 4000 iterations: choices 0.25 +- 0.03, lr_u > 0.5 0.5 +- 0.03",
        all(abs(f - 0.25) <= 0.03 for f in f_rc + f_fc) and abs(f_lr - 0.5) <= 0.03 and
        float(lr.min()) >= 0.0 and float(lr.max()) < 1.0,
        "real %s fake %s lr %.3f" % (["%.3f" % f for f in f_rc], ["%.3f" % f for f in f_fc], f_lr))
    chk("iteration_draws: every shift in [-s, s] occurs (s = 8, 11, 10), indices in range",
        ok_sh and sh.shape == (2 * n_it, 3) and int(idx.min()) == 0 and int(idx.max()) == n_img - 1, "")
    x = _ramp(SHAPE)
    zero = tf.zeros((1, 3), tf.int32)
    n_ok = 0
    for lr_u in (0.3, 0.7):
        for choice in range(4):
            out = A.disc_augment(tf.constant(x), tf.constant([choice], tf.int32), tf.constant([lr_u], tf.float32),
                                 zero).numpy()
            n_ok += int(np.array_equal(out, _flip_np(x, choice, lr_u)))
    chk("disc_augment: 4 choices x lr_u 0.3 / 0.7 (no shift) == numpy flips", n_ok == 8, "%d/8 exact" % n_ok)
    t = (1, -2, 0)
    out = A.disc_augment(tf.constant(x), tf.constant([0], tf.int32), tf.constant([0.3], tf.float32),
                         tf.constant([t], tf.int32)).numpy()
    chk("disc_augment: shifts (1, -2, 0) -> out[i] = x[i + t], zeros outside", np.array_equal(out, _shift_np(x, t)), "")


# ------------------------------------------------------------------ upstream harness
def _pkg(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [path]
    sys.modules[name] = mod
    return mod


def _load(name, path, text=None):
    """Fresh module ``name`` from ``path`` (optionally from substituted source ``text``); compiled with the
    real path so autograph / inspect find the source lines."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(_read_lf(path) if text is None else text, path, "exec"), mod.__dict__)  # noqa: S102
    return mod


def _is_shim_module(name, mod, root):
    if any(name == r or name.startswith(r + ".") for r in SHIM_ROOTS):
        return True
    f = getattr(mod, "__file__", None) or ""
    return os.path.abspath(f).startswith(root + os.sep) if f else False


@contextlib.contextmanager
def _upstream_modules(atlasgan_dir, grid):
    """Import the pristine upstream src/{networks,losses,discriminator_augmentations,optimizers}.py and the
    bundled voxelmorph / neurite layers and losses as FRESH module objects, with the TF 2.10 shims:
    tensorflow.python.roll alias, a tensorflow_addons stub carrying our vendored TFA 0.11.2
    SpectralNormalization, lightweight neurite / voxelmorph package objects (their __init__ files import
    IPython, sklearn, skimage, tqdm, ...), ext/pynd-lib on sys.path, and (grid != 160x192x160 only) the
    grid literals of src/networks.py substituted in the source. sys.modules, sys.path and
    tensorflow.python are restored afterwards."""
    import tensorflow as tf
    import tensorflow.python as tfpy
    from baselines.atlasgan.third_party import tfa as our_tfa
    root = os.path.abspath(atlasgan_dir)
    ext = os.path.join(root, "ext")
    nedir = os.path.join(ext, "neurite-master", "neurite")
    vxdir = os.path.join(ext, "voxelmorph", "voxelmorph")
    need = [os.path.join(root, "src", "networks.py"), os.path.join(root, "train_script.py"),
            os.path.join(nedir, "tf", "layers.py"), os.path.join(vxdir, "tf", "layers.py"),
            os.path.join(ext, "pynd-lib", "pynd", "ndutils.py")]
    missing = [p for p in need if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("%s is not a clone of neel-dey/Atlas-GAN (missing %s)" % (root, missing))
    saved_modules = dict(sys.modules)
    saved_path = list(sys.path)
    had_roll = hasattr(tfpy, "roll")
    saved_roll = getattr(tfpy, "roll", None)
    shims = []
    try:
        if not had_roll:
            tfpy.roll = tf.roll
            shims.append("tensorflow.python.roll = tf.roll")
        tfa = types.ModuleType("tensorflow_addons")
        tfa.__path__ = []
        tfa_layers = types.ModuleType("tensorflow_addons.layers")
        tfa_layers.SpectralNormalization = our_tfa.SpectralNormalization
        tfa_layers.InstanceNormalization = our_tfa.InstanceNormalization
        tfa.layers = tfa_layers
        sys.modules["tensorflow_addons"], sys.modules["tensorflow_addons.layers"] = tfa, tfa_layers
        shims.append("tensorflow_addons stub = vendored TFA 0.11.2 SpectralNormalization")
        sys.path.insert(0, os.path.join(ext, "pynd-lib"))
        ne = _pkg("neurite", nedir)
        ne.py = _pkg("neurite.py", os.path.join(nedir, "py"))
        ne.py.utils = _load("neurite.py.utils", os.path.join(nedir, "py", "utils.py"))
        ne.tf = _pkg("neurite.tf", os.path.join(nedir, "tf"))
        ne.tf.utils = ne.utils = _load("neurite.tf.utils", os.path.join(nedir, "tf", "utils", "utils.py"))
        ne.tf.layers = ne.layers = _load("neurite.tf.layers", os.path.join(nedir, "tf", "layers.py"))
        vxm = _pkg("voxelmorph", vxdir)
        vxm.tf = _pkg("voxelmorph.tf", os.path.join(vxdir, "tf"))
        vxm.tf.layers = _load("voxelmorph.tf.layers", os.path.join(vxdir, "tf", "layers.py"))
        vxm.tf.losses = _load("voxelmorph.tf.losses", os.path.join(vxdir, "tf", "losses.py"))
        shims.append("lightweight neurite / voxelmorph packages (no package __init__)")
        src = _pkg("src", os.path.join(root, "src"))
        npath = os.path.join(root, "src", "networks.py")
        text = _read_lf(npath)
        lits = ("(80 * 96 * 80 * 8)", "(80, 96, 80, 8)", "(80*96*80*8)")
        counts = tuple(text.count(s) for s in lits)
        if counts != (2, 6, 1):
            raise RuntimeError("src/networks.py grid literal counts %s != (2, 6, 1)" % (counts,))
        if tuple(grid) != UPSTREAM_FULL_GRID:
            h = tuple(int(g) // 2 for g in grid)
            text = (text.replace(lits[0], "(%d * %d * %d * 8)" % h).replace(lits[1], "(%d, %d, %d, 8)" % h)
                    .replace(lits[2], "(%d*%d*%d*8)" % h))
            shims.append("src/networks.py grid literals (80, 96, 80) -> (%d, %d, %d) in the source" % h)
        src.networks = _load("src.networks", npath, text)
        src.losses = _load("src.losses", os.path.join(root, "src", "losses.py"))
        src.discriminator_augmentations = _load("src.discriminator_augmentations",
                                                os.path.join(root, "src", "discriminator_augmentations.py"))
        src.optimizers = _load("src.optimizers", os.path.join(root, "src", "optimizers.py"))
        yield types.SimpleNamespace(root=root, networks=src.networks, losses=src.losses,
                                    aug=src.discriminator_augmentations, optimizers=src.optimizers,
                                    vxm_layers=vxm.tf.layers, vxm_losses=vxm.tf.losses, ne_layers=ne.tf.layers,
                                    shims=shims, counts=counts)
    finally:
        sys.path[:] = saved_path
        for name in list(sys.modules):
            if name not in saved_modules and _is_shim_module(name, sys.modules[name], root):
                del sys.modules[name]
        for name, mod in saved_modules.items():
            if sys.modules.get(name) is not mod:
                sys.modules[name] = mod
        if had_roll:
            tfpy.roll = saved_roll
        elif hasattr(tfpy, "roll"):
            del tfpy.roll


@contextlib.contextmanager
def _queued_uniform(values):
    """Replace tf.random.uniform by a function returning the queued values (as constants of the requested
    dtype) in call order; yields the list of consumed values. Restored afterwards."""
    import tensorflow as tf
    orig = tf.random.uniform
    used = []

    @tf.autograph.experimental.do_not_convert
    def fake(shape, minval=0, maxval=None, dtype=tf.float32, seed=None, name=None):
        if len(used) >= len(values):
            raise RuntimeError("tf.random.uniform called more than %d times" % len(values))
        used.append(values[len(used)])
        return tf.constant(used[-1], dtype=dtype)

    tf.random.uniform = fake
    try:
        yield used
    finally:
        tf.random.uniform = orig


@contextlib.contextmanager
def _role_uniform(real_choice, fake_choice, lr_u, shifts):
    """tf.random.uniform replacement for upstream disc_train_step, for any number of traces: the flip
    choices (int32, maxval 4) alternate real / fake (source order), float32 draws return lr_u, the other
    int32 draws (translations) cycle x, y, z. Yields the list of draw roles in call order."""
    import tensorflow as tf
    orig = tf.random.uniform
    roles = []

    @tf.autograph.experimental.do_not_convert
    def fake(shape, minval=0, maxval=None, dtype=tf.float32, seed=None, name=None):
        dt = tf.as_dtype(dtype)
        if dt == tf.float32:
            role, val = "lr", np.array([lr_u], np.float32)
        elif isinstance(maxval, int) and maxval == 4:
            k = roles.count("choice")
            role, val = "choice", np.array([real_choice if k % 2 == 0 else fake_choice], np.int32)
        else:
            k = roles.count("shift")
            role, val = "shift", np.array([[shifts[k % 3]]], np.int32)
        roles.append(role)
        return tf.constant(val, dtype=dt)

    tf.random.uniform = fake
    try:
        yield roles
    finally:
        tf.random.uniform = orig


def _trace_segments(roles):
    """Split draw roles into traces of disc_train_step (each starts with its real + fake choice draws)."""
    segs, n_choice = [], 0
    for r in roles:
        if r == "choice":
            if n_choice % 2 == 0:
                segs.append([])
            n_choice += 1
        if not segs:
            segs.append([])
        segs[-1].append(r)
    return segs


def _train_script_steps(root, namespace):
    """Exec the unmodified FunctionDefs get_inputs, gen_train_step, disc_train_step of train_script.py
    (with their @tf.function decorators) in ``namespace``; compiled with the real path and line numbers."""
    path = os.path.join(root, "train_script.py")
    tree = ast.parse(_read_lf(path), path)
    want = ("get_inputs", "gen_train_step", "disc_train_step")
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    if sorted(f.name for f in funcs) != sorted(want):
        raise RuntimeError("train_script.py: found %s" % [f.name for f in funcs])
    exec(compile(ast.Module(body=funcs, type_ignores=[]), path, "exec"), namespace)  # noqa: S102
    return namespace


def _event_scalars(logdir):
    """{tag: float} of the float scalar summaries in the event files of ``logdir``."""
    import tensorflow as tf
    out = {}
    for fn in sorted(os.listdir(logdir)):
        if "tfevents" not in fn:
            continue
        for ev in tf.compat.v1.train.summary_iterator(os.path.join(logdir, fn)):
            for val in ev.summary.value:
                if val.HasField("tensor") and val.tensor.dtype == tf.float32.as_datatype_enum:
                    arr = tf.make_ndarray(val.tensor)
                    if arr.size == 1:
                        out[val.tag] = float(arr.reshape(()))
                elif val.HasField("simple_value"):
                    out[val.tag] = float(val.simple_value)
    return out


def upstream_diff(atlasgan_dir):
    """Unified diff (n=3) of the LF-normalised pristine upstream files vs the vendored files, in VENDORED order."""
    from baselines.atlasgan.third_party import atlasgan_neeldey as VEND
    chunks = []
    for vend, upath in VEND.VENDORED.items():
        a = _read_lf(os.path.join(atlasgan_dir, upath)).splitlines(True)
        b = _read_lf(os.path.join(VENDOR_DIR, vend)).splitlines(True)
        for line in difflib.unified_diff(a, b, "a/" + upath, "b/baselines/atlasgan/third_party/atlasgan_neeldey/" + vend,
                                         n=3):
            chunks.append(line if line.endswith("\n") else line + "\n")
    return "".join(chunks)


def upstream_hash_mismatches(atlasgan_dir):
    from baselines.atlasgan.third_party import atlasgan_neeldey as VEND
    bad = []
    for rel, want in VEND.UPSTREAM_SHA256.items():
        p = os.path.join(atlasgan_dir, rel)
        if not os.path.isfile(p) or _sha256_lf(p) != want:
            bad.append(rel)
    return bad


def group_upstream(chk, atlasgan_dir=None, upstream_grid=UPSTREAM_GRID, **_):
    if not atlasgan_dir:
        chk.info("upstream equivalence", "skipped: no --atlasgan-dir (env ATLASGAN_DIR)")
        return
    import tensorflow as tf
    from baselines.atlasgan import model as M
    from baselines.atlasgan import steps as S
    from baselines.atlasgan import vxm_ops as V
    from baselines.atlasgan.third_party import atlasgan_neeldey as VEND
    from baselines.atlasgan.third_party.atlasgan_neeldey import discriminator_augmentations as VA
    from baselines.atlasgan.third_party.atlasgan_neeldey import losses as VL
    root = os.path.abspath(atlasgan_dir)
    grid = tuple(int(g) for g in upstream_grid)
    _check_upstream_grid(grid)
    bad = upstream_hash_mismatches(root)
    chk("U0 upstream files (LF sha256) == UPSTREAM_SHA256 (commit %s)" % VEND.UPSTREAM_COMMIT[:7], not bad,
        "%d files%s" % (len(VEND.UPSTREAM_SHA256), ", mismatch %s" % bad if bad else ""))
    t0 = time.time()
    with _upstream_modules(root, grid) as up:
        chk("U1 pristine upstream imported under TF %s with shims" % tf.__version__, True, "; ".join(up.shims))
        # U2 models: paper configuration, weights copied ours -> upstream
        tf.random.set_seed(33)  # reproducible initialisation (upstream rng_seed)
        inres = [grid[0], grid[1], grid[2], 1]
        g_o, d_o = M.build_generator(grid), M.build_discriminator(grid)
        g_u = up.networks.Generator(ch=32, atlas_model="ours", conditional=False, normreg=False, clip_bckgnd=True,
                                    initialization="default", n_condns=1, input_resolution=inres)
        d_u = up.networks.Discriminator(ch=64, conditional=False, sn_out=False, initialization="default", n_condns=1,
                                        input_resolution=inres)
        layout = all(len(a.weights) == len(b.weights) and
                     all(tuple(x.shape) == tuple(y.shape) for x, y in zip(a.weights, b.weights))
                     for a, b in ((g_o, g_u), (d_o, d_u)))
        g_u.set_weights(g_o.get_weights())
        d_u.set_weights(d_o.get_weights())
        chk("U2 paper-config G / D: weight lists equal (count, shapes), copied", layout,
            "grid %s, G %d weights / %d params, D %d weights / %d params" % (
                "x".join(map(str, grid)), len(g_o.weights), g_o.count_params(), len(d_o.weights), d_o.count_params()))
        # U3 forward, training=False
        rng = np.random.RandomState(7)
        img = tf.constant(rng.uniform(0, 1, (1,) + grid + (1,)).astype(np.float32))
        avg = tf.constant(rng.uniform(0, 1, (1,) + grid + (1,)).astype(np.float32))
        rels = [_rel(a, b) for a, b in zip(g_o([img, avg], training=False), g_u([img, avg], training=False))]
        rels.append(_rel(d_o(img, training=False), d_u(img, training=False)))
        chk("U3 forward training=False: G (4 outputs) and D == upstream", max(rels) <= 1e-5,
            "max rel %s" % ", ".join("%.1e" % r for r in rels))
        # U4 one training=True call each: outputs and all weights afterwards
        k0 = d_o.trainable_weights[0].numpy().copy()
        rels = [_rel(a, b) for a, b in zip(g_o([img, avg], training=True), g_u([img, avg], training=True))]
        rels.append(_rel(d_o(img, training=True), d_u(img, training=True)))
        wrel = max(_rel(a, b) for a, b in zip(g_o.weights + d_o.weights, g_u.weights + d_u.weights))
        moved = not np.array_equal(k0, d_o.trainable_weights[0].numpy())
        ms_o, ms_u = g_o.get_layer("mean_stream"), g_u.get_layer("mean_stream")
        chk("U4 one training=True call: G / D outputs == upstream", max(rels) <= 1e-6,
            "max rel %s" % ", ".join("%.1e" % r for r in rels))
        chk("U4 all weights afterwards (SN kernels + u, MeanStream) == upstream", wrel <= 1e-6 and moved and
            float(ms_o.count.numpy()[0]) == float(ms_u.count.numpy()[0]) == 2.0,
            "max rel %.1e, SN kernels changed %s, MeanStream count %s" % (wrel, moved, ms_o.count.numpy()))
        # U5 vxm_ops vs the bundled voxelmorph / neurite
        r5 = np.random.RandomState(8)
        vol = tf.constant(r5.normal(size=(2, 12, 14, 10, 2)).astype(np.float32))
        disp = tf.constant((2.5 * r5.normal(size=(2, 12, 14, 10, 3))).astype(np.float32))
        vel = tf.constant((0.8 * r5.normal(size=(2, 12, 14, 10, 3))).astype(np.float32))
        hdisp = tf.constant(r5.normal(size=(2, 6, 7, 5, 3)).astype(np.float32))
        I5 = tf.constant(r5.uniform(size=(2, 20, 22, 18, 1)).astype(np.float32))
        J5 = tf.constant((0.5 * I5.numpy() + 0.5 * r5.uniform(size=(2, 20, 22, 18, 1))).astype(np.float32))
        ul, uL = up.vxm_layers, up.vxm_losses
        res = [("SpatialTransformer", V.SpatialTransformer()([vol, disp]), ul.SpatialTransformer()([vol, disp])),
               ("VecInt(5)", V.VecInt(method="ss", int_steps=5)(vel), ul.VecInt(method="ss", int_steps=5)(vel)),
               ("RescaleTransform(2)", V.RescaleTransform(2.0)(hdisp), ul.RescaleTransform(2.0)(hdisp)),
               ("NCC(9).loss", V.NCC(win=[9] * 3).loss(I5, J5), uL.NCC(win=[9] * 3).loss(I5, J5)),
               ("NonSquareNCC(9).loss", V.NonSquareNCC(win=[9] * 3).loss(I5, J5),
                uL.NonSquareNCC(win=[9] * 3).loss(I5, J5)),
               ("Grad('l2').loss", V.Grad("l2").loss(None, disp), uL.Grad("l2").loss(None, disp)),
               ("Grad('l1').loss", V.Grad("l1").loss(None, disp), uL.Grad("l1").loss(None, disp))]
        mso, msu = V.MeanStreamOld(cap=100), up.ne_layers.MeanStream_old(cap=100)
        for i in range(3):
            xin = tf.constant(r5.normal(size=(1 + i % 2, 6, 7, 5, 3)).astype(np.float32))
            res.append(("MeanStream call %d" % (i + 1), mso(xin), msu(xin)))
        res.append(("MeanStream weights", np.concatenate([_np(w).ravel() for w in mso.weights]),
                    np.concatenate([_np(w).ravel() for w in msu.weights])))
        worst = max(res, key=lambda t: _rel(t[1], t[2]))
        chk("U5 vxm_ops == bundled voxelmorph / neurite (%d ops, <= 1e-5 rel)" % len(res),
            all(_rel(a, b) <= 1e-5 for _, a, b in res), "worst %s %.1e" % (worst[0], _rel(worst[1], worst[2])))
        # U6 losses
        r6 = np.random.RandomState(9)
        c6 = lambda *s, **k: tf.constant(r6.normal(size=s, **k).astype(np.float32))  # noqa: E731
        d_fake, d_real = c6(1, 2, 3, 2, 1), c6(1, 2, 3, 2, 1)
        disp_ms, disp_h = 0.1 * c6(1, 8, 12, 8, 3), 0.5 * c6(1, 8, 12, 8, 3)
        mov, fix, sharp = (tf.constant(r6.uniform(size=(1, 16, 24, 16, 1)).astype(np.float32)) for _ in range(3))
        step0 = tf.constant(0, tf.int64)
        worst6 = 0.0
        for reg, wts in (("NCC", [0.1, 1.0, 0.0]), ("NonSquareNCC", [0.1, 1.0, 0.0]), ("NCC", [0.1, 1.0, 0.05])):
            o = VL.generator_loss(d_fake, disp_ms, disp_h, mov, fix, step0, sharp, wts, start_step=0, reg_loss_type=reg)
            u = up.losses.generator_loss(d_fake, disp_ms, disp_h, mov, fix, step0, sharp, wts, start_step=0,
                                         reg_loss_type=reg)
            worst6 = max([worst6] + [_rel(a, b) for a, b in zip(o, u)])
        worst6 = max(worst6, _rel(VL.discriminator_loss(d_real, d_fake), up.losses.discriminator_loss(d_real, d_fake)))
        chk("U6 vendored generator_loss (NCC, NonSquareNCC, TV) / discriminator_loss == upstream", worst6 <= 1e-6,
            "max rel %.1e" % worst6)
        # U7 augmentation: ours (explicit draws) vs upstream (eager, tf.random.uniform queued)
        x7 = tf.constant(_ramp(SHAPE))
        s7 = D.translation_bounds(SHAPE)
        r7 = np.random.RandomState(10)
        sets = [tuple(int(v) for v in r7.randint(-s7[0], s7[0] + 1, 3)) for _ in range(6)]
        sets = [t for t in sets if any(t)][:2]
        n_ok = n_cmp = 0
        rt = up.aug.rand_translation
        up.aug.rand_translation = rt.python_function
        try:
            for t in sets:
                for lr_u in (0.3, 0.7):
                    for choice in range(4):
                        q = [np.array([lr_u], np.float32)] + [np.array([[v]], np.int32) for v in t]
                        with _queued_uniform(q) as used:
                            yu = up.aug.disc_augment.python_function(x7, tf.constant([choice], tf.int32),
                                                                     intensity_mods=False).numpy()
                        yo = VA.disc_augment(x7, tf.constant([choice], tf.int32), tf.constant([lr_u], tf.float32),
                                             tf.constant([list(t)], tf.int32)).numpy()
                        n_cmp += 1
                        n_ok += int(len(used) == 4 and np.array_equal(yu, yo))
        finally:
            up.aug.rand_translation = rt
        chk("U7 disc_augment == upstream (8 flip combinations x 2 shift sets, exact)", n_cmp == 16 and n_ok == 16,
            "%d/%d, shifts %s" % (n_ok, n_cmp, sets))
        # U8 one D step + one G step: ours (make_steps, explicit draws) vs train_script.py's own functions
        g_u.set_weights(g_o.get_weights())
        d_u.set_weights(d_o.get_weights())
        r8 = np.random.RandomState(11)
        tgt, real = (tf.constant(r8.uniform(0, 1, (1,) + grid + (1,)).astype(np.float32)) for _ in range(2))
        real_choice, fake_choice, lr_u, shifts = [3], [1], [0.7], [2, -3, 1]
        go_opt, do_opt = S.get_optimizers(1e-4, 0.5, 0.999, 1e-4, 0.5, 0.999)
        disc_step, gen_step = S.make_steps(g_o, d_o, go_opt, do_opt, loss_wts=(0.1, 1.0, 0.0), reg_loss="NCC",
                                           lambda_gp=5e-4, lazy_reg=1, start_step=0, batch_size=1)
        ta = time.time()
        lo = disc_step(tgt, avg, real, step0, tf.constant(real_choice, tf.int32), tf.constant(fake_choice, tf.int32),
                       tf.constant(lr_u, tf.float32), tf.constant([shifts], tf.int32))
        lo.update(gen_step(tgt, avg, step0))
        lo = {k: float(v) for k, v in lo.items()}
        t_ours = time.time() - ta
        gu_opt, du_opt = up.optimizers.get_optimizers(1e-4, 0.5, 0.999, 1e-4, 0.5, 0.999)
        logdir = tempfile.mkdtemp(prefix="atlasgan_selftest_tb_")
        try:
            writer = tf.summary.create_file_writer(logdir)
            ns = {"tf": tf, "np": np, "generator": g_u, "discriminator": d_u, "generator_optimizer": gu_opt,
                  "discriminator_optimizer": du_opt, "generator_loss": up.losses.generator_loss,
                  "discriminator_loss": up.losses.discriminator_loss, "disc_augment": up.aug.disc_augment,
                  "conditional": False, "batch_size": 1, "start_step": 0, "g_loss_wts": [0.1, 1.0, 0.0],
                  "reg_loss": "NCC", "lambda_gp": 5e-4, "lazy_reg": 1, "summary_writer": writer}
            _train_script_steps(root, ns)
            zc = tf.zeros((1, 1), tf.float32)
            ta = time.time()
            with _role_uniform(real_choice[0], fake_choice[0], lr_u[0], shifts) as roles:
                ns["disc_train_step"](tgt, avg, real, zc, zc, step0)
            ns["gen_train_step"](tgt, avg, zc, step0)
            t_up = time.time() - ta
            writer.flush()
            writer.close()
            lu = _event_scalars(logdir)
        finally:
            shutil.rmtree(logdir, ignore_errors=True)
        # TF traces a tf.function twice on a first call that creates variables (here the Adam slots), so
        # count the draws per trace: 2 flip choices + ONE left-right + 3 translations = 6 when disc_augment
        # is traced in it (shared by fakes and reals; separate draws would add 4 more), 2 on a cache hit.
        segs = _trace_segments(roles)
        first = ["choice", "choice", "lr", "shift", "shift", "shift"]
        shared = bool(segs) and segs[0] == first and all(
            s[:2] == ["choice", "choice"] and s.count("lr") <= 1 and s.count("shift") == 3 * s.count("lr") and
            len(s) == 2 + 4 * s.count("lr") for s in segs)
        chk("U8 upstream D step: exactly 6 random draws per trace (shared aug)", shared,
            "%d traces of disc_train_step, draws per trace %s" % (len(segs), [len(s) for s in segs]))
        # graph-mode summary tags carry the name scope of the cond branch, e.g. 'cond/total_losses/...'
        lrel = []
        for t, k in TB_TAGS.items():
            hit = [v for tag, v in lu.items() if tag == t or tag.endswith("/" + t)]
            if len(hit) == 1:
                lrel.append((k, _rel(np.float64(lo[k]), np.float64(hit[0]))))
        lworst = max(lrel, key=lambda kv: kv[1]) if lrel else ("none", float("inf"))
        chk("U8 step losses == upstream's logged losses (10 scalars, <= 1e-5 rel)",
            len(lrel) == len(TB_TAGS) and all(r <= 1e-5 for _, r in lrel),
            "%d found, worst %s %.1e; d_total %.5f g_total %.5f%s" % (
                len(lrel), lworst[0], lworst[1], lo["d_total"], lo["g_total"],
                "" if len(lrel) == len(TB_TAGS) else "; event tags %s" % sorted(lu)))
        vg = _vars_match(g_o.variables, g_u.variables)
        vd = _vars_match(d_o.variables, d_u.variables)
        slots = []
        for opt_o, opt_u, mo, mu in ((go_opt, gu_opt, g_o, g_u), (do_opt, du_opt, d_o, d_u)):
            for a, b in zip(mo.trainable_variables, mu.trainable_variables):
                for sl in ("m", "v"):
                    slots.append((opt_o.get_slot(a, sl), opt_u.get_slot(b, sl)))
        vs = _vars_match([a for a, _ in slots], [b for _, b in slots])
        its = (int(go_opt.iterations.numpy()), int(gu_opt.iterations.numpy()), int(do_opt.iterations.numpy()),
               int(du_opt.iterations.numpy()))
        chk("U8 all G / D variables, Adam slots (m, v), iterations == upstream",
            vg[0] and vd[0] and vs[0] and its == (1, 1, 1, 1),
            "G %d vars worst %.2f tol (%s), D %d worst %.2f, slots %d worst %.2f, iterations %s" % (
                vg[1], vg[2], vg[3], vd[1], vd[2], vs[1], vs[2], its))
        chk.info("U8 step wall times (first call, incl. tracing)", "ours D+G %.1f s, upstream D+G %.1f s" % (t_ours, t_up))
    chk.info("U1-U8 wall time", "%.1f s" % (time.time() - t0))
    # U9 UPSTREAM.diff current
    want = upstream_diff(root)
    have = _read_lf(DIFF_PATH) if os.path.isfile(DIFF_PATH) else None
    chk("U9 UPSTREAM.diff == diff of pristine vs vendored files (current)", have == want,
        "%d lines%s" % (want.count("\n"), "" if have == want else "; regenerate with --write-upstream-diff"))


def _check_upstream_grid(grid):
    if len(grid) != 3 or any(g % 16 or g <= t for g, t in zip(grid, TB_SLICES)):
        raise ValueError("--upstream-grid %s: 3 multiples of 16 above (80, 96, 70) needed" % (grid,))


# ------------------------------------------------------------------ group train
def train_args(export, run_dir, extra=()):
    """train_atlasgan.py arguments of the tiny run (TRAIN_ARGS) for ``export`` / ``run_dir``, plus ``extra``."""
    return ["--export-root", export, "--run-dir", run_dir] + TRAIN_ARGS + list(extra)


def tiny_run(tmp):
    """Train the tiny model of group train in ``tmp`` (fake npy export of baselines.aladdin.selftest with 4 train /
    2 val images at 32x48x32, 12 iterations on the CPU) -> its run dir (config.json, linear_average.npy,
    ckpt/ckpt-12, template_final.nii.gz); used by group predict."""
    from baselines.atlasgan import train_atlasgan
    export = os.path.join(tmp, "export")
    if not os.path.isfile(os.path.join(export, "export_manifest.csv")):
        make_fake_export(export, shape=SHAPE)
    run = os.path.join(tmp, "run_tiny")
    rc = train_atlasgan.main(train_args(export, run))
    if rc != 0:
        raise RuntimeError("tiny Atlas-GAN training failed with exit code %d" % rc)
    return run


def _jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _load_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _f(v, fmt="%.4f"):
    return "-" if v is None else fmt % v


def _quiet(fn, *args):
    """fn(*args) with stderr discarded (expected refusal messages)."""
    with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
        return fn(*args)


def _ckpt_compare(prefix_a, prefix_b):
    """Every saved tensor of two checkpoints except save_counter and the object graph -> (max |a - b|, worst key,
    number of tensors, number of optimizer slot tensors); inf when key sets, shapes or non-numeric values differ."""
    import tensorflow as tf
    skip = ("_CHECKPOINTABLE_OBJECT_GRAPH", "save_counter/")
    keys_a = sorted(k for k, _ in tf.train.list_variables(prefix_a) if not k.startswith(skip))
    keys_b = sorted(k for k, _ in tf.train.list_variables(prefix_b) if not k.startswith(skip))
    if keys_a != keys_b:
        return float("inf"), "key sets differ (%d vs %d)" % (len(keys_a), len(keys_b)), len(keys_a), 0
    ra, rb = tf.train.load_checkpoint(prefix_a), tf.train.load_checkpoint(prefix_b)
    worst, name = 0.0, ""
    for k in keys_a:
        a, b = np.asarray(ra.get_tensor(k)), np.asarray(rb.get_tensor(k))
        if a.shape != b.shape:
            return float("inf"), k, len(keys_a), 0
        if a.dtype.kind in "biuf":
            d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
        else:
            d = 0.0 if np.array_equal(a, b) else float("inf")
        if d > worst:
            worst, name = d, k
    return worst, name or "all bitwise equal", len(keys_a), sum(".OPTIMIZER_SLOT/" in k for k in keys_a)


def _gen_outside_tape_check():
    """One D step with gen_outside_tape == the default D step from identical weights and inputs (CPU) ->
    (max loss diff, max G / D variable diff, max D Adam slot diff, default losses)."""
    import tensorflow as tf
    from baselines.atlasgan import model as M
    from baselines.atlasgan import steps as S
    rng = np.random.RandomState(12)
    with tf.device("/CPU:0"):
        tf.random.set_seed(12)
        g1, d1 = M.build_generator(SHAPE, g_ch=4), M.build_discriminator(SHAPE, d_ch=4)
        g2, d2 = M.build_generator(SHAPE, g_ch=4), M.build_discriminator(SHAPE, d_ch=4)
        g2.set_weights(g1.get_weights())
        d2.set_weights(d1.get_weights())
        avg, _ = brain_like(rng, SHAPE)
        tgt, real, avg5 = (tf.constant(a[None, ..., None].astype(np.float32))
                           for a in (blob_image(rng, SHAPE), blob_image(rng, SHAPE), avg))
        draws = (tf.constant([2], tf.int32), tf.constant([1], tf.int32), tf.constant([0.7], tf.float32),
                 tf.constant([[1, -1, 2]], tf.int32))
        losses, d_opts = [], []
        for g, d, outside in ((g1, d1, False), (g2, d2, True)):
            g_opt, d_opt = S.get_optimizers(1e-4, 0.5, 0.999, 1e-4, 0.5, 0.999)
            disc_step, _ = S.make_steps(g, d, g_opt, d_opt, gen_outside_tape=outside)
            out = disc_step(tgt, avg5, real, tf.constant(0, tf.int64), *draws)
            losses.append({k: float(v) for k, v in out.items()})
            d_opts.append(d_opt)
        dl = max(abs(losses[0][k] - losses[1][k]) for k in losses[0])
        dv = max(float(np.abs(a.numpy() - b.numpy()).max())
                 for a, b in zip(g1.variables + d1.variables, g2.variables + d2.variables))
        ds = max(float(np.abs(d_opts[0].get_slot(a, s).numpy() - d_opts[1].get_slot(b, s).numpy()).max())
                 for a, b in zip(d1.trainable_variables, d2.trainable_variables) for s in ("m", "v"))
    return dl, dv, ds, losses[0]


def group_train(chk, tmp=None, **_):
    import tensorflow as tf
    from baselines.atlasgan import model as M
    from baselines.atlasgan import train_atlasgan as T
    from baselines.atlasgan.third_party.tfa import SpectralNormalization
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="atlasgan_selftest_train_")
    try:
        export = make_fake_export(os.path.join(tmp, "export"), shape=SHAPE)
        run_a, run_b = os.path.join(tmp, "run_a"), os.path.join(tmp, "run_b")
        ck_a, ck_b = os.path.join(run_a, "ckpt", "ckpt-12"), os.path.join(run_b, "ckpt", "ckpt-12")
        # straight run A
        ta = time.time()
        rc = T.main(train_args(export, run_a))
        chk("train: straight run A (12 iterations) exit 0 with done.json",
            rc == 0 and os.path.isfile(os.path.join(run_a, "done.json")), "rc %s, %.0f s" % (rc, time.time() - ta))
        recs = _jsonl(os.path.join(run_a, "metrics.jsonl"))
        trs = [r for r in recs if r.get("type") == "train"]
        vals = [r for r in recs if r.get("type") == "val"]
        vkeys = ("ncc", "dice", "fold_fwd_pct", "fold_inv_pct", "disp_fwd_mm", "disp_inv_mm", "template_std",
                 "template_grad", "mean_stream_abs", "mean_stream_count")
        ok_tr = [r["iteration"] for r in trs] == [3, 6, 9, 12] and all(
            r["g_total"] is not None and r["d_total"] is not None and r["nonfinite"] == 0 for r in trs)
        ok_val = [r["iteration"] for r in vals] == [6, 12] and all(r.get(k) is not None for r in vals for k in vkeys)
        chk("train: metrics train records at 3, 6, 9, 12 and val records at 6, 12 (finite)", ok_tr and ok_val,
            "val NCC %s, Dice %s, fold fwd %s %%" % ([_f(r.get("ncc")) for r in vals],
                                                    [_f(r.get("dice")) for r in vals],
                                                    [_f(r.get("fold_fwd_pct")) for r in vals]))
        files = ("config.json", "linear_average.npy", "linear_average.json", "linear_average.nii.gz",
                 "template/template_iter_0000006.nii.gz", "template/template_iter_0000012.nii.gz",
                 "template_final.nii.gz", "ckpt/state.json", "ckpt/ckpt-12.index", "ckpt/ckpt-9.index",
                 "ckpt_keep/ckpt-0000006.index", "ckpt_keep/ckpt-0000012.index")
        missing = [f for f in files if not os.path.isfile(os.path.join(run_a, f))]
        stale = [f for f in ("ckpt/ckpt-3.index", "ckpt/ckpt-6.index") if os.path.exists(os.path.join(run_a, f))]
        rows = D.read_rows(export, "train", shape=SHAPE)
        want = np.mean([np.load(r["image"]).astype(np.float64) for r in rows], 0)
        avg = np.load(os.path.join(run_a, "linear_average.npy")) if not missing else np.zeros(SHAPE, np.float32)
        e_avg = float(np.abs(avg - want).max())
        chk("train: run files; linear average == mean of the 4 training images; 2 checkpoints kept",
            not missing and not stale and e_avg <= 1e-6, "missing %s, stale %s, |avg - mean| %.1e" % (missing, stale, e_avg))
        # trained weights through the checkpoint (the restore path of predict_atlasgan.py)
        with tf.device("/CPU:0"):
            gen, disc = M.build_generator(SHAPE, g_ch=4), M.build_discriminator(SHAPE, d_ch=4)
            tf.train.Checkpoint(generator=gen, discriminator=disc).restore(ck_a).expect_partial()
        count = float(gen.get_layer("mean_stream").count.numpy()[0])
        vcounts = [r.get("mean_stream_count") for r in vals]
        chk("train: MeanStream count == 24 (2 x 12 iterations), unchanged by validation",
            count == 2.0 * TINY_ITERS and vcounts == [12.0, 24.0],
            "ckpt-12 count %s, val records (after validating) %s" % (count, vcounts))
        sig = []
        for layer in disc.layers:
            if isinstance(layer, SpectralNormalization):
                w = layer.layer.kernel.numpy().astype(np.float64)
                sig.append(float(np.linalg.svd(w.reshape(-1, w.shape[-1]), compute_uv=False)[0]))
        chk("train: spectral norms of the 4 SN discriminator kernels in [0.9, 1.1] (numpy SVD)",
            len(sig) == 4 and all(0.9 <= s <= 1.1 for s in sig), "sigma %s" % ["%.4f" % s for s in sig])
        # run B: --max-iters 6, then the identical command without it
        rc1 = T.main(train_args(export, run_b, ["--max-iters", "6"]))
        st = _load_json(os.path.join(run_b, "ckpt", "state.json"))
        chk("train: run B --max-iters 6: exit 0, state.json at ckpt-6, no done.json",
            rc1 == 0 and st.get("iteration") == 6 and st.get("path") == os.path.join("ckpt", "ckpt-6") and
            not os.path.exists(os.path.join(run_b, "done.json")), "rc %s, state %s" % (rc1, st.get("path")))
        rc2 = T.main(train_args(export, run_b))
        resumed = [r["iteration"] for r in _jsonl(os.path.join(run_b, "metrics.jsonl")) if r.get("type") == "resume"]
        chk("train: run B resumed at 6 by the command without --max-iters, finishes (exit 0, done.json)",
            rc2 == 0 and resumed == [6] and os.path.isfile(os.path.join(run_b, "done.json")),
            "rc %s, resume records at %s" % (rc2, resumed))
        if os.path.isfile(ck_a + ".index") and os.path.isfile(ck_b + ".index"):
            worst, key, n_keys, n_slots = _ckpt_compare(ck_a, ck_b)
            its = [int(tf.train.load_checkpoint(p).get_tensor("iteration/.ATTRIBUTES/VARIABLE_VALUE"))
                   for p in (ck_a, ck_b)]
        else:
            worst, key, n_keys, n_slots, its = float("inf"), "missing checkpoint", 0, 0, []
        n_train = len(gen.trainable_variables) + len(disc.trainable_variables)
        chk("train: resumed == uninterrupted: all of ckpt-12 (G, D, Adam slots, iteration) <= 1e-6",
            worst <= 1e-6 and n_slots == 2 * n_train and its == [TINY_ITERS] * 2,
            "max diff %.1e (%s), %d tensors, %d Adam slots, iteration %s" % (worst, key, n_keys, n_slots, its))
        # refusals
        rc3 = _quiet(T.main, train_args(export, run_b, ["--lr-g", "2e-4"]))
        chk("train: resume with changed settings (--lr-g 2e-4) refused (exit 2)", rc3 == 2, "rc %s" % rc3)
        run_c = os.path.join(tmp, "run_conditional")
        rc4 = _quiet(T.main, train_args(export, run_c, ["--conditional"]))
        chk("train: --conditional refused (exit 2), nothing written", rc4 == 2 and not os.path.exists(run_c),
            "rc %s" % rc4)
        # probe mode
        pj = os.path.join(tmp, "probe", "probe.json")
        run_p = os.path.join(tmp, "run_probe")
        rc5 = T.main(train_args(export, run_p, ["--probe-iters", "3", "--probe-json", pj]))
        pr = _load_json(pj)
        chk("train: probe mode (3 iterations): JSON status ok with step times, no run dir",
            rc5 == 0 and pr.get("status") == "ok" and pr.get("n_iters") == 3 and not os.path.exists(run_p) and
            all(pr.get(k) is not None for k in ("iter_s", "d_step_s", "g_step_s", "data_wait_s")),
            "rc %s, iter %s s (D %s s, G %s s)" % (rc5, _f(pr.get("iter_s"), "%.3f"), _f(pr.get("d_step_s"), "%.3f"),
                                                   _f(pr.get("g_step_s"), "%.3f")))
        # gen_outside_tape
        dl, dv, ds, lo = _gen_outside_tape_check()
        chk("train: gen_outside_tape D step == default D step (losses, G / D vars, Adam)", max(dl, dv, ds) <= 1e-6,
            "max diff losses %.1e, variables %.1e, slots %.1e; d_total %.5f" % (dl, dv, ds, lo["d_total"]))
    finally:
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ group predict
def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def _layout(out, dirs, moved=True):
    want = set(["atlas.nii.gz", "atlas_mean.nii.gz", "atlas_seg.nii.gz", "run_info.json"])
    sufs = ("_fwd.nii.gz", "_inv.nii.gz", "_moved.nii.gz", "_moved_seg.nii.gz") if moved else (
        "_fwd.nii.gz", "_inv.nii.gz", "_moved_seg.nii.gz")
    for d in dirs:
        want.update(d + suf for suf in sufs)
    have = set(os.listdir(out)) if os.path.isdir(out) else set()
    return want, have


_SINK = []


def _silent(fn, *args):
    """fn(*args) with stdout and stderr discarded. The sink stays open for the whole process: evaluation's main
    calls logging.basicConfig, whose root handler keeps the stream it was given (a closed file would make every
    later log record fail with 'I/O operation on closed file')."""
    if not _SINK:
        _SINK.append(open(os.devnull, "w"))
    with contextlib.redirect_stdout(_SINK[0]), contextlib.redirect_stderr(_SINK[0]):
        return fn(*args)


def group_predict(chk, tmp=None, **_):
    import nibabel as nib
    import tensorflow as tf
    from evaluation import evaluate as E
    from evaluation import fields as F
    from baselines.atlasgan import model as M
    from baselines.atlasgan import predict_atlasgan as P
    from baselines.atlasgan import vxm_ops as V
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="atlasgan_selftest_predict_")
    try:
        rng = np.random.RandomState(4)
        shape = SHAPE
        half = tuple(n // 2 for n in shape)
        vecint, rescale = V.VecInt(method="ss", int_steps=5), V.RescaleTransform(2.0)
        atlas0, lab0 = brain_like(rng, shape)
        proc, out = os.path.join(tmp, "processed"), os.path.join(tmp, "pred")
        known = []
        for i in range(4):
            # smooth half-resolution velocity (|v| max 1.5 half voxels = 3 voxels after the x2 rescale),
            # integrated like TemplateFields: inv = rescale(VecInt(+v)), fwd = rescale(VecInt(-v))
            vel = tf.constant(smooth_field(rng, half, 1.5)[None])
            inv_vox = rescale(vecint(vel)).numpy()[0]
            fwd_vox = rescale(vecint(-vel)).numpy()[0]
            known.append((inv_vox, fwd_vox))
            d = os.path.join(proc, "S%d_T1w" % i)
            os.makedirs(d)
            # subject = template pulled through inv (subject -> template), as the generator's moved template
            nib.save(nib.Nifti1Image(F.warp(atlas0, inv_vox, 1).astype(np.float32), np.eye(4)),
                     os.path.join(d, "image.nii.gz"))
            nib.save(nib.Nifti1Image(F.warp(lab0, inv_vox, 0).astype(np.int32), np.eye(4)),
                     os.path.join(d, "labels_dkt31aseg.nii.gz"))
        subs = P.find_subjects(proc, "dkt31aseg")
        info = P.run(subs, out, template=atlas0, field_fn=lambda i, img: known[i],
                     ckpt_info={"affine": np.eye(4).tolist(), "iteration": 0}, log=lambda *_: None)
        dirs = [s["dir"] for s in subs]
        want, have = _layout(out, dirs)
        chk("predict: files (4 subjects x 4 + atlas, atlas_mean, atlas_seg, run_info.json)", want == have,
            "%d files, missing %s, extra %s" % (len(have), sorted(want - have), sorted(have - want)))
        fwd = nib.load(os.path.join(out, "S1_T1w_fwd.nii.gz"))
        inv = nib.load(os.path.join(out, "S1_T1w_inv.nii.gz"))
        chk("predict: fwd / inv float32 [X, Y, Z, 3]",
            fwd.shape == shape + (3,) and inv.shape == shape + (3,) and fwd.get_data_dtype() == np.float32 and
            inv.get_data_dtype() == np.float32, "%s %s" % (fwd.shape, fwd.get_data_dtype()))
        e_inv = float(np.abs(np.asarray(inv.dataobj) - known[1][0]).max())
        e_fwd = float(np.abs(np.asarray(fwd.dataobj) - known[1][1]).max())
        chk("predict: inv / fwd files == known fields (mm = vox here)", max(e_inv, e_fwd) < 1e-6,
            "max %.1e / %.1e, |inv| max %.2f vox" % (e_inv, e_fwd, np.abs(known[1][0]).max()))
        at = np.asarray(nib.load(os.path.join(out, "atlas.nii.gz")).dataobj)
        chk("predict: atlas.nii.gz == template", np.array_equal(at, atlas0.astype(np.float32)), "")
        nccs = []
        for d in dirs:
            mv = np.asarray(nib.load(os.path.join(out, d + "_moved.nii.gz")).dataobj, np.float32)
            fv = np.asarray(nib.load(os.path.join(out, d + "_fwd.nii.gz")).dataobj, np.float32)
            m = interior(shape, fv, margin=4)
            nccs.append(_ncc(mv[m], atlas0[m]))
        chk("predict: moved_i vs template interior NCC > 0.98", min(nccs) > 0.98, "min %.4f" % min(nccs))
        mdiff = info.get("moved_tf_vs_scipy_max")
        chk("predict: moved TF SpatialTransformer vs scipy (interior) < 1e-4", mdiff is not None and mdiff < 1e-4,
            "max %.2e" % (mdiff if mdiff is not None else -1))
        cj = os.path.join(tmp, "check_convention.json")
        tpl = os.path.join(out, "{subject_dir}_%s.nii.gz")
        rc = _silent(E.main, ["check-convention", "--processed-dir", proc, "--n-subjects", "4", "--fwd", tpl % "fwd",
                              "--inv", tpl % "inv", "--moved", tpl % "moved", "--out", cj])
        js = _load_json(cj)
        best = js.get("best", {})
        rk = js.get("ranking", [{}, {}])
        chk("predict: check-convention exit 0, best xyz +++ mm unswapped, unambiguous",
            rc == 0 and js.get("unambiguous") is True and
            best == {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False},
            "rc %s, best %s, ncc %.4f vs second %.4f, identity %.4f" % (
                rc, best, rk[0].get("ncc", float("nan")), rk[1].get("ncc", float("nan")),
                js.get("identity_ncc", float("nan"))))
        ev = os.path.join(tmp, "eval")
        rc = _silent(E.main, ["run", "--processed-dir", proc, "--method", "atlasgan_selftest", "--fwd", tpl % "fwd",
                              "--inv", tpl % "inv", "--atlas", os.path.join(out, "atlas.nii.gz"),
                              "--atlas-seg", os.path.join(out, "atlas_seg.nii.gz"), "--components", "xyz",
                              "--signs", "+++", "--units", "mm", "--pairs", "2", "--forward-metrics", "--out", ev])
        rows = []
        if os.path.isfile(os.path.join(ev, "per_subject.csv")):
            with open(os.path.join(ev, "per_subject.csv")) as f:
                rows = list(csv.DictReader(f))
        fl = [float(r["forward_lncc"]) for r in rows if r.get("forward_lncc") not in (None, "")]
        chk("predict: evaluation run --pairs 2 --forward-metrics exit 0, forward_lncc present",
            rc == 0 and len(fl) == 4 and all(np.isfinite(fl)), "rc %s, forward_lncc %s" % (
                rc, ["%.4f" % x for x in fl]))
        chk("predict: forward_lncc (template warped by inv vs subject) > 0.95", len(fl) == 4 and min(fl) > 0.95,
            "min %.4f" % (min(fl) if fl else float("nan")))
        # real network path: the tiny trained checkpoint of group train through predict_atlasgan.main
        t0 = time.time()
        run_dir = tiny_run(os.path.join(tmp, "tiny"))
        t_train = time.time() - t0
        out2 = os.path.join(tmp, "pred_tiny")
        rc = _silent(P.main, ["--run-dir", run_dir, "--processed-dir", proc, "--out", out2, "--device", "cpu"])
        want, have = _layout(out2, dirs)
        ri = _load_json(os.path.join(out2, "run_info.json"))
        chk("predict main (tiny run, latest checkpoint, CPU): exit 0, same layout", rc == 0 and want == have,
            "rc %s, %d files, tiny training %.0f s" % (rc, len(have), t_train))
        cfg = _load_json(os.path.join(run_dir, "config.json"))
        avg = np.load(os.path.join(run_dir, "linear_average.npy"))
        with tf.device("/CPU:0"):
            gen = M.build_generator(shape, g_ch=cfg["arch"]["g_ch"])
            tf.train.Checkpoint(generator=gen).restore(os.path.join(run_dir, "ckpt", "ckpt-%d" % TINY_ITERS)
                                                       ).expect_partial()
            want_tpl = M.TemplateFields(gen).template(avg)
        at2 = np.asarray(nib.load(os.path.join(out2, "atlas.nii.gz")).dataobj) if rc == 0 else np.zeros(shape)
        e_t = float(np.abs(at2 - want_tpl).max())
        chk("predict main: atlas.nii.gz == TemplateFields.template(avg) of ckpt-12, iteration 12",
            e_t <= 1e-6 and ri.get("iteration") == TINY_ITERS and ri.get("network") == "checkpoint" and
            str(ri.get("checkpoint", "")).endswith("ckpt-%d" % TINY_ITERS),
            "max %.1e, iteration %s, %s" % (e_t, ri.get("iteration"), os.path.basename(str(ri.get("checkpoint")))))
        fl_ok = True
        for d in dirs:
            p = os.path.join(out2, d + "_fwd.nii.gz")
            fl_ok &= os.path.isfile(p) and bool(np.all(np.isfinite(np.asarray(nib.load(p).dataobj))))
        md2 = ri.get("moved_tf_vs_scipy_max")
        chk("predict main: fields finite, moved TF vs scipy (interior) < 1e-4", fl_ok and md2 is not None and md2 < 1e-4,
            "max %.2e, |fwd| mean %s mm" % (md2 if md2 is not None else -1,
                                            ["%.3f" % r["fwd_mean_mm"] for r in ri.get("per_subject", [])]))
        chk("predict main: affine mismatch vs training affine recorded as WARNING",
            any("training affine" in w for w in ri.get("warnings", [])), ri.get("warnings"))
        out3 = os.path.join(tmp, "pred_keep")
        keep = os.path.join(run_dir, "ckpt_keep", "ckpt-%07d" % 6)
        rc = _silent(P.main, ["--run-dir", run_dir, "--ckpt", keep, "--processed-dir", proc, "--out", out3,
                              "--device", "cpu", "--no-moved"])
        want, have = _layout(out3, dirs, moved=False)
        ri3 = _load_json(os.path.join(out3, "run_info.json"))
        chk("predict main --ckpt ckpt_keep/ckpt-0000006 --no-moved: iteration 6, no _moved files",
            rc == 0 and want == have and ri3.get("iteration") == 6, "rc %s, iteration %s, %d files" % (
                rc, ri3.get("iteration"), len(have)))
        bad = os.path.join(tmp, "processed_bad", "B0_T1w")
        os.makedirs(bad)
        nib.save(nib.Nifti1Image(np.zeros((32, 48, 30), np.float32), np.eye(4)), os.path.join(bad, "image.nii.gz"))
        rc_g = _silent(P.main, ["--run-dir", run_dir, "--processed-dir", os.path.dirname(bad), "--out",
                                os.path.join(tmp, "pred_bad"), "--device", "cpu"])
        rc_c = _silent(P.main, ["--run-dir", run_dir, "--ckpt", os.path.join(run_dir, "ckpt", "ckpt-999"),
                                "--processed-dir", proc, "--out", os.path.join(tmp, "pred_bad2"), "--device", "cpu"])
        chk("predict main: grid 32x48x30 != checkpoint grid and a missing --ckpt refused (exit 2)",
            rc_g == 2 and rc_c == 2 and not os.path.exists(os.path.join(tmp, "pred_bad")) and
            not os.path.exists(os.path.join(tmp, "pred_bad2")), "rc %s / %s" % (rc_g, rc_c))
    finally:
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


GROUP_FN = {"convention": group_convention, "ops": group_ops, "augment": group_augment, "upstream": group_upstream,
            "train": group_train, "predict": group_predict}


def run_groups(groups=GROUPS, device="auto", atlasgan_dir=None, upstream_grid=UPSTREAM_GRID):
    """Run the named groups; returns True when every check passed (a crash counts as a FAIL)."""
    for g in groups:
        if g not in GROUP_FN:
            raise ValueError("unknown group %r (groups: %s)" % (g, ", ".join(GROUPS)))
    tfenv.setup()
    chk = Checker()
    for g in groups:
        print("== group %s" % g, flush=True)
        t0 = time.time()
        try:
            with tfenv.device_scope(device):
                GROUP_FN[g](chk, device=device, atlasgan_dir=atlasgan_dir, upstream_grid=upstream_grid)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            chk("group %s ran without an exception" % g, False, "see traceback")
        chk.info("group %s wall time" % g, "%.1f s" % (time.time() - t0))
    return chk.ok


def _grid_arg(text):
    try:
        grid = tuple(int(v) for v in text.lower().split("x"))
        _check_upstream_grid(grid)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    return grid


def main(argv=None):
    p = argparse.ArgumentParser(description="Atlas-GAN baseline self-test (synthetic; TensorFlow 2.10)")
    p.add_argument("--groups", default=",".join(GROUPS), help="comma-separated subset of: " + ", ".join(GROUPS))
    p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--atlasgan-dir", default=os.environ.get("ATLASGAN_DIR") or None,
                   help="clone of https://github.com/neel-dey/Atlas-GAN at 4f30012 (default env ATLASGAN_DIR)")
    p.add_argument("--upstream-grid", type=_grid_arg, default=UPSTREAM_GRID,
                   help="grid of group upstream, e.g. 96x112x80 (default) or 160x192x160 (networks.py unmodified)")
    p.add_argument("--write-upstream-diff", action="store_true",
                   help="rewrite third_party/atlasgan_neeldey/UPSTREAM.diff from --atlasgan-dir, then exit")
    a = p.parse_args(argv)
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown or not groups:
        p.error("unknown group(s) %s (groups: %s)" % (", ".join(unknown) or "(none given)", ", ".join(GROUPS)))
    if a.write_upstream_diff:
        if not a.atlasgan_dir:
            p.error("--write-upstream-diff needs --atlasgan-dir (or env ATLASGAN_DIR)")
        bad = upstream_hash_mismatches(os.path.abspath(a.atlasgan_dir))
        if bad:
            print("refusing: %s differs from commit 4f30012 in %s" % (a.atlasgan_dir, bad), file=sys.stderr)
            return 1
        text = upstream_diff(os.path.abspath(a.atlasgan_dir))
        with open(DIFF_PATH, "w", newline="\n") as f:
            f.write(text)
        print("wrote %s (%d lines)" % (DIFF_PATH, text.count("\n")))
        return 0
    tfenv.setup()
    print("versions: %s" % tfenv.versions(), flush=True)
    ok = run_groups(groups, a.device, a.atlasgan_dir, a.upstream_grid)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
