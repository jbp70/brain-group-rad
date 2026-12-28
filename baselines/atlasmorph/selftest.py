"""Synthetic self-test of the AtlasMorph baseline (CPU; no data, no weights).

Groups (``--groups g1,g2``, default all):

  convention  vxm_to_canonical roles (fwd = neg_flow, inv = pos_flow) and mm scaling; a linear SVF
              v(x) = L (x - c) through the model's own integration layers gives pos ~ expm(L) and
              neg ~ expm(-L) (voxels, interior); the vendored SpatialTransformer(img, neg) /
              SpatialTransformer(atlas, pos) equal evaluation.fields.warp with the converted fwd /
              inv (proves roles, axis order, units); compose(fwd, inv) ~ 0 for a smooth SVF.
  losses      NCC / MSE / Grad sanity values, cross-entropy of one-hot / uniform probabilities,
              seg_ce (true-class probability, custom gradient) == the Keras form seg_ce_keras in value
              and gradient (eager with clipped / boundary probabilities vs a float64 reference, and in
              a tf.function through softmax + SharedVolumeWarp: d/dlogits, d/dflows),
              MeanStream state, output and gradient vs a numpy reference, SharedVolumeWarp (recompute
              default and plain, eager and in a tf.function) == SpatialTransformer on the broadcast copy
              (values, logits and flows gradients), softmax of the initial logits ~ the initial label
              frequencies, LossConfig defaults.
  upstream    only with --upstream-dir <dir with clones voxelmorph/, neurite/, pystrum/ at the
              pinned commits>: upstream TemplateCreation vs the vendored one (weight names / shapes,
              forward outputs, MeanStream state), NCC / MSE / Grad, and one training step: upstream
              compiled with the loss list of scripts/train_template.py (compiled_loss, gradients,
              train_on_batch) vs our loss terms; plus INFO lines from subprocesses that run the
              upstream script's TF1 graph mode (disable_eager_execution) as written and, if that
              fails, with tf.compat.v1.experimental.output_all_intermediates(True), and report the
              MeanStream count after 2 train_on_batch calls. An upstream ImportError is an INFO skip.
  train       tiny training on a fake npy export: straight run, --max-iters + resume == uninterrupted
              (every checkpoint variable), template / label template / MeanStream changed, val
              records, atlas files, config-mismatch refusal, --seg-weight 0, probe JSON.
  predict     4 synthetic subjects = SpatialTransformer(brain-like template, pos_i) from known SVFs
              (~3 vox) with nearest-warped labels; predict_atlasmorph.run with the true fields: file
              layout, inv / fwd files == known pos / neg flows, atlas == template, moved vs template
              NCC, VoxelMorph moved vs scipy warp, evaluation check-convention (best xyz +++ mm,
              unswapped, unambiguous), evaluation run --pairs 2 --forward-metrics (forward_lncc);
              then the tiny trained checkpoint through predict_atlasmorph.main (same layout, template
              restored, training-affine WARNING) and a refused grid mismatch (exit 2).

    python baselines/atlasmorph/selftest.py --device cpu [--upstream-dir <clones>] [--groups convention,losses]
Prints one PASS/FAIL/INFO line per check and 'SELF-TEST PASSED' (exit 0) or 'SELF-TEST FAILED' (exit 1).
"""
import argparse
import contextlib
import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import types

import numpy as np
from scipy import linalg, ndimage

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402
from baselines.atlasmorph import config as CFG  # noqa: E402
from baselines.atlasmorph import convert as C  # noqa: E402

GROUPS = ("convention", "losses", "upstream", "train", "predict")
SHAPE = (32, 48, 32)  # divisible by 16 (four 2x pooling levels)
TRAIN_ARGS = ["--shape", "32x48x32", "--batch-size", "2", "--iters", "12", "--val-every", "6", "--ckpt-every", "3",
              "--init-n", "4", "--num-workers", "0"]
MANIFEST_COLUMNS = ["dataset", "subject_dir", "subject", "session", "contrast", "split", "npy_dir", "levels",
                    "shape", "image_dtype", "labels", "label_dtypes", "label_levels", "label_luts", "mask",
                    "missing_optional_labels", "image_l1", "shape_l1", "labels_l1", "spacing_l1", "affine_l1",
                    "world_center_l1"]
GRAPH_PROBE_TIMEOUT_S = 1200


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


def _tf():
    import tensorflow as tf
    from baselines.atlasmorph import core
    return tf, core


# ------------------------------------------------------------------ synthetic data
def smooth_field(rng, shape, amp_vox, sigma=5.0):
    """Smooth random voxel displacement [X, Y, Z, 3] with max |component| = amp_vox."""
    f = np.stack([ndimage.gaussian_filter(rng.normal(size=shape), sigma, mode="wrap") for _ in range(3)], -1)
    return (f * (amp_vox / np.abs(f).max())).astype(np.float32)


def blob_image(rng, shape, n=20):
    """Smooth blob image in [0, 1]."""
    xx = np.indices(shape).astype(np.float32)
    img = np.zeros(shape, np.float32)
    for _ in range(n):
        c = rng.uniform(4, np.array(shape) - 4)
        s = rng.uniform(2.0, 5.0)
        img += np.exp(-((xx - c[:, None, None, None]) ** 2).sum(0) / (2 * s * s)).astype(np.float32)
    return img / img.max()


def brain_like(rng, shape):
    """Textured image in [0, 1], zero outside an ellipsoid (like a skull-stripped brain), and labels
    1..4 inside (quantiles of its smooth part), 0 outside."""
    xx = np.indices(shape).astype(np.float32)
    c = (np.array(shape, np.float32) - 1) / 2.0
    r = np.sqrt((((xx - c[:, None, None, None]) / (0.38 * np.array(shape))[:, None, None, None]) ** 2).sum(0))
    mask = r < 1.0
    smooth = blob_image(rng, shape, 40)
    tex = ndimage.gaussian_filter(rng.uniform(size=shape), 1.0)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    img = (0.6 * smooth + 0.4 * tex) * mask
    img = (img / img.max()).astype(np.float32)
    q = np.quantile(smooth[mask], [0.25, 0.5, 0.75])
    lab = ((np.digitize(smooth, q) + 1) * mask).astype(np.int32)
    return img, lab


def interior(shape, disp, margin=2):
    """Voxels >= margin from the border whose sample point x + disp stays >= 1 voxel inside."""
    shape = np.asarray(shape)
    g = np.moveaxis(np.indices(tuple(shape)), 0, -1).astype(np.float32)
    m = np.all((g >= margin) & (g <= shape - 1 - margin), -1)
    s = g + disp
    return m & np.all((s >= 1) & (s <= shape - 2), -1)


def make_fake_export(root, shape=SHAPE, n_train=4, n_val=2, seed=0):
    """Fake npy export: export_manifest.csv (real column names) + <dataset>/<case>/{image,
    labels_train18}.npy; images = a blob image warped by random smooth fields, labels 0..4."""
    rng = np.random.RandomState(seed)
    base = blob_image(rng, shape, 25)
    lab0 = np.digitize(base, np.quantile(base, [0.5, 0.7, 0.85, 0.95])).astype(np.uint8)
    half = (np.array(shape) - 1) / 2.0
    affine = "1 0 0 %g 0 1 0 %g 0 0 1 %g 0 0 0 1" % tuple(-half)
    rows = []
    for i in range(n_train + n_val):
        d = smooth_field(rng, shape, 2.0)
        img = np.clip(F.warp(base, d, 1), 0, 1).astype(np.float32)
        lab = F.warp(lab0, d, 0).astype(np.uint8)
        case = "case%03d" % i
        cdir = os.path.join(root, "lumir_ants", case)
        os.makedirs(cdir)
        np.save(os.path.join(cdir, "image.npy"), img)
        np.save(os.path.join(cdir, "labels_train18.npy"), lab)
        row = dict.fromkeys(MANIFEST_COLUMNS, "")
        row.update(dataset="lumir_ants", subject_dir=case, subject=case, contrast="T1w",
                   split="train" if i < n_train else "val", npy_dir="lumir_ants/" + case, levels="1",
                   shape="x".join(map(str, shape)), image_dtype="float32", labels="train18",
                   image_l1="image.npy", shape_l1="x".join(map(str, shape)),
                   labels_l1="labels_train18.npy;labels_synthfine.npy", spacing_l1="1 1 1", affine_l1=affine,
                   world_center_l1="0 0 0")
        rows.append(row)
    with open(os.path.join(root, "export_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return root


def train_args(export, run_dir, device="cpu", extra=()):
    return ["--export-root", export, "--run-dir", run_dir, "--device", device] + TRAIN_ARGS + list(extra)


def tiny_checkpoint(tmp, device="cpu"):
    """Train the tiny model of the train group in ``tmp`` (fake export + 12 iterations) and return
    its checkpoint directory <run>/ckpt (config.json is in the parent)."""
    from baselines.atlasmorph import train_atlasmorph
    export = make_fake_export(os.path.join(tmp, "export"))
    run = os.path.join(tmp, "run_tiny")
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        rc = train_atlasmorph.main(train_args(export, run, device))
    if rc != 0:
        raise RuntimeError("tiny training failed with exit code %d" % rc)
    return os.path.join(run, "ckpt")


def _ckpt_values(prefix):
    """{key: numpy value} of every variable in a TF checkpoint (object graph excluded)."""
    import tensorflow as tf
    r = tf.train.load_checkpoint(prefix)
    return {k: r.get_tensor(k) for k in r.get_variable_to_shape_map() if k != "_CHECKPOINTABLE_OBJECT_GRAPH"}


def _max_rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-30))


# ------------------------------------------------------------------ group convention
def group_convention(chk, device="cpu", **_):
    tf, core = _tf()
    from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_layers as VXL
    tf.keras.utils.set_random_seed(0)
    rng = np.random.RandomState(0)
    shape = SHAPE
    # (a) conversion roles and units
    pos = rng.normal(0, 1, shape + (3,)).astype(np.float32)
    neg = rng.normal(0, 1, shape + (3,)).astype(np.float32)
    cv = C.vxm_to_canonical(pos[None], neg, (1.0, 2.0, 3.0))
    chk("convert: fwd = neg_flow, inv = pos_flow (voxels, [1, ...] accepted)",
        np.array_equal(cv["fwd_vox"], neg) and np.array_equal(cv["inv_vox"], pos), "")
    sp = np.array([1.0, 2.0, 3.0], np.float32)
    chk("convert: mm = voxels x spacing of the axis",
        np.allclose(cv["fwd_mm"], neg * sp) and np.allclose(cv["inv_mm"], pos * sp), "spacing 1, 2, 3")
    chk("convert: CONVENTION_FLAGS == --components xyz --signs +++ --units mm",
        C.CONVENTION_FLAGS == "--components xyz --signs +++ --units mm", C.CONVENTION_FLAGS)

    model = core.AtlasMorphModel(shape, n_classes=0)
    # (b) linear SVF v(x) = L (x - c) through the model's own resize / integrate / rescale layers
    L = rng.normal(size=(3, 3))
    L *= 0.05 / np.linalg.norm(L, 2)
    c = (np.array(shape, np.float64) - 1) / 2.0
    g = np.moveaxis(np.indices(shape), 0, -1).astype(np.float64)
    v = ((g - c) @ L.T).astype(np.float32)
    pos_t, neg_t = model.integrate_model(v[None])
    m = np.all((g >= 4) & (g <= np.array(shape) - 5), -1)
    for name, got, M, sign in (("pos", pos_t.numpy()[0], linalg.expm(L), "+"),
                               ("neg", neg_t.numpy()[0], linalg.expm(-L), "-")):
        want = (g - c) @ M.T + c - g
        err = float(np.abs(got - want)[m].max())
        chk("linear SVF: %s map == expm(%sL) (interior, voxels)" % (name, sign), err < 0.05,
            "max %.2e vox, |disp| max %.2f" % (err, float(np.abs(want[m]).max())))
    # (c) the vendored warps == evaluation.fields.warp with the converted fields
    vv = smooth_field(rng, shape, 2.0)
    pos_t, neg_t = model.integrate_model(vv[None])
    cv = C.vxm_to_canonical(pos_t.numpy(), neg_t.numpy())
    img = blob_image(rng, shape)
    st = VXL.SpatialTransformer(interp_method="linear", fill_value=None)
    x5 = tf.constant(img[None, ..., None])
    mv = st([x5, neg_t]).numpy()[0, ..., 0]
    at = st([x5, pos_t]).numpy()[0, ..., 0]
    for name, a, disp in (("SpatialTransformer(img, neg) == F.warp(img, fwd)", mv, cv["fwd_vox"]),
                          ("SpatialTransformer(atlas, pos) == F.warp(atlas, inv)", at, cv["inv_vox"])):
        mm = interior(shape, disp)
        err = float(np.abs(a - F.warp(img, disp, 1))[mm].max())
        chk(name + " (interior)", err < 1e-4 and mm.mean() > 0.5,
            "max %.2e, %.0f %% voxels, |disp| max %.2f" % (err, 100 * mm.mean(), float(np.abs(disp).max())))
    # (d) inverse consistency of the network's own integrated pair for a smooth SVF
    e = F.norm_mm(F.compose(cv["fwd_vox"], cv["inv_vox"]), (1, 1, 1))
    mm = interior(shape, cv["fwd_vox"], margin=6)
    chk("|compose(fwd, inv)| interior mean < 0.1 vox", e[mm].mean() < 0.1,
        "mean %.3f max %.3f" % (e[mm].mean(), e[mm].max()))


# ------------------------------------------------------------------ group losses
def _seg_ce_checks(chk, tf, core, rng):
    """core.seg_ce (true-class probability, custom gradient) vs the Keras form core.seg_ce_keras:
    (a) eager, probabilities with clipped (< eps, > 1 - eps) and boundary (== eps, == 1 - eps) entries:
    value, and d/dy_seg per entry against the float32 scale of its two terms g / S and g / q_y;
    (b) in a tf.function (the training path) through softmax + SharedVolumeWarp, with a vanished class
    and a saturated background: value, d/dlogits, d/dflows."""
    n_c = CFG.N_CLASSES
    eps = np.float32(1e-7)  # tf.keras.backend.epsilon()
    hi = np.float32(1) - eps
    # (a) direct probabilities, labels incl. background; planted values at the true class and at another class
    z = rng.normal(0, 3, (2, 8, 8, 8, n_c))
    p = np.exp(z - z.max(-1, keepdims=True))
    p = (p / p.sum(-1, keepdims=True)).astype(np.float32)
    lab = rng.randint(0, n_c, p.shape[:-1])
    pf, lf = p.reshape(-1, n_c), lab.reshape(-1)  # views
    planted = np.array([0.0, 5e-8, eps, 2e-7, 0.5, hi, 1.0, 1.0000001], np.float32)
    k = len(planted)
    for i, v in enumerate(planted):
        pf[i, lf[i]] = v
        pf[k + i, (lf[k + i] + 1) % n_c] = v
    y = tf.constant(p)
    lt = tf.constant(lab.astype(np.uint8))
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(y)
        new = 0.2 * core.seg_ce(lt, y)  # the training weight: the custom gradient must use the upstream gradient
        ref = 0.2 * core.seg_ce_keras(lt, y)
    gn = tape.gradient(new, y).numpy().astype(np.float64)
    gr = tape.gradient(ref, y).numpy().astype(np.float64)
    del tape
    q = np.clip(p.astype(np.float64), eps, hi)
    s = q.sum(-1, keepdims=True)
    qy = np.take_along_axis(q, lab[..., None], -1)
    m = (p >= eps) & (p <= hi)
    is_y = np.arange(n_c) == lab[..., None]
    g = 0.2 / lab.size
    scale = m * g / s + (m & is_y) * g / qy
    exact = m * g / s - (m & is_y) * g / qy
    nz = scale > 0

    def rel_err(a, b):
        return float((np.abs(a - b)[nz] / scale[nz]).max())

    err, err_new, err_ref = rel_err(gn, gr), rel_err(gn, exact), rel_err(gr, exact)
    zeros_same = np.array_equal(gn == 0, ~nz) and np.array_equal(gr == 0, ~nz)
    v64 = 0.2 * float(np.mean(np.log(s) - np.log(qy)))
    rv = abs(float(new) - float(ref)) / abs(float(ref))
    rv64 = abs(float(new) - v64) / abs(v64)
    chk("seg_ce (true class) == Keras sparse CE: value and d/dy_seg incl. clipped / boundary probabilities",
        rv <= 1e-6 and rv64 <= 1e-6 and max(err, err_new, err_ref) <= 1e-5 and zeros_same,
        "value %.7f vs %.7f (rel %.1e; float64 rel %.1e); grad max diff of the term scale %.1e (vs float64: "
        "seg_ce %.1e, Keras %.1e); zero entries equal %s (%d of %d clipped)"
        % (float(new), float(ref), rv, rv64, err, err_new, err_ref, zeros_same, int((~m).sum()), m.size))
    # (b) tf.function through softmax + SharedVolumeWarp; class 5 vanishes in x < 7 (p ~ 1e-18), background
    # saturates in x >= 9 (p == 1); true class = 5 / 0 in the inner parts of those slabs
    shape_b = (16, 16, 16)
    zl = rng.normal(0, 2, (1,) + shape_b + (n_c,)).astype(np.float32)
    zl[0, :7, ..., 5] -= 40.0
    zl[0, 9:, ..., 0] += 40.0
    logits = tf.Variable(zl)
    flows = tf.constant(np.stack([smooth_field(rng, shape_b, 1.0) for _ in range(2)]))
    lab_b = rng.randint(0, n_c, (2,) + shape_b)
    lab_b[:, 2:5] = 5
    lab_b[:, 11:14] = 0
    lab_bt = tf.constant(lab_b.astype(np.uint8))
    sv = core.SharedVolumeWarp()

    def run(fn):
        @tf.function
        def f():
            with tf.GradientTape() as tape:
                tape.watch(flows)
                yb = sv([tf.nn.softmax(logits, -1), flows])
                loss = 0.2 * fn(lab_bt, yb)
            gl, gfl = tape.gradient(loss, [logits, flows])
            return loss, gl, gfl, yb
        return [t.numpy() for t in f()]

    ln, gln, gfn, yb = run(core.seg_ce)
    lr, glr, gfr, _ = run(core.seg_ce_keras)
    n_low, n_high = int((yb < eps).sum()), int((yb > hi).sum())
    rv = abs(float(ln) - float(lr)) / abs(float(lr))
    rl, rf = _max_rel(gln, glr), _max_rel(gfn, gfr)
    chk("seg_ce == Keras sparse CE in a tf.function via softmax + SharedVolumeWarp: value, d/dlogits, d/dflows",
        rv <= 1e-6 and rl <= 1e-5 and rf <= 1e-5 and n_low > 0 and n_high > 0,
        "value %.7f vs %.7f (rel %.1e), grad max rel %.1e / %.1e, warped entries < eps %d, > 1 - eps %d"
        % (float(ln), float(lr), rv, rl, rf, n_low, n_high))


def group_losses(chk, device="cpu", **_):
    tf, core = _tf()
    from baselines.atlasmorph.third_party.voxelmorph_tf import ne_layers as NL
    from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_layers as VXL
    from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_losses as VL
    tf.keras.utils.set_random_seed(1)
    rng = np.random.RandomState(1)
    shape = SHAPE
    x = tf.constant(rng.uniform(0, 1, (2,) + shape + (1,)).astype(np.float32))
    a = VL.NCC().loss(x, x).numpy()
    cc = VL.NCC().ncc(x, 2.0 * x + 1.0).numpy()
    win = 4  # half of the 9-voxel window: no zero padding inside this margin
    inner = cc[:, win:-win, win:-win, win:-win]
    chk("NCC(x, x) == -1 and NCC(x, 2x + 1) == -1 (cc map, windows without padding)",
        np.abs(a + 1).max() < 1e-4 and np.abs(inner - 1).max() < 1e-4,
        "%.6f, cc %.6f..%.6f" % (a.mean(), inner.min(), inner.max()))
    chk("MSE(x, x) == 0", float(VL.MSE().loss(x, x)) == 0.0, "")
    gc = VL.Grad("l2", loss_mult=2).loss(None, tf.fill((1,) + shape + (3,), 0.3)).numpy()
    A = rng.normal(0, 0.1, (3, 3))
    grid = np.moveaxis(np.indices(shape), 0, -1).astype(np.float64)
    lin = tf.constant((grid @ A.T + 0.5)[None].astype(np.float32))
    gl = float(VL.Grad("l2", loss_mult=2).loss(None, lin).numpy()[0])
    want = 2.0 * float((A ** 2).sum()) / 9.0
    chk("Grad('l2', loss_mult=2): constant == 0, linear field == 2 |A|_F^2 / 9",
        float(np.abs(gc).max()) == 0.0 and abs(gl - want) <= 1e-5 * want, "%.6g vs %.6g" % (gl, want))
    # cross-entropy of probabilities (Keras: clipped to [1e-7, 1 - 1e-7], background included)
    n_c = CFG.N_CLASSES
    lab = rng.randint(0, n_c, (2, 8, 8, 8))
    onehot = np.eye(n_c, dtype=np.float32)[lab]
    ce1 = float(core.seg_ce(tf.constant(lab.astype(np.uint8)), tf.constant(onehot)))
    ce2 = float(core.seg_ce(tf.constant(lab.astype(np.uint8)), tf.constant(np.full(onehot.shape, 1.0 / n_c, np.float32))))
    chk("cross-entropy: one-hot probabilities ~ 0, uniform == log %d" % n_c,
        ce1 < 1e-5 and abs(ce2 - np.log(n_c)) < 1e-5, "%.2e, %.6f vs %.6f" % (ce1, ce2, np.log(n_c)))
    _seg_ce_checks(chk, tf, core, rng)
    # MeanStream: state and output after 3 calls vs numpy, gradient w.r.t. the current batch
    cap = 5.0
    ms = NL.MeanStream(cap=cap)
    ref_mean, ref_count = np.zeros((4, 5, 6, 3)), 0.0
    ok, grad_ok, info = True, True, []
    for bs in (2, 3, 2):
        xb = rng.normal(size=(bs, 4, 5, 6, 3)).astype(np.float32)
        xt = tf.constant(xb)
        with tf.GradientTape() as tape:
            tape.watch(xt)
            out = ms(xt, training=True)
            obj = tf.reduce_sum(out[0])
        gx = tape.gradient(obj, xt).numpy()
        new_count = ref_count + bs
        alpha = bs / min(new_count, cap)
        ref_mean = ref_mean * (1 - alpha) + xb.mean(0) * alpha
        ref_count = new_count
        ref_out = min(1.0, ref_count / cap) * ref_mean
        mean_v, count_v = [w.numpy() for w in ms.weights]
        ok &= (np.abs(mean_v - ref_mean).max() < 1e-5 and float(count_v[0]) == ref_count and
               np.abs(out.numpy() - ref_out[None]).max() < 1e-5 and out.shape[0] == bs)
        g_want = alpha * min(1.0, ref_count / cap) / bs
        grad_ok &= np.abs(gx - g_want).max() < 1e-6
        info.append("count %g grad %.4f" % (ref_count, float(gx.mean())))
    chk("MeanStream (cap 5): mean / count / output after 3 calls == numpy", ok, ", ".join(info))
    chk("MeanStream gradient w.r.t. the batch == alpha min(1, count/cap) / B", grad_ok, "")
    # SharedVolumeWarp (recompute default and plain) == SpatialTransformer on the broadcast copy: values and
    # the gradients w.r.t. the logits and the flows, eager and in a tf.function (the training path)
    nc5 = 5
    logits = tf.Variable(rng.normal(size=(1,) + shape + (nc5,)).astype(np.float32))
    flows = tf.constant(np.stack([smooth_field(rng, shape, 2.5) for _ in range(2)]))
    wgt = tf.constant(rng.normal(size=(2,) + shape + (nc5,)).astype(np.float32))
    st = VXL.SpatialTransformer(interp_method="linear", fill_value=None)
    warps = (("recompute", core.SharedVolumeWarp()), ("plain", core.SharedVolumeWarp(recompute=False)),
             ("broadcast", lambda xs: st([tf.tile(xs[0], [2, 1, 1, 1, 1]), xs[1]])))

    def warp_grads(fn):
        with tf.GradientTape() as tape:
            tape.watch(flows)
            y = fn([tf.nn.softmax(logits, -1), flows])
            obj = tf.reduce_sum(y * wgt)
        gl, gfl = tape.gradient(obj, [logits, flows])
        return y, gl, gfl

    res = {}
    for name, fn in warps:
        res[name] = [t.numpy() for t in warp_grads(fn)]
        res[name + "_graph"] = [t.numpy() for t in tf.function(lambda fn=fn: warp_grads(fn))()]
    ref = res["broadcast"]
    worst = dict((k, max(_max_rel(a, b) for a, b in zip(v, ref))) for k, v in res.items() if k != "broadcast")
    chk("SharedVolumeWarp (recompute default / plain, eager / tf.function) == SpatialTransformer(broadcast copy): "
        "values, d/dlogits, d/dflows", max(worst.values()) <= 1e-5 and core.SharedVolumeWarp().recompute,
        ", ".join("%s max rel %.1e" % kv for kv in sorted(worst.items())))
    # softmax of the initial logits ~ the initial label frequencies (real set_templates path)
    labs = [rng.randint(0, 5, shape).astype(np.uint8) for _ in range(4)]
    counts = np.stack([sum((lb == k) for lb in labs) for k in range(CFG.N_CLASSES)], -1)
    p0 = (counts / 4.0).astype(np.float32)
    model = core.AtlasMorphModel(shape, n_classes=CFG.N_CLASSES)
    model.set_templates(np.zeros(shape, np.float32), p0)
    q = model.seg_prob()
    dq = float(np.abs(q - p0).max())
    chk("softmax(initial logits) ~ initial probabilities (max |diff| < 0.02, same argmax)",
        dq < 0.02 and np.array_equal(np.argmax(q, -1), np.argmax(p0, -1)), "max |diff| %.4f" % dq)
    tmpl = model.template()
    chk("model: set_templates / template() round trip, label template shape", tmpl.shape == shape and
        np.abs(tmpl).max() == 0.0 and q.shape == shape + (CFG.N_CLASSES,), "%s %s" % (tmpl.shape, q.shape))
    cfg = CFG.LossConfig()
    chk("LossConfig defaults == plan D3 (mse, 20, 0.2, 0.1, 1)",
        (cfg.image_loss, cfg.image_weight, cfg.seg_weight, cfg.mean_weight, cfg.grad_weight) ==
        ("mse", 20.0, 0.2, 0.1, 1.0), cfg.as_dict())


# ------------------------------------------------------------------ group upstream
@contextlib.contextmanager
def _upstream_modules(upstream_dir):
    """Import upstream voxelmorph and neurite (+ pystrum) from <upstream_dir>/{voxelmorph,neurite,
    pystrum} with stubs for the absent optional modules tqdm (tqdm, tqdm_notebook) and skimage /
    skimage.measure; restore sys.modules, sys.path and MPLBACKEND afterwards. Yields (vxm, ne)."""
    root = os.path.abspath(upstream_dir)
    roots = []
    for name in ("voxelmorph", "neurite", "pystrum"):
        r = os.path.join(root, name)
        if not os.path.isfile(os.path.join(r, name, "__init__.py")):
            raise ImportError("%s has no %s/%s/__init__.py (clone of the upstream repository)" % (root, name, name))
        roots.append(r)
    prefixes = ("voxelmorph", "neurite", "neuron", "pystrum", "tqdm", "skimage")

    def mine(n):
        return n.split(".")[0] in prefixes

    saved = dict((n, sys.modules.pop(n)) for n in [n for n in list(sys.modules) if mine(n)])
    saved_path = list(sys.path)
    saved_mpl = os.environ.get("MPLBACKEND")
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        try:
            importlib.import_module("tqdm")
        except ImportError:
            tq = types.ModuleType("tqdm")
            tq.tqdm = tq.tqdm_notebook = lambda iterable=None, *a, **k: iterable
            sys.modules["tqdm"] = tq
        try:
            importlib.import_module("skimage.measure")
        except ImportError:
            sk = types.ModuleType("skimage")
            sk.measure = types.ModuleType("skimage.measure")
            sys.modules["skimage"] = sk
            sys.modules["skimage.measure"] = sk.measure
        sys.path[:0] = roots
        vxm = importlib.import_module("voxelmorph")
        ne = importlib.import_module("neurite")
        yield vxm, ne
    finally:
        sys.path[:] = saved_path
        for n in [n for n in list(sys.modules) if mine(n)]:
            del sys.modules[n]
        sys.modules.update(saved)
        if saved_mpl is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = saved_mpl


def _upstream_checks(chk, tf, core, vxm):
    from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_losses as VL
    tf.keras.utils.set_random_seed(3)
    rng = np.random.RandomState(2)
    shape = SHAPE
    up = vxm.networks.TemplateCreation(shape, nb_unet_features=[list(CFG.ENC_NF), list(CFG.DEC_NF)])
    ours = core.AtlasMorphModel(shape, n_classes=0)
    uw, ow = up.weights, ours.tc.weights
    same = ([w.name for w in uw] == [w.name for w in ow] and
            [tuple(w.shape) for w in uw] == [tuple(w.shape) for w in ow])
    chk("TemplateCreation weight names / shapes == upstream (in order)", same,
        "%d weights (%d trainable)" % (len(uw), len(up.trainable_weights)))
    # make the flows sizeable (upstream initialises the flow conv with std 1e-5), then copy all weights
    flow = up.get_layer("vxm_dense_flow")
    k, b = flow.get_weights()
    flow.set_weights([rng.normal(0, 0.02, k.shape).astype(np.float32), b])
    up.set_atlas(blob_image(rng, shape)[None, ..., None])
    ours.tc.set_weights(up.get_weights())
    x = tf.constant(np.stack([blob_image(rng, shape) for _ in range(2)])[..., None])
    ou = up(x, training=True)
    oo = ours.tc(x, training=True)
    names = ("y_source", "y_target", "mean_stream", "pos_flow")
    diffs = [float(np.abs(u.numpy() - o.numpy()).max()) for u, o in zip(ou, oo)]
    neg_u = tf.keras.Model(up.inputs, up.references.neg_flow)(x, training=False).numpy()
    neg_o = ours.infer_model(x, training=False)[1].numpy()
    diffs.append(float(np.abs(neg_u - neg_o).max()))
    chk("TemplateCreation forward == upstream (y_source, y_target, mean_stream, pos_flow, neg_flow)",
        max(diffs) <= 1e-6, ", ".join("%s %.1e" % kv for kv in zip(names + ("neg_flow",), diffs)) +
        "; |pos_flow| max %.3f vox" % float(np.abs(oo[3].numpy()).max()))
    su = up.get_layer("mean_stream").get_weights()
    so = ours.mean_stream_layer.get_weights()
    dm = max(float(np.abs(a - b).max()) for a, b in zip(su, so))
    chk("MeanStream state (mean, count) == upstream after the same calls", dm <= 1e-6 and float(so[1][0]) == 2.0,
        "max %.1e, count %g" % (dm, float(so[1][0])))
    # vendored losses == upstream
    a = tf.constant(rng.uniform(0, 1, (2,) + shape + (1,)).astype(np.float32))
    bb = tf.constant(rng.uniform(0, 1, (2,) + shape + (1,)).astype(np.float32))
    fl = tf.constant(rng.normal(0, 0.5, (2,) + shape + (3,)).astype(np.float32))
    pairs = (("NCC().loss", VL.NCC().loss(a, bb), vxm.losses.NCC().loss(a, bb)),
             ("MSE().loss", VL.MSE().loss(a, bb), vxm.losses.MSE().loss(a, bb)),
             ("Grad('l2', loss_mult=2).loss", VL.Grad("l2", loss_mult=2).loss(None, fl),
              vxm.losses.Grad("l2", loss_mult=2).loss(None, fl)))
    for name, o, u in pairs:
        d = float(np.abs(o.numpy() - u.numpy()).max())
        chk("vendored %s == upstream" % name, d <= 1e-6, "max %.1e" % d)
    # one training step: upstream compiled with scripts/train_template.py's loss list vs our loss terms.
    # The reverse term (weight 1 - image_loss_weight = 0) compares the symbolic atlas tensor with
    # y_target and cannot run eagerly; it is replaced by a zero loss (same weight 0).
    zeros = tf.zeros((2,) + shape + (3,), tf.float32)  # the generator's zeros, at batch B
    y_true = [x, zeros, zeros, zeros]
    losses = [vxm.losses.NCC().loss, lambda _, y_pred: 0.0 * tf.reduce_mean(y_pred), vxm.losses.MSE().loss,
              vxm.losses.Grad("l2", loss_mult=2).loss]
    up.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss=losses, loss_weights=[1.0, 0.0, 1.0, 1.0])
    cfg = CFG.LossConfig("ncc", 1.0, 0.0, 1.0, 1.0)
    with tf.GradientTape() as tape:
        yp = up(x, training=True)
        lu = up.compiled_loss(y_true, list(yp), regularization_losses=up.losses)
    gu = dict((v.name, g) for v, g in zip(up.trainable_variables, tape.gradient(lu, up.trainable_variables)))
    with tf.GradientTape() as tape:
        terms = core.loss_terms(ours.train_model(x, training=True), x, None, cfg)
    tv = ours.train_model.trainable_variables
    go = dict((v.name, g) for v, g in zip(tv, tape.gradient(terms["total"], tv)))
    rl = abs(float(terms["total"]) - float(lu)) / max(abs(float(lu)), 1e-30)
    chk("train_template.py compiled_loss == ours (LossConfig ncc, 1, 0, 1, 1)", rl <= 1e-6,
        "%.7f vs %.7f (rel %.1e)" % (float(terms["total"]), float(lu), rl))
    same_vars = sorted(gu) == sorted(go)
    rels = dict((n, _max_rel(go[n].numpy(), gu[n].numpy())) for n in gu if n in go)
    worst = max(rels.items(), key=lambda kv: kv[1]) if rels else ("-", float("inf"))
    chk("gradients == upstream (every trainable variable incl. the atlas)",
        same_vars and worst[1] <= 1e-5 and rels.get("atlas/kernel:0", float("inf")) <= 1e-5,
        "%d variables, max rel %.1e (%s), atlas %.1e" % (len(rels), worst[1], worst[0],
                                                          rels.get("atlas/kernel:0", float("nan"))))
    # train_on_batch returns the loss before its update: compare with ours from the same state
    t2 = core.loss_terms(ours.train_model(x, training=True), x, None, cfg)
    r = up.train_on_batch(x, y_true)
    lt = float(np.ravel(r)[0])
    rt = abs(float(t2["total"]) - lt) / max(abs(lt), 1e-30)
    chk("train_on_batch loss == ours", rt <= 1e-6, "%.7f vs %.7f (rel %.1e)" % (float(t2["total"]), lt, rt))


def run_graph_mode_probe(upstream_dir, out_json, all_intermediates=False):
    """Subprocess body: upstream TemplateCreation in TF1 graph mode (as scripts/train_template.py,
    tf.compat.v1.disable_eager_execution) compiled with the script's own loss list and weights
    ([NCC, NCC(atlas_tensor, y_target), MSE, Grad('l2', 2)], [1, 0, 1, 1]); 2 x train_on_batch at
    batch 2 on CPU; writes the MeanStream count / mean afterwards to ``out_json``.
    ``all_intermediates``: tf.compat.v1.experimental.output_all_intermediates(True) first (the
    setting TF 2.10 asks for when the gradient of the map_fn while loops cannot be built otherwise)."""
    import tensorflow as tf
    from models import precision as MP
    res = {"status": "error", "all_intermediates": bool(all_intermediates)}
    try:
        tf.config.set_visible_devices([], "GPU")
        MP.configure_tf_precision(tf32=False, memory_growth=False)
        tf.compat.v1.disable_eager_execution()
        if all_intermediates:
            tf.compat.v1.experimental.output_all_intermediates(True)
        sess = tf.compat.v1.Session(config=tf.compat.v1.ConfigProto(device_count={"GPU": 0},
                                                                    allow_soft_placement=True))
        tf.compat.v1.keras.backend.set_session(sess)
        tf.compat.v1.set_random_seed(0)
        with _upstream_modules(upstream_dir) as (vxm, _ne):
            rng = np.random.RandomState(5)
            model = vxm.networks.TemplateCreation(SHAPE, nb_unet_features=[list(CFG.ENC_NF), list(CFG.DEC_NF)])
            model.set_atlas(blob_image(rng, SHAPE)[None, ..., None])
            image_loss_func = vxm.losses.NCC().loss
            neg_loss_func = lambda _, y_pred: image_loss_func(model.references.atlas_tensor, y_pred)  # noqa: E731
            losses = [image_loss_func, neg_loss_func, vxm.losses.MSE().loss, vxm.losses.Grad("l2", loss_mult=2).loss]
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss=losses,
                          loss_weights=[1.0, 0.0, 1.0, 1.0])
            x = np.stack([blob_image(rng, SHAPE) for _ in range(2)])[..., None].astype(np.float32)
            z = np.zeros((2,) + SHAPE + (3,), np.float32)
            out = [float(np.ravel(model.train_on_batch(x, [x, z, z, z]))[0]) for _ in range(2)]
            mean, count = model.get_layer("mean_stream").get_weights()
            res = {"status": "ok", "all_intermediates": bool(all_intermediates),
                   "executing_eagerly": bool(tf.executing_eagerly()), "count": float(count[0]),
                   "count_if_updated": 4.0, "mean_abs_max": float(np.abs(mean).max()), "losses": out}
    except Exception as e:  # noqa: BLE001
        res = {"status": "error", "all_intermediates": bool(all_intermediates),
               "error": "%s: %s" % (type(e).__name__, str(e)[:2000])}
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res), flush=True)
    return 0 if res["status"] == "ok" else 1


def _graph_probe_subprocess(upstream_dir, all_intermediates):
    """Run run_graph_mode_probe in a fresh process -> (result dict, return code, stderr tail)."""
    tmp = tempfile.mkdtemp(prefix="atlasmorph_graph_probe_")
    try:
        out = os.path.join(tmp, "probe.json")
        env = dict(os.environ)
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        cmd = [sys.executable, os.path.abspath(__file__), "--graph-mode-probe", out, "--upstream-dir",
               os.path.abspath(upstream_dir)] + (["--graph-mode-all-intermediates"] if all_intermediates else [])
        try:
            p = subprocess.run(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, timeout=GRAPH_PROBE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"status": "error", "error": "subprocess timed out after %d s" % GRAPH_PROBE_TIMEOUT_S}, None, ""
        res = {}
        if os.path.isfile(out):
            with open(out) as f:
                res = json.load(f)
        return res, p.returncode, p.stderr[-1500:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _graph_mode_info(chk, upstream_dir):
    """INFO lines: the upstream script's TF1 graph mode as written, and (when that fails, as with
    TF 2.10) again with tf.compat.v1.experimental.output_all_intermediates(True), the setting the
    TF error message asks for; each reports the MeanStream count after 2 train_on_batch calls."""
    name = "upstream train_template.py TF1 graph mode: MeanStream count after 2 train_on_batch (B 2)"
    for all_int in (False, True):
        res, rc, err = _graph_probe_subprocess(upstream_dir, all_int)
        label = name + (" [output_all_intermediates(True)]" if all_int else " [as written]")
        if res.get("status") == "ok":
            chk.info(label, "count %g (%g if the stream updated); max |mean| %.3g; executing eagerly %s; losses %s"
                     % (res["count"], res["count_if_updated"], res["mean_abs_max"], res["executing_eagerly"],
                        ["%.5f" % v for v in res["losses"]]))
            return
        chk.info(label, "train_on_batch failed (rc %s): %s" % (rc, (res.get("error") or err)[:600]))


def group_upstream(chk, device="cpu", upstream_dir=None, **_):
    if not upstream_dir:
        chk.info("upstream equivalence", "skipped: no --upstream-dir")
        return
    tf, core = _tf()
    cm = _upstream_modules(upstream_dir)
    try:
        vxm, _ne = cm.__enter__()
    except ImportError as e:
        chk.info("upstream equivalence", "skipped: cannot import upstream voxelmorph / neurite (%s)" % e)
        return
    try:
        chk.info("upstream versions", "voxelmorph %s, neurite %s from %s" % (
            getattr(vxm, "__version__", "?"), getattr(_ne, "__version__", "?"), os.path.abspath(upstream_dir)))
        _upstream_checks(chk, tf, core, vxm)
    finally:
        cm.__exit__(None, None, None)
    _graph_mode_info(chk, upstream_dir)


# ------------------------------------------------------------------ group train
def group_train(chk, device="cpu", tmp=None, **_):
    import nibabel as nib
    tf, core = _tf()
    from baselines.atlasmorph import data as D
    from baselines.atlasmorph import train_atlasmorph as T
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="atlasmorph_selftest_")
    try:
        export = make_fake_export(os.path.join(tmp, "export"))
        run_a, run_b = os.path.join(tmp, "run_a"), os.path.join(tmp, "run_b")
        rc = T.main(train_args(export, run_a, device))
        chk("train: straight run A (12 iterations) exit 0 with done.json",
            rc == 0 and os.path.isfile(os.path.join(run_a, "done.json")), "rc %s" % rc)
        rc1 = T.main(train_args(export, run_b, device, ["--max-iters", "6"]))
        p1 = core.latest_checkpoint(os.path.join(run_b, "ckpt"))
        chk("train: run B --max-iters 6 stops with ckpt-6 (no done.json)",
            rc1 == 0 and p1 is not None and p1.endswith("ckpt-6") and
            not os.path.exists(os.path.join(run_b, "done.json")), "rc %s, %s" % (rc1, p1))
        rc2 = T.main(train_args(export, run_b, device))
        chk("train: run B resumed to 12 (exit 0, done.json)",
            rc2 == 0 and os.path.isfile(os.path.join(run_b, "done.json")), "rc %s" % rc2)
        pa = core.latest_checkpoint(os.path.join(run_a, "ckpt"))
        pb = core.latest_checkpoint(os.path.join(run_b, "ckpt"))
        va, vb = _ckpt_values(pa), _ckpt_values(pb)
        same_keys = sorted(va) == sorted(vb)
        dmax = max([float(np.abs(np.asarray(va[k], np.float64) - np.asarray(vb[k], np.float64)).max())
                    for k in va if k in vb and np.asarray(va[k]).size] or [float("inf")])
        n_slots = sum(1 for k in va if "/.OPTIMIZER_SLOT/" in k)
        chk("train: resumed == uninterrupted (every checkpoint variable)", same_keys and dmax <= 1e-6,
            "%d variables (%d Adam slots), max diff %.1e" % (len(va), n_slots, dmax))
        it_key = "iteration/.ATTRIBUTES/VARIABLE_VALUE"
        cnt = [k for k in va if k.endswith("/count/.ATTRIBUTES/VARIABLE_VALUE")]
        chk("train: iteration 12, MeanStream count 24 (= 12 x batch 2: the stream updates in the TF2 step)",
            int(va.get(it_key, -1)) == 12 and int(vb.get(it_key, -1)) == 12 and len(cnt) == 1 and
            float(np.ravel(va[cnt[0]])[0]) == 24.0,
            "iteration %s / %s, count %s" % (va.get(it_key), vb.get(it_key),
                                             np.ravel(va[cnt[0]])[0] if cnt else None))
        init = np.asarray(nib.load(os.path.join(run_a, "initial_atlas.nii.gz")).dataobj, np.float32)
        final = np.asarray(nib.load(os.path.join(run_a, "atlas_final.nii.gz")).dataobj, np.float32)
        rows = D.read_rows(export, "train", shape=SHAPE, need_labels=True)
        m0, p0, _ = D.initial_templates(rows, 4, CFG.N_CLASSES)
        logit_keys = [k for k in va if tuple(np.shape(va[k])) == (1,) + SHAPE + (CFG.N_CLASSES,)
                      and "OPTIMIZER_SLOT" not in k]
        dlog = float(np.abs(va[logit_keys[0]][0] - np.log(p0 + core.LOGIT_EPS)).max()) if len(logit_keys) == 1 else 0.0
        chk("train: intensity template and label-template logits changed from their initial values",
            float(np.abs(final - init).max()) > 1e-6 and np.allclose(init, m0, atol=1e-6) and dlog > 1e-6,
            "max |change| template %.3g, logits %.3g" % (float(np.abs(final - init).max()), dlog))
        recs = []
        with open(os.path.join(run_a, "metrics.jsonl")) as f:
            recs = [json.loads(ln) for ln in f]
        vals = [r for r in recs if r.get("type") == "val"]
        chk("train: val records at 6 and 12 with finite Dice, NCC, folding",
            [r["iteration"] for r in vals] == [6, 12] and
            all(r["dice"] is not None and np.isfinite(r["dice"]) and np.isfinite(r["ncc"]) and
                np.isfinite(r["fold_pct"]) for r in vals),
            ["Dice %.4f NCC %.4f" % (r["dice"], r["ncc"]) for r in vals])
        tr = [r for r in recs if r.get("type") == "train"]
        chk("train: train record at the end with finite terms",
            [r["iteration"] for r in tr] == [12] and all(np.isfinite(tr[0][k]) for k in T.TERMS), tr[-1] if tr else None)
        files = ("initial_atlas.nii.gz", "initial_atlas_seg.nii.gz", "atlas/atlas_iter_0000006.nii.gz",
                 "atlas/atlas_iter_0000012.nii.gz", "atlas_final.nii.gz", "atlas_seg_final.nii.gz", "config.json")
        missing = [f for f in files if not os.path.isfile(os.path.join(run_a, f))]
        chk("train: config, initial / snapshot / final templates written", not missing, "missing %s" % missing)
        with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
            rc3 = T.main(train_args(export, run_b, device, ["--lr", "2e-4"]))
        chk("train: resume with --lr 2e-4 refused (exit 2)", rc3 == 2, "rc %s" % rc3)
        run_c = os.path.join(tmp, "run_noseg")
        rc4 = T.main(train_args(export, run_c, device, ["--seg-weight", "0", "--iters", "3", "--val-every", "3"]))
        pc = core.latest_checkpoint(os.path.join(run_c, "ckpt"))
        vc = _ckpt_values(pc) if pc else {}
        has_lab = any(np.ndim(v) == 5 and np.shape(v)[-1] == CFG.N_CLASSES for v in vc.values())
        with open(os.path.join(run_c, "config.json")) as f:
            cc = json.load(f)
        chk("train: --seg-weight 0 runs 3 iterations without label variables",
            rc4 == 0 and os.path.isfile(os.path.join(run_c, "done.json")) and bool(vc) and not has_lab and
            cc.get("n_classes") == 0 and int(vc.get(it_key, -1)) == 3, "rc %s, %d variables" % (rc4, len(vc)))
        pj = os.path.join(tmp, "probe", "probe.json")
        rc5 = T.main(train_args(export, os.path.join(tmp, "run_probe"), device,
                                ["--probe-iters", "3", "--probe-json", pj]))
        st = {}
        if os.path.isfile(pj):
            with open(pj) as f:
                st = json.load(f)
        chk("train: probe mode writes JSON with status ok (no run dir)",
            rc5 == 0 and st.get("status") == "ok" and st.get("step_s") is not None and
            st.get("step_s_mean") is not None and len(st.get("steps_s", [])) == 3 and
            not os.path.exists(os.path.join(tmp, "run_probe")),
            "rc %s, step %s s (mean %s s)" % (rc5, st.get("step_s"), st.get("step_s_mean")))
    finally:
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ group predict
def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def _load_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _layout(out, dirs):
    want = set(["atlas.nii.gz", "atlas_mean.nii.gz", "atlas_seg.nii.gz", "run_info.json"])
    for d in dirs:
        want.update(d + suf for suf in ("_fwd.nii.gz", "_inv.nii.gz", "_moved.nii.gz", "_moved_seg.nii.gz"))
    have = set(os.listdir(out)) if os.path.isdir(out) else set()
    return want, have


def group_predict(chk, device="cpu", tmp=None, **_):
    import nibabel as nib
    tf, core = _tf()
    from baselines.atlasmorph import predict_atlasmorph as P
    from baselines.atlasmorph.third_party.voxelmorph_tf import vxm_layers as VXL
    from evaluation import evaluate as E
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="atlasmorph_selftest_predict_")
    try:
        tf.keras.utils.set_random_seed(4)
        rng = np.random.RandomState(4)
        shape = SHAPE
        model = core.AtlasMorphModel(shape, n_classes=0)
        atlas0, lab0 = brain_like(rng, shape)
        model.set_templates(atlas0)
        st = VXL.SpatialTransformer(interp_method="linear", fill_value=None)
        proc, out = os.path.join(tmp, "processed"), os.path.join(tmp, "pred")
        flows = []
        for i in range(4):
            v = smooth_field(rng, shape, 3.0)
            pos_t, neg_t = model.integrate_model(v[None])
            img = st([tf.constant(atlas0[None, ..., None]), pos_t]).numpy()[0, ..., 0]  # = y_source
            pos, neg = pos_t.numpy()[0], neg_t.numpy()[0]
            flows.append((pos, neg))
            d = os.path.join(proc, "S%d_T1w" % i)
            os.makedirs(d)
            nib.save(nib.Nifti1Image(img.astype(np.float32), np.eye(4)), os.path.join(d, "image.nii.gz"))
            nib.save(nib.Nifti1Image(F.warp(lab0, pos, 0).astype(np.int32), np.eye(4)),
                     os.path.join(d, "labels_dkt31aseg.nii.gz"))

        def field_fn(i, img):
            pos, neg = flows[i]
            mv = st([tf.constant(img[None, ..., None]), tf.constant(neg[None])]).numpy()[0, ..., 0]  # = y_target
            return pos, neg, mv

        subs = P.find_subjects(proc, "dkt31aseg")
        info = P.run(subs, out, model, None, field_fn=field_fn, log=lambda *_: None)
        dirs = [s["dir"] for s in subs]
        want, have = _layout(out, dirs)
        chk("predict: files (4 subjects x 4 + atlas, atlas_mean, atlas_seg, run_info.json)", want == have,
            "%d files, missing %s, extra %s" % (len(have), sorted(want - have), sorted(have - want)))
        fwd = nib.load(os.path.join(out, "S1_T1w_fwd.nii.gz"))
        inv = nib.load(os.path.join(out, "S1_T1w_inv.nii.gz"))
        chk("predict: fwd / inv float32 [X, Y, Z, 3]",
            fwd.shape == shape + (3,) and inv.shape == shape + (3,) and fwd.get_data_dtype() == np.float32 and
            inv.get_data_dtype() == np.float32, "%s %s" % (fwd.shape, fwd.get_data_dtype()))
        e_inv = float(np.abs(np.asarray(inv.dataobj) - flows[1][0]).max())
        e_fwd = float(np.abs(np.asarray(fwd.dataobj) - flows[1][1]).max())
        chk("predict: inv file == known pos_flow, fwd file == known neg_flow (mm = vox here)",
            e_inv < 1e-6 and e_fwd < 1e-6, "max %.1e / %.1e" % (e_inv, e_fwd))
        at = np.asarray(nib.load(os.path.join(out, "atlas.nii.gz")).dataobj)
        chk("predict: atlas.nii.gz == template", np.array_equal(at, atlas0.astype(np.float32)), "")
        nccs = []
        for d in dirs:
            mv = np.asarray(nib.load(os.path.join(out, d + "_moved.nii.gz")).dataobj, np.float32)
            fv = np.asarray(nib.load(os.path.join(out, d + "_fwd.nii.gz")).dataobj, np.float32)
            m = interior(shape, fv, margin=4)
            nccs.append(_ncc(mv[m], atlas0[m]))
        chk("predict: moved_i vs atlas interior NCC > 0.98", min(nccs) > 0.98, "min %.4f" % min(nccs))
        mx = info["moved_vxm_vs_scipy_max"]
        chk("predict: moved VoxelMorph (y_target) vs scipy warp (interior) < 1e-4", mx is not None and mx < 1e-4,
            "max %.2e" % (mx if mx is not None else -1))
        cj = os.path.join(tmp, "check_convention.json")
        tpl = os.path.join(out, "{subject_dir}_%s.nii.gz")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = E.main(["check-convention", "--processed-dir", proc, "--n-subjects", "4", "--fwd", tpl % "fwd",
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
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = E.main(["run", "--processed-dir", proc, "--method", "atlasmorph_selftest", "--fwd", tpl % "fwd",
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
        # real network path: the tiny trained checkpoint of the train group through predict_atlasmorph.main
        ckp = tiny_checkpoint(os.path.join(tmp, "tiny"), device)
        out2 = os.path.join(tmp, "pred_tiny")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = P.main(["--ckpt", ckp, "--processed-dir", proc, "--out", out2, "--device", device])
        want, have = _layout(out2, dirs)
        ri = _load_json(os.path.join(out2, "run_info.json"))
        chk("predict main (tiny checkpoint, CPU): exit 0 and the same layout", rc == 0 and want == have,
            "rc %s, %d files" % (rc, len(have)))
        at2 = np.asarray(nib.load(os.path.join(out2, "atlas.nii.gz")).dataobj, np.float32)
        fin = np.asarray(nib.load(os.path.join(os.path.dirname(ckp), "atlas_final.nii.gz")).dataobj, np.float32)
        chk("predict main: atlas.nii.gz == trained template (atlas_final), network from the checkpoint",
            np.array_equal(at2, fin) and ri.get("network") == "checkpoint" and ri.get("iteration") == 12 and
            ri.get("n_classes") == CFG.N_CLASSES,
            "iteration %s, n_classes %s, checkpoint %s" % (ri.get("iteration"), ri.get("n_classes"),
                                                           os.path.basename(ri.get("checkpoint") or "")))
        fv2 = np.asarray(nib.load(os.path.join(out2, "S0_T1w_fwd.nii.gz")).dataobj, np.float32)
        mx2 = ri.get("moved_vxm_vs_scipy_max")
        chk("predict main: finite fields, moved VoxelMorph vs scipy (interior) < 1e-4",
            bool(np.all(np.isfinite(fv2))) and mx2 is not None and mx2 < 1e-4,
            "max %.2e, |fwd| max %.3f vox" % (mx2 if mx2 is not None else -1, float(np.abs(fv2).max())))
        chk("predict main: affine mismatch vs training affine recorded as WARNING",
            any("training affine" in w for w in ri.get("warnings", [])), ri.get("warnings"))
        bad = os.path.join(tmp, "processed_bad", "B0_T1w")
        os.makedirs(bad)
        nib.save(nib.Nifti1Image(np.zeros((32, 48, 30), np.float32), np.eye(4)), os.path.join(bad, "image.nii.gz"))
        out_bad = os.path.join(tmp, "pred_bad")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
            rc = P.main(["--ckpt", ckp, "--processed-dir", os.path.dirname(bad), "--out", out_bad,
                         "--device", device])
        chk("predict main: grid != checkpoint grid refused (exit 2, nothing written)",
            rc == 2 and not os.path.exists(out_bad), "rc %s" % rc)
    finally:
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


GROUP_FN = {"convention": group_convention, "losses": group_losses, "upstream": group_upstream,
            "train": group_train, "predict": group_predict}


def run_groups(groups=GROUPS, device="cpu", upstream_dir=None):
    """Run the named groups; returns True when every check passed (a crash counts as a FAIL)."""
    _, core = _tf()
    core.setup_device(device, deterministic=True, threads=1)
    chk = Checker()
    for g in groups:
        if g not in GROUP_FN:
            raise ValueError("unknown group %r (groups: %s)" % (g, ", ".join(GROUPS)))
        print("== group %s" % g, flush=True)
        try:
            GROUP_FN[g](chk, device=device, upstream_dir=upstream_dir)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            chk("group %s ran without an exception" % g, False, "see traceback")
    return chk.ok


def main(argv=None):
    p = argparse.ArgumentParser(description="AtlasMorph baseline self-test (synthetic, CPU)")
    p.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    p.add_argument("--upstream-dir", default=None,
                   help="directory with clones voxelmorph/ (dev-tensorflow 75ac2a2), neurite/ (v0.2), pystrum/")
    p.add_argument("--groups", default=",".join(GROUPS))
    p.add_argument("--graph-mode-probe", default=None, help=argparse.SUPPRESS)  # subprocess of group upstream
    p.add_argument("--graph-mode-all-intermediates", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.graph_mode_probe:
        return run_graph_mode_probe(a.upstream_dir, a.graph_mode_probe, a.graph_mode_all_intermediates)
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    ok = run_groups(groups, a.device, a.upstream_dir)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
