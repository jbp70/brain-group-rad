"""Learned template, FEAT-002 (learned-template design 14: tests 1, 2, 3, 4 (V1 / V2), 4b, 6 and
the template part of test 7). Level-4 shapes [N 4, 40, 56, 48]: the template functions are
shape-generic (the level-1 restriction is a parser rule) and level-1 deform steps do not fit the
local 6000 MB GPU.

* test 1: `diffeo.jacobian_determinant_full` == `evaluation.fields.jacobian_det` incl. borders;
* test 2: `runtime.template.group_stats` vs numpy, LOO by subtraction == recomputation, A_J == mean
  for J == 1, A_J == scripts/atlas_jacw.py `build` on its self-test-style group;
* test 3: TemplateHead (16,033 parameters, zero output at init), T_G == A_J with the zero last layer,
  V1 / V2 losses equal at step 0, permutation invariance, scale equivariance (K7);
* test 4: V2 / V1 deform-only level-4 Trainer (gradient checkpointing full, lean sampler, BN frozen,
  --train-parts deform): gradients for every deform-decoder and head variable, none for the
  encoder / linear decoder; --template-jacobian-grad false;
* test 4b: `forward_terms` (recompute chain) == `forward_terms_reference` in value and gradients;
* test 6: default graphs contain no 'learned_template' op; deform_loss(return_warped=False)
  builds today's ops;
* test 7 (template part): main._check_template_config; validation metrics, template PNG,
  run-checkpoint key template_head.
"""
from tests import tf_setup  # noqa: F401  (log level, TF32 off, GPU memory growth)

import argparse
import importlib.util
import json
import os
import shutil
import tempfile
import unittest

import nibabel as nib
import numpy as np
import tensorflow as tf

import main as MAIN
from data_loading import params as P
from evaluation import fields as F
from models import diffeo
from models.group_net import GroupRegLevelModel
from models.template_config import TemplateConfig, TemplateHeadConfig
from models.template_head import TemplateHead
from runtime import args as A
from runtime import checkpoint as C
from runtime import fixed_data as fd
from runtime import losses
from runtime import optimizers as O
from runtime import template as TPL
from runtime.logging import RunLogger, make_run_dir
from runtime.run import Trainer, TrainConfig
from runtime.schedulers import ScheduleConfig
from tests.field_helpers import smooth_field
from tests.runtime_helpers import free_memory, narrow_config, synthetic_group

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 4
LEVEL = 4
SHAPE = tuple(P.LEVEL_SHAPE[LEVEL])
WINDOW = 5
V2_ARGV = ["--data", "/x/data", "--level", "1", "--cascade-from", "/x/r2/ckpt/last", "--level1-init",
           "/x/r1/ckpt/last", "--train-parts", "deform", "--task-ratio", "deform:1", "--bn-recal-batches", "0",
           "--deform-group-size", "4", "--lambda-fwd-ncc", "1", "--template-head", "h1"]


def rand_head(seed=0, channels=16, dtype="float32", scale=0.05):
    """TemplateHead with a random NON-zero last layer (the zero init would hide the head path)."""
    head = TemplateHead(TemplateHeadConfig(channels=channels, dtype=dtype, seed=seed))
    rng = np.random.default_rng(seed + 100)
    head.out_conv.kernel.assign(rng.normal(scale=scale, size=head.out_conv.kernel.shape).astype(np.float32))
    head.out_conv.bias.assign(np.asarray([0.01], np.float32))
    return head


def rel_err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-30))


class _Group(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = fd.synthetic_deform_group(LEVEL, N, seed=0)
        cls.images = g["images"]
        cls.labels = g["labels"]
        cls.n_cls = int(cls.labels.max()) + 1
        cls.onehot = tf.one_hot(cls.labels[..., 0].astype(np.int32), cls.n_cls, dtype=tf.float32).numpy()
        rng = np.random.default_rng(3)
        cls.u = smooth_field(SHAPE, rng, n=N, sigma=4.0, max_vox=2.0).astype(np.float32)
        cls.ui = smooth_field(SHAPE, rng, n=N, sigma=4.0, max_vox=2.0).astype(np.float32)
        cls.dgroup = g
        cls.rigid = synthetic_group(LEVEL, N, "rigid", seed=0)

    def tearDown(self):
        free_memory()


# ---------------------------------------------------------------------------- test 1
class TestJacobianFull(_Group):
    def test_matches_np_gradient(self):
        J = diffeo.jacobian_determinant_full(tf.constant(self.u)).numpy()
        self.assertEqual(J.shape, (N,) + SHAPE)
        for i in range(N):
            ref = F.jacobian_det(self.u[i])
            self.assertLess(float(np.max(np.abs(J[i] - ref))), 1e-5, i)
            # borders included (one-sided differences) and the interior equals the old function
            self.assertLess(float(np.max(np.abs(J[i][0] - ref[0]))), 1e-5)
        inner = diffeo.jacobian_determinant(tf.constant(self.u)).numpy()
        self.assertLess(float(np.max(np.abs(J[:, 1:-1, 1:-1, 1:-1] - inner))), 1e-5)
        with self.assertRaises(ValueError):
            diffeo.jacobian_determinant_full(tf.zeros([1, 8, 8, 8, 2]))


# ---------------------------------------------------------------------------- test 2
def _sums(W, w, l, c):
    return {"S_wW": np.sum(w * W, 0, keepdims=True), "S_w": np.sum(w, 0, keepdims=True),
            "S_W": np.sum(W, 0, keepdims=True), "S_WW": np.sum(W * W, 0, keepdims=True),
            "S_l": np.sum(l, 0, keepdims=True), "S_c": np.sum(c, 0, keepdims=True)}


def _stats(s, n):
    return {k: v.numpy() for k, v in TPL.group_stats(*(tf.constant(s[k], tf.float32) for k in
                                                       ("S_wW", "S_w", "S_W", "S_WW", "S_l", "S_c")), n).items()}


class TestGroupStats(_Group):
    def setUp(self):
        rng = np.random.default_rng(5)
        shape = (N, 10, 12, 9, 1)
        self.W = np.maximum(rng.normal(0.4, 0.3, size=shape), 0.0)
        self.w = np.maximum(rng.normal(1.0, 0.6, size=shape), 0.0)
        self.w[:, :2] = 0.0                                   # all-zero weights -> mean fallback
        self.l = np.log(np.maximum(self.w, 1e-3))
        self.c = (self.W > 0).astype(np.float64)

    def test_numpy_reference(self):
        st = _stats(_sums(self.W, self.w, self.l, self.c), N)
        den = self.w.sum(0)
        mean = self.W.mean(0)
        ref_a = np.where(den > 1e-6, (self.w * self.W).sum(0) / np.maximum(den, 1e-6), mean)
        self.assertLess(np.max(np.abs(st["A"][0] - ref_a)), 1e-5)
        self.assertLess(np.max(np.abs(st["M"][0] - mean)), 1e-5)
        self.assertLess(np.max(np.abs(st["SD"][0] - self.W.std(0, ddof=1))), 1e-5)
        self.assertLess(np.max(np.abs(st["L"][0] - self.l.mean(0))), 1e-5)
        self.assertLess(np.max(np.abs(st["support"][0] - self.c.mean(0))), 1e-6)
        np.testing.assert_array_equal(st["mask"][0], (self.c.mean(0) >= 0.5).astype(np.float32))
        np.testing.assert_allclose(st["A"][0, :2], mean[:2], atol=1e-6)      # fallback region

    def test_loo_by_subtraction(self):
        full = _sums(self.W, self.w, self.l, self.c)
        for i in range(N):
            keep = [j for j in range(N) if j != i]
            rec = _stats(_sums(self.W[keep], self.w[keep], self.l[keep], self.c[keep]), N - 1)
            one = _sums(self.W[i:i + 1], self.w[i:i + 1], self.l[i:i + 1], self.c[i:i + 1])
            sub = _stats({k: full[k] - one[k] for k in full}, N - 1)
            for k in ("A", "M", "SD", "L", "support"):
                self.assertLess(float(np.max(np.abs(sub[k] - rec[k]))), 1e-5, (i, k))

    def test_mean_for_unit_jacobian(self):
        u = np.zeros((N,) + SHAPE + (3,), np.float32)
        u[..., 0] = np.arange(N, dtype=np.float32)[:, None, None, None] * 0.37    # pure translations
        u[..., 2] = -0.21
        W = diffeo.warp(tf.constant(self.images), tf.constant(u)).numpy()
        _, w, S2, k = TPL._prepare(tf.constant(u), tf.constant(W), TemplateConfig(head="none", lambda_fwd_ncc=1.0,
                                                                                    train_parts="deform"),
                                   diffeo.jacobian_determinant_full)
        np.testing.assert_allclose(w.numpy(), 1.0, atol=1e-6)
        st = TPL.group_stats(S2[..., :1], S2[..., 1:2], k["S_W"], k["S_WW"], k["S_l"], k["S_c"], N)
        self.assertLess(float(np.max(np.abs(st["A"].numpy() - st["M"].numpy()))), 1e-6)

    def test_matches_atlas_jacw_build(self):
        spec = importlib.util.spec_from_file_location("atlas_jacw", os.path.join(REPO, "scripts", "atlas_jacw.py"))
        aj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aj)
        from scipy import ndimage
        rng = np.random.RandomState(0)
        shape = (32, 36, 30)
        g = np.indices(shape).astype(np.float32)
        c = (np.array(shape, np.float32) - 1) / 2
        r = np.sqrt(sum((g[k] - c[k]) ** 2 for k in range(3)))
        tmp = tempfile.mkdtemp(prefix="bgr_tpl_jacw_")
        try:
            proc, fdir = os.path.join(tmp, "p"), os.path.join(tmp, "f")
            os.makedirs(fdir)
            fields = [np.zeros(shape + (3,), np.float32), np.zeros(shape + (3,), np.float32)]
            fields[1][..., 1] = 0.5
            fields.append(np.moveaxis((c[:, None, None, None] + (g - c[:, None, None, None]) / 1.25) - g, 0, -1)
                          .astype(np.float32))
            imgs = []
            for k in range(3):
                img = (ndimage.gaussian_filter(rng.rand(*shape), 1.0) * (r < 12)).astype(np.float32)
                lab = ((r < 12).astype(np.int32) * (2 + (g[0] > c[0] + k - 1)))
                name = "s%d_T1w" % k
                os.makedirs(os.path.join(proc, name))
                nib.save(nib.Nifti1Image(img, np.eye(4)), os.path.join(proc, name, "image.nii.gz"))
                nib.save(nib.Nifti1Image(lab, np.eye(4)), os.path.join(proc, name, "labels_dkt31aseg.nii.gz"))
                nib.save(nib.Nifti1Image(fields[k], np.eye(4)), os.path.join(fdir, name + "_fwd.nii.gz"))
                imgs.append(img)
            out = os.path.join(tmp, "o")
            aj.build(argparse.Namespace(out=out, processed_dir=proc, label_name="dkt31aseg", subjects_file=None,
                                        fwd=os.path.join(fdir, "{subject_dir}_fwd.nii.gz"), components="xyz",
                                        signs="+++", units="mm", eval_summary=None, identity=False, workers=1))
            atlas = np.asarray(nib.load(os.path.join(out, "atlas.nii.gz")).dataobj, np.float64)
            # (a) the formula: numpy warps / Jacobians (as build) -> group_stats
            W = np.stack([F.warp(imgs[k], fields[k], 1) for k in range(3)])[..., None]
            J = np.stack([F.jacobian_det(fields[k]) for k in range(3)])[..., None]
            w = np.maximum(J, 0.0)
            st = _stats(_sums(W, w, np.log(np.maximum(J, 1e-3)), (W > 0).astype(np.float64)), 3)
            self.assertLess(float(np.max(np.abs(st["A"][0, ..., 0] - atlas))), 1e-5)
            # (b) the training path: TF warp + jacobian_determinant_full
            u = tf.constant(np.stack(fields))
            Wt = diffeo.warp(tf.constant(np.stack(imgs)[..., None]), u)
            cfg = TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")
            _, _, S2, kk = TPL._prepare(u, Wt, cfg, diffeo.jacobian_determinant_full)
            At = TPL.group_stats(S2[..., :1], S2[..., 1:2], kk["S_W"], kk["S_WW"], kk["S_l"], kk["S_c"], 3)["A"]
            inner = r < 11
            self.assertLess(float(np.max(np.abs(At.numpy()[0, ..., 0] - atlas)[inner])), 1e-4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------- test 3
class TestHead(_Group):
    def stats(self, W=None, u=None):
        u = tf.constant(self.u if u is None else u)
        W = diffeo.warp(tf.constant(self.images), u) if W is None else tf.constant(W)
        cfg = TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")
        _, _, S2, k = TPL._prepare(u, W, cfg, diffeo.jacobian_determinant_full)
        return TPL.group_stats(S2[..., :1], S2[..., 1:2], k["S_W"], k["S_WW"], k["S_l"], k["S_c"], N)

    def test_params_and_zero_init(self):
        head = TemplateHead(TemplateHeadConfig())
        self.assertEqual(int(head.count_params()), 16033)
        self.assertEqual(int(TemplateHead(TemplateHeadConfig(channels=8)).count_params()),
                         4 * 8 * 27 + 8 + 2 * (8 * 8 * 27 + 8) + 8 * 27 + 1)
        x = tf.constant(np.random.default_rng(0).normal(size=(1, 10, 12, 9, 4)).astype(np.float32))
        self.assertEqual(float(tf.reduce_max(tf.abs(head(x)))), 0.0)
        st = self.stats()
        T, delta, m, s = TPL.apply_head(head, st["A"], st["M"], st["SD"], st["L"], st["support"], st["mask"])
        np.testing.assert_array_equal(T.numpy(), st["A"].numpy())          # T_G == A_J exactly
        self.assertEqual(float(tf.reduce_max(tf.abs(delta))), 0.0)
        self.assertGreater(float(s), 1e-3)
        h16 = TemplateHead(TemplateHeadConfig(dtype="float16"))
        self.assertEqual(h16.hidden[0].compute_dtype, "float16")
        self.assertEqual(h16.out_conv.compute_dtype, "float32")
        self.assertEqual(h16(x).dtype, tf.float32)

    def test_float32_under_global_mixed_policy(self):
        """Review M1: built under the global mixed_float16 policy (main.py with --amp true), the
        float32 head must not autocast its input to float16; it equals a float32-policy head."""
        rng = np.random.default_rng(4)
        # values that float16 cannot represent (step ~1e-3 at 1-4): an fp16 cast would show
        x = tf.constant((rng.uniform(1.0, 4.0, size=(1, 10, 12, 9, 4)) + 1.234567e-4).astype(np.float32))
        ref = rand_head(3)
        try:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            head = TemplateHead(TemplateHeadConfig(seed=3))
            h16 = TemplateHead(TemplateHeadConfig(dtype="float16", seed=3))
        finally:
            tf.keras.mixed_precision.set_global_policy("float32")
        self.assertEqual((head.dtype_policy.name, head.compute_dtype), ("float32", "float32"))
        self.assertTrue(all(c.compute_dtype == "float32" for c in head.hidden + [head.out_conv]))
        head.set_weights(ref.get_weights())
        seen = []
        orig = head.hidden[0].call
        head.hidden[0].call = lambda inp, *a, **k: (seen.append(inp), orig(inp, *a, **k))[1]
        out = head(x).numpy()
        self.assertEqual(seen[0].dtype, tf.float32)
        np.testing.assert_array_equal(seen[0].numpy(), x.numpy())            # conv0 got the input as is
        np.testing.assert_allclose(out, ref(x).numpy(), rtol=1e-6, atol=1e-7)
        quant = ref(tf.cast(tf.cast(x, tf.float16), tf.float32)).numpy()     # what the autocast gave
        self.assertGreater(float(np.max(np.abs(quant - out))), 1e-6)
        # the float16 fallback still runs its hidden layers in float16 and returns float32
        self.assertEqual((h16.hidden[0].compute_dtype, h16.out_conv.compute_dtype), ("float16", "float32"))
        self.assertEqual(h16(x).dtype, tf.float32)

    def test_v1_v2_equal_at_step0(self):
        imgs, labs = tf.constant(self.images), tf.constant(self.labels)
        u, ui = tf.constant(self.u), tf.constant(self.ui)
        W = diffeo.warp(imgs, u)
        head = TemplateHead(TemplateHeadConfig())
        v1 = TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")
        v2 = TemplateConfig(head="h1", head_config=TemplateHeadConfig(), lambda_fwd_ncc=1.0, train_parts="deform")
        a = TPL.forward_terms_reference(u, ui, W, imgs, labs, None, v1, WINDOW)
        b = TPL.forward_terms_reference(u, ui, W, imgs, labs, head, v2, WINDOW)
        self.assertEqual(float(a["fwd_ncc_loss"]), float(b["fwd_ncc_loss"]))
        self.assertEqual(float(b["anchor"]), 0.0)
        self.assertEqual(float(b["logs"]["delta_rms_rel"]), 0.0)

    def test_permutation_invariance(self):
        head = rand_head(1)
        perm = [2, 0, 3, 1]
        imgs, labs = tf.constant(self.images), tf.constant(self.labels)
        u, ui = tf.constant(self.u), tf.constant(self.ui)
        cfg = TemplateConfig(head="h1", head_config=head.config, lambda_fwd_ncc=1.0, train_parts="deform")
        outs, temps, stats = [], [], []
        for order in (list(range(N)), perm):
            o = np.asarray(order)
            W = diffeo.warp(tf.gather(imgs, o), tf.gather(u, o))
            st = self.stats(W=W.numpy(), u=self.u[o])
            T = TPL.apply_head(head, st["A"], st["M"], st["SD"], st["L"], st["support"], st["mask"])[0]
            temps.append(T.numpy())
            stats.append({k: st[k].numpy() for k in ("A", "M", "L", "support")})
            outs.append(TPL.forward_terms_reference(tf.gather(u, o), tf.gather(ui, o), W, tf.gather(imgs, o),
                                                    tf.gather(labs, o), head, cfg, WINDOW))
        for k in stats[0]:
            self.assertLess(float(np.max(np.abs(stats[0][k] - stats[1][k]))), 1e-6, k)
        # 1e-4 (not 1e-6): SD = sqrt(max(S_WW - n M^2, 0) / (n - 1)) cancels catastrophically where
        # the members agree, so a reordered float32 sum moves the SD input channel by up to ~1e-3
        # there and T_G by ~2e-5 (measured); A_J and M alone agree to ~1e-7.
        self.assertLess(float(np.max(np.abs(temps[0] - temps[1]))), 1e-4)
        self.assertGreater(float(np.max(np.abs(temps[0] - self.stats()["A"].numpy()))), 1e-4)   # head active
        for k in ("fwd_ncc_loss", "anchor"):
            self.assertLess(abs(float(outs[0][k]) - float(outs[1][k])), 1e-6, k)

    def test_scale_equivariance(self):
        head = rand_head(2)
        W = diffeo.warp(tf.constant(self.images), tf.constant(self.u)).numpy()
        st = self.stats(W=W)
        T = TPL.apply_head(head, st["A"], st["M"], st["SD"], st["L"], st["support"], st["mask"])[0].numpy()
        for a in (0.5, 3.0):
            sa = self.stats(W=a * W)
            Ta = TPL.apply_head(head, sa["A"], sa["M"], sa["SD"], sa["L"], sa["support"], sa["mask"])[0].numpy()
            self.assertLess(rel_err(Ta, a * T), 1e-4, a)


# ---------------------------------------------------------------------------- test 4b
class TestForwardTermsChain(_Group):
    """Recompute chain == plain reference in value and gradients (u, u_inv, head variables), both
    inside one tf.function, for loo / inclusive x forward Dice on / off x grad_fields True / False."""

    def run_both(self, cfg, head, fdice, gf, fns=None):
        imgs, labs, oh = tf.constant(self.images), tf.constant(self.labels), tf.constant(self.onehot)
        hv = list(head.trainable_variables) if head is not None else []
        fns = fns or (TPL.forward_terms, TPL.forward_terms_reference)

        @tf.function
        def f(u, ui):
            out = []
            for fn in fns:
                with tf.GradientTape() as tape:
                    tape.watch([u, ui])
                    W = diffeo.warp(imgs, u, lean=True, lean_images_grad=False)
                    kw = {}
                    if fdice:
                        kw = dict(warped_onehot=diffeo.warp(oh, u, lean=True, lean_images_grad=False), onehot=oh)
                    t = fn(u, ui, W, imgs, labs, head, cfg, WINDOW, grad_fields=gf, **kw)
                    loss = t["fwd_ncc_loss"] + 0.5 * t["fwd_dice_loss"] + 0.3 * t["anchor"]
                grads = [None if g is None else tf.convert_to_tensor(g)     # IndexedSlices (gathers)
                         for g in tape.gradient(loss, [u, ui] + hv)]
                out.append((loss, grads, t["logs"]))
            return out

        return f(tf.constant(self.u), tf.constant(self.ui))

    def compare(self, a, b, tag):
        self.assertLess(rel_err(a[0].numpy(), b[0].numpy()), 1e-4, tag)
        names = ["u", "u_inv"] + ["head%d" % j for j in range(len(a[1]) - 2)]
        for name, ga, gb in zip(names, a[1], b[1]):
            if gb is None:
                self.assertIsNone(ga, (tag, name))
                continue
            self.assertIsNotNone(ga, (tag, name))
            self.assertGreater(float(np.max(np.abs(gb.numpy()))), 0.0, (tag, name))
            self.assertLess(rel_err(ga.numpy(), gb.numpy()), 1e-4, (tag, name))
        self.assertEqual(sorted(a[2]), sorted(b[2]), tag)
        for k in a[2]:
            self.assertLess(rel_err(a[2][k].numpy(), b[2][k].numpy()), 1e-4, (tag, k))

    def test_chain_matches_reference(self):
        head = rand_head(4)
        for mode in ("loo", "inclusive"):
            for fdice in (False, True):
                for gf in (True, False):
                    tag = "mode %s fdice %s grad_fields %s" % (mode, fdice, gf)
                    with self.subTest(tag):
                        cfg = TemplateConfig(head="h1", head_config=head.config, lambda_fwd_ncc=1.0,
                                             lambda_fwd_dice=1.0 if fdice else 0.0, fwd_mode=mode,
                                             train_parts="deform")
                        a, b = self.run_both(cfg, head, fdice, gf)
                        self.compare(a, b, tag)
                        if not gf:
                            self.assertIsNone(a[1][1], "grad_fields False: no u_inv gradient")
                        keys = set(a[2])
                        self.assertEqual("fwd_dice" in keys, fdice)
                        self.assertTrue(set(TPL.HEAD_LOG_KEYS) <= keys)
                    free_memory()

    def test_v1_no_head(self):
        cfg = TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")
        a, b = self.run_both(cfg, None, False, True)
        self.compare(a, b, "v1")
        self.assertFalse(set(TPL.HEAD_LOG_KEYS) & set(a[2]))

    def test_jacobian_grad_false(self):
        head = rand_head(5)
        kw = dict(head="h1", head_config=head.config, lambda_fwd_ncc=1.0, train_parts="deform")
        off, on = TemplateConfig(jacobian_grad=False, **kw), TemplateConfig(**kw)
        a, b = self.run_both(off, head, False, True)
        self.compare(a, b, "jacobian_grad false")       # == the reference with w = stop_gradient
        c = self.run_both(on, head, False, True, fns=(TPL.forward_terms,))[0]
        self.assertGreater(rel_err(a[1][0].numpy(), c[1][0].numpy()), 1e-3)
        self.assertLess(rel_err(a[0].numpy(), c[0].numpy()), 1e-6)        # same value, other gradient

    def test_group_size_errors(self):
        cfg = TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")
        u = tf.zeros([2] + list(SHAPE) + [3])
        with self.assertRaises(ValueError):
            TPL.forward_terms(u, u, tf.zeros([2] + list(SHAPE) + [1]), tf.zeros([2] + list(SHAPE) + [1]),
                              tf.zeros([2] + list(SHAPE) + [1], tf.uint8), None, cfg, WINDOW)
        self.assertEqual((TPL.min_group_size("loo"), TPL.min_group_size("inclusive")), (3, 2))


# ---------------------------------------------------------------------------- test 4 (Trainer)
def tcfg(head):
    if head:
        return TemplateConfig(head="h1", head_config=TemplateHeadConfig(), lambda_fwd_ncc=1.0, train_parts="deform")
    return TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")


class TrainerCase(_Group):
    KW = dict(gradient_checkpointing="full", lean_sampler=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bgr_tpl_trainer_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        free_memory()

    def make(self, template=None, head=None, parts="deform", ratio=None, val_sets=None, logger=None, **cfg_kw):
        model = GroupRegLevelModel(LEVEL, narrow_config(dropout=0.0, seed=1, deform_decoder=True),
                                   **self.KW).build_model(N)
        model.set_bn_stats_frozen(True)
        ratio = ratio or {"deform": 1.0}
        cfg = TrainConfig(level=LEVEL, group_size=N, steps=100, val_every=0, log_every=1, task_ratio=ratio,
                          schedule=ScheduleConfig("constant", base_lr=1e-3, total_steps=100, warmup_steps=0),
                          seed=0, lean_sampler=True, train_parts=parts, template=template, **cfg_kw)
        src = {"deform": fd.FixedGroupSource(self.dgroup["batch"]),
               "rigid": fd.FixedGroupSource(self.rigid["batch"])}
        return Trainer(model, O.make_optimizer("adam", lr=1e-3), {t: src[t] for t in ratio}, self.rigid["S"], cfg,
                       val_sets=val_sets, logger=logger, template_head=head)


class TestTrainerTemplate(TrainerCase):
    def test_v2_gradients_and_logs(self):
        head = TemplateHead(TemplateHeadConfig())
        paths = make_run_dir(self.tmp, "v2")
        logger = RunLogger(paths, backend="jsonl", tensorboard=False, quiet=True)
        tr = self.make(tcfg(True), head, lambda_ncc_tmpl=1.0, logger=logger)
        model = tr.model
        dec = list(model.deform_decoder.trainable_variables)
        hv = list(head.trainable_variables)
        self.assertEqual(len(hv), 8)
        self.assertEqual([v.ref() for v in tr.train_variables], [v.ref() for v in dec + hv])
        enc_before = [v.numpy().copy() for v in list(model.encoder.variables) + list(model.linear_decoder.variables)]
        out_before = head.out_conv.kernel.numpy().copy()
        res = tr.train_step("deform", self.dgroup["batch"])
        self.assertTrue(res["finite"])
        self.assertEqual(int(res["n_vars_updated"]), len(dec) + len(hv))
        self.assertEqual(float(res["diag_enc_grad_norm_raw"]), 0.0)
        want = [k for k in TPL.TRAIN_LOG_KEYS if k != "fwd_dice"]
        self.assertTrue(all(k in res for k in want), [k for k in want if k not in res])
        self.assertNotIn("fwd_dice", res)
        self.assertNotIn("_warped_img", res)
        self.assertFalse(np.array_equal(out_before, head.out_conv.kernel.numpy()))     # the head trains
        tr.fit(2)
        logger.close()
        with open(logger.metrics_path) as f:
            recs = [json.loads(line)["data"] for line in f]
        logged = set().union(*[set(r) for r in recs])
        for k in want:
            self.assertIn("train_deform/" + k, logged)
        after = [v.numpy() for v in list(model.encoder.variables) + list(model.linear_decoder.variables)]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(enc_before, after)))
        self.assertEqual(tr.trace_counts, {"deform": 1})
        ids = {v.ref() for v in tr._warmup_state_variables()}
        self.assertTrue(all(v.ref() in ids for v in head.variables))

    def test_v1_no_head(self):
        tr = self.make(tcfg(False))
        res = tr.train_step("deform", self.dgroup["batch"])
        self.assertTrue(res["finite"])
        self.assertEqual(int(res["n_vars_updated"]), len(tr.model.deform_decoder.trainable_variables))
        self.assertIn("fwd_ncc", res)
        self.assertFalse(set(TPL.HEAD_LOG_KEYS) & set(res))

    def test_trainer_errors(self):
        head = TemplateHead(TemplateHeadConfig())
        for kw, msg in ((dict(template=tcfg(True)), "template_head missing"),
                        (dict(template=tcfg(False), head=head), "template_head given"),
                        (dict(template=None, head=head), "the template is off"),
                        (dict(template=tcfg(False), parts="all"), "needs train_parts 'deform'")):
            with self.subTest(msg=msg):
                with self.assertRaises(ValueError) as cm:
                    self.make(**kw)
                self.assertIn(msg, str(cm.exception))
                free_memory()

    def test_validation_and_png(self):
        vs = fd.DeformValidationSet.from_group(self.dgroup["images"], self.dgroup["labels"], LEVEL)
        head = rand_head(6)
        png = os.path.join(self.tmp, "png")
        tr = self.make(tcfg(True), head, val_sets={"deform": vs}, val_png_dir=png, val_png_k=2)
        out = tr.validate()
        for k in TPL.VAL_KEYS:
            self.assertTrue(np.isfinite(out["val_deform/" + k]), k)
        self.assertGreater(out["val_deform/delta_rms_rel"], 0.0)
        self.assertTrue(os.path.exists(os.path.join(png, "template_step0000000.png")))
        self.assertTrue(os.path.exists(os.path.join(png, "deform_step0000000.png")))
        free_memory()
        tr1 = self.make(tcfg(False), val_sets={"deform": vs})
        out1 = tr1.validate()
        self.assertNotIn("val_deform/fwd_lncc_learned", out1)
        self.assertTrue(np.isfinite(out1["val_deform/fwd_lncc_jacw_loo"]))
        free_memory()
        tr0 = self.make(None, parts="all", val_sets={"deform": vs})
        self.assertFalse(any("fwd_lncc" in k for k in tr0.validate()))

    def test_checkpoint_key(self):
        head = rand_head(7)
        tr = self.make(tcfg(True), head)
        paths = make_run_dir(self.tmp, "ck")
        ck = C.RunCheckpoint(paths["ckpt_last"], paths["ckpt_best"], tr.model, tr.optimizer, tr.step,
                             extra=dict(tr.checkpoint_variables(), template_head=head))
        tr.train_step("deform", self.dgroup["batch"])
        ref = [v.numpy().copy() for v in head.variables]
        prefix = ck.save_last()
        self.assertTrue(any(k.startswith("template_head/") for k, _ in tf.train.list_variables(prefix)))
        for v in head.variables:
            v.assign(tf.zeros_like(v))
        self.assertTrue(ck.restore_last())
        self.assertTrue(all(np.array_equal(a, v.numpy()) for a, v in zip(ref, head.variables)))


# ---------------------------------------------------------------------------- test 6
def _graph_names(concrete):
    gd = concrete.graph.as_graph_def()
    names = [n.name for n in gd.node]
    for fn in gd.library.function:
        names += [n.name for n in fn.node_def]
    return names


class TestDefaultsBitIdentical(TrainerCase):
    def test_no_template_ops_by_default(self):
        tr = self.make(None, parts="all", ratio={"rigid": 1.0, "deform": 1.0})
        for task in ("deform", "rigid"):
            names = _graph_names(tr._steps[task].get_concrete_function())
            self.assertTrue(names)
            self.assertFalse([n for n in names if TPL.NAME_SCOPE in n], task)
        free_memory()
        tr2 = self.make(tcfg(False))                       # positive control: the check sees them
        names = _graph_names(tr2._steps["deform"].get_concrete_function())
        self.assertTrue([n for n in names if TPL.NAME_SCOPE in n])

    def test_deform_loss_unchanged(self):
        batch = fd.to_deform_batch(self.images, self.labels, level=LEVEL)
        from data_loading.postprocess import DeformPostprocess
        pp = DeformPostprocess(LEVEL, flip_prob=0.0, seed=0)
        b = pp(*batch)
        u = tf.constant(self.u)
        out = {"u": u, "u_inv": tf.constant(self.ui)}
        kw = dict(lambda_ncc_tmpl=1.0, lambda_ncc_pair=1.0, ncc_window=WINDOW, lean_sampler=True)

        def types(extra):
            fn = tf.function(lambda: losses.deform_loss(out, b, **dict(kw, **extra)))
            return [op.type for op in fn.get_concrete_function().graph.get_operations()]

        self.assertEqual(types({}), types({"return_warped": False}))
        with_w = losses.deform_loss(out, b, return_warped=True, return_warped_onehot=True, **kw)
        plain = losses.deform_loss(out, b, **kw)
        self.assertEqual(sorted(set(with_w) - set(plain)), ["_warped_img", "_warped_onehot"])
        self.assertEqual(float(with_w["loss"]), float(plain["loss"]))
        nolncc = losses.deform_loss(out, b, return_warped=True, ncc_window=WINDOW)
        ref = diffeo.warp(tf.cast(b["images"], tf.float32), u)
        np.testing.assert_array_equal(nolncc["_warped_img"].numpy(), ref.numpy())
        self.assertNotIn("_warped_onehot", nolncc)


# ---------------------------------------------------------------------------- test 7 (template part)
class TestTemplateRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bgr_tpl_rec_")
        self.path = os.path.join(self.tmp, "config.json")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, rec):
        with open(self.path, "w") as f:
            json.dump({} if rec is None else {"template": rec}, f)

    def test_resume_guard(self):
        v2 = A.parse_args(V2_ARGV)
        v0 = A.parse_args(V2_ARGV[:-4])
        self.assertIsNone(A.template_record_from_args(v0))
        rec = A.template_record_from_args(v2)
        self.write(None)
        MAIN._check_template_config(self.path, v0)                 # off / off
        self.write(rec)
        MAIN._check_template_config(self.path, v2)                 # on / on equal
        MAIN._check_template_config(os.path.join(self.tmp, "missing.json"), v2)
        with self.assertRaises(SystemExit) as cm:                  # saved on, resumed off
            MAIN._check_template_config(self.path, v0)
        self.assertIn("learned-template setting off", str(cm.exception))
        self.write(None)
        with self.assertRaises(SystemExit):                        # saved off, resumed on
            MAIN._check_template_config(self.path, v2)
        for extra in (["--lambda-template-anchor", "0.2"], ["--template-head-channels", "8"],
                      ["--template-fwd-mode", "inclusive"]):
            self.write(rec)
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                MAIN._check_template_config(self.path, A.parse_args(V2_ARGV + extra))

    def test_train_config_and_line(self):
        cfg = A.train_config_from_args(A.parse_args(V2_ARGV))
        self.assertIsInstance(cfg.template, TemplateConfig)
        self.assertEqual(cfg.template.head_config, TemplateHeadConfig())
        self.assertIsNone(A.train_config_from_args(A.parse_args(["--data", "/x"])).template)
        self.assertIsNone(TrainConfig().template)
        line = MAIN._template_line(cfg.template, TemplateHead(cfg.template.head_config))
        self.assertIn("template: head h1 (16 ch, float32, 16033 params)", line)
        self.assertIn("mode loo", line)

    def test_checker_keys_mirror(self):
        spec = importlib.util.spec_from_file_location("check_mixed_run",
                                                      os.path.join(REPO, "tests", "gpu", "check_mixed_run.py"))
        cmr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cmr)
        self.assertEqual(cmr.TEMPLATE_TRAIN_KEYS, TPL.TRAIN_LOG_KEYS)
        self.assertEqual(cmr.TEMPLATE_HEAD_TRAIN_KEYS, TPL.HEAD_LOG_KEYS)
        self.assertTrue(set(cmr.TEMPLATE_VAL_KEYS + cmr.TEMPLATE_VAL_HEAD_KEYS) <= set(TPL.VAL_KEYS))


class TestValidationMetrics(_Group):
    def test_keys_finite_and_png(self):
        head = rand_head(8)
        m, vols = TPL.validation_metrics(self.images, tf.constant(self.u), tf.constant(self.ui), self.labels,
                                         head, None, WINDOW)
        self.assertEqual(sorted(m), sorted(TPL.VAL_KEYS))
        self.assertTrue(all(np.isfinite(v) for v in m.values()), m)
        self.assertTrue(0.0 <= m["overshoot_frac"] <= 1.0)
        self.assertEqual(sorted(vols), ["delta", "jacw", "learned", "mean"])
        self.assertEqual(vols["mean"].shape, SHAPE)
        np.testing.assert_allclose(vols["learned"], vols["jacw"] + vols["delta"], atol=1e-6)
        m0, v0 = TPL.validation_metrics(self.images, tf.constant(self.u), tf.constant(self.ui), self.labels,
                                        None, None, WINDOW)
        self.assertNotIn("fwd_lncc_learned", m0)
        self.assertEqual(m0["delta_rms_rel"], 0.0)
        self.assertAlmostEqual(m0["fwd_lncc_jacw"], m["fwd_lncc_jacw"], places=6)
        from runtime import val_png as V
        tmp = tempfile.mkdtemp(prefix="bgr_tpl_png_")
        try:
            path = os.path.join(tmp, "template_step0000005.png")
            V.write_template_png(path, vols["mean"], vols["jacw"], vols["learned"], vols["delta"], "t")
            self.assertGreater(os.path.getsize(path), 1000)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
