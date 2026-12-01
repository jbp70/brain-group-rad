"""Tests of `predict.py run --template auto|mean|jacw|learned` and the Jacobian-weighted atlas
statistics (learned-template design 9, 14 test 10; NIT N2-6).

* TestAtlasStats (numpy, small grid): `evaluation.atlas_stats.JacobianAtlasAccumulator` == the
  scripts/atlas_jacw.py `build` on the same synthetic group written as files (atlas 1e-6, mean,
  majority vote and Jacobian-weighted vote identical, counters equal; non-tied weights), the
  numpy `stats_from_sums` == `runtime.template.group_stats`, a zero-initialised head gives T == A_J
  exactly (learned == jacw), a missing subject raises.
* TestResolveTemplate: the auto table (rules 0-5b) and the explicit refusals of
  `inference.template.resolve_template`; the CLI refusals (exit 2, no TF needed).
* TestTemplateLoader: the head is restored from a checkpoint written the trainer's way
  (`RunCheckpoint(extra={'template_head': head})` + config.json `template` record) in float32
  (head_dtype record), `load_template_head`, a V1 record (no head), an old checkpoint (no
  record) and a bad record (LoaderError).
* TestTemplateRun: `run` end to end on tiny level-4 / level-2 checkpoints, N 3 at the 160 x 224 x
  192 grid: no flag == --template mean (decoded NIfTI hashes and file list), head checkpoint with
  rigid / affine -> mean and identical to --template mean, deform + --recenter 1 -> learned
  (statistics == an accumulator fed with the written, re-centred fields; T == the loaded head
  applied to them; predict.json template record; template_stats.npz), affine+deform -> jacw
  (rule 5b), a level-2 head checkpoint with --levels 4 -> jacw (rule 4), refused explicit modes
  (exit 2) and a non-finite template (exit 3, no atlas files).
Measured values are printed to stderr.
"""
from tests import tf_setup  # noqa: F401  (log level, TF32 off, GPU memory limit)
from tests.predict_helpers import default_args, write_subjects
from tests.runtime_helpers import free_memory, tiny_config
from tests.test_cascade import STAGE_KW, randomize
from tests.test_trainer import _OpDeterminism
import argparse
import contextlib
import glob
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import nibabel as nib
import numpy as np
import tensorflow as tf
from scipy import ndimage

from evaluation import atlas_stats as AS
from evaluation import fields as F
from inference import canonical as CN
from inference import cli as CLI
from inference import loader as LD
from inference import predict as PR
from inference import template as TP
from models import cascade as CS
from models.group_net import GroupRegLevelModel
from models.template_config import TemplateConfig, TemplateHeadConfig
from models.template_head import TemplateHead
from runtime import checkpoint as C
from runtime import optimizers as O
from runtime import template as TPL
from runtime.logging import make_run_dir

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL = (32, 36, 30)
TEMPLATE_FILES = ("atlas.nii.gz", "atlas_seg.nii.gz", "atlas_mean.nii.gz", "atlas_seg_vote.nii.gz",
                  "atlas_jacw.nii.gz")
LEARNED_FILES = ("atlas_learned.nii.gz", "atlas_delta.nii.gz")
TEMPLATE_REC_KEYS = {"requested", "used", "rule", "reason", "head", "head_dtype", "n", "m", "s", "delta_rms_rel",
                     "delta_max_abs", "support_voxels", "zero_weight_voxels", "nonpositive_jacobian_voxels",
                     "label_changed_frac_in_brain", "timing_s"}


def _say(msg):
    print("\n[template-predict] " + msg, file=sys.stderr)


def _read(path):
    return np.asarray(nib.load(path).dataobj)


def _nifti_hashes(out):
    """{file name: sha256 of the decoded array + affine} of every *.nii.gz in ``out``."""
    h = {}
    for p in sorted(glob.glob(os.path.join(out, "*.nii.gz"))):
        img = nib.load(p)
        h[os.path.basename(p)] = hashlib.sha256(np.asarray(img.dataobj).tobytes()
                                                + np.asarray(img.affine).tobytes()).hexdigest()
    return h


def _head_record(head_cfg):
    return TemplateConfig(head="h1", head_config=head_cfg, lambda_fwd_ncc=1.0, train_parts="deform").to_record()


V1_RECORD = TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform").to_record()


def _random_head(cfg, seed):
    """A TemplateHead with a non-zero (seeded) output layer."""
    head = TemplateHead(cfg)
    rng = np.random.default_rng(seed)
    head.out_conv.kernel.assign(rng.normal(0.0, 0.02, head.out_conv.kernel.shape).astype(np.float32))
    head.out_conv.bias.assign(np.full(head.out_conv.bias.shape, 0.01, np.float32))
    return head


def _save_run(root, name, model, args, head=None, record=None, extra=None, cascade=None, step=7):
    """What main.py writes for a template run: RunCheckpoint 'last' with extra template_head (and
    frozen stages), config.json with the template (and cascade) record. Returns the prefix."""
    paths = make_run_dir(root, name)
    opt = O.make_optimizer("adam", lr=1e-3)
    O.build_optimizer(opt, model.trainable_variables)
    st = tf.Variable(int(step), dtype=tf.int64)
    ext = dict(extra or {})
    if head is not None:
        ext["template_head"] = head
    ck = C.RunCheckpoint(paths["ckpt_last"], paths["ckpt_best"], model, opt, st, extra=ext or None)
    prefix = ck.save_last()
    cfg_extra = {}
    if record is not None:
        cfg_extra["template"] = record
    if cascade is not None:
        cfg_extra["cascade"] = cascade
    C.write_config(paths["config"], model.config, args, extra=cfg_extra or None)
    return prefix


def _level4(seed):
    m = GroupRegLevelModel(4, tiny_config(**STAGE_KW)).build_model(2)
    randomize(m, seed, 0.02)
    return m


def _level2_cascade(seed):
    """(level-2 model, FrozenStage of a level-4 model, cascade record) as save_cascade_run."""
    cfg = tiny_config(**STAGE_KW)
    m4 = GroupRegLevelModel(4, cfg).build_model(2)
    randomize(m4, seed, 0.02)
    frozen = CS.FrozenStage.from_model(m4)
    m2 = GroupRegLevelModel(2, cfg, lean_sampler=True, split_group_conv=True).build_model(1)
    m2.copy_weights_from(m4)
    randomize(m2, seed + 1, 0.01)
    cascade = {"source_checkpoint": None, "source_config": None, "source_level": 4, "source_step": 0,
               "fingerprint": frozen.fingerprint, "S_rel_diff_vs_level4": None, "skip_prob": 0.0}
    return m2, frozen, cascade


def _smooth(shape, rng, amp, sigma=3.0):
    f = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma) for _ in range(3)], -1)
    return (amp * f / np.abs(f).max()).astype(np.float32)


def _small_group(n=4, seed=0):
    """Images, labels (several values, subject-dependent boundaries) and smooth forward fields."""
    rng = np.random.RandomState(seed)
    g = np.indices(SMALL).astype(np.float32)
    c = (np.array(SMALL, np.float32) - 1) / 2
    r = np.sqrt(sum((g[k] - c[k]) ** 2 for k in range(3)))
    imgs, labs, fields = [], [], []
    frng = np.random.default_rng(seed + 1)
    for k in range(n):
        img = (ndimage.gaussian_filter(rng.rand(*SMALL), 1.0) * (r < 12)).astype(np.float32)
        lab = np.zeros(SMALL, np.uint16)
        lab[r < 12] = 2
        lab[(r < 12) & (g[0] > c[0] + k - 1.5)] = 41
        lab[(r < 7 + 0.5 * k)] = 10
        lab[(r < 12) & (r > 9) & (g[1] < c[1] + k - 1.5)] = 1002
        imgs.append(img)
        labs.append(lab)
        fields.append(_smooth(SMALL, frng, 2.0 + 0.3 * k))
    return imgs, labs, fields


# ============================================================================ numpy statistics
class TestAtlasStats(unittest.TestCase):

    def test_matches_atlas_jacw_build(self):
        spec = importlib.util.spec_from_file_location("atlas_jacw", os.path.join(REPO, "scripts", "atlas_jacw.py"))
        aj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aj)
        imgs, labs, fields = _small_group()
        n = len(imgs)
        tmp = tempfile.mkdtemp(prefix="bgr_tplp_jacw_")
        try:
            proc, fdir = os.path.join(tmp, "p"), os.path.join(tmp, "f")
            os.makedirs(fdir)
            for k in range(n):
                name = "s%d_T1w" % k
                os.makedirs(os.path.join(proc, name))
                nib.save(nib.Nifti1Image(imgs[k], np.eye(4)), os.path.join(proc, name, "image.nii.gz"))
                nib.save(nib.Nifti1Image(labs[k], np.eye(4)), os.path.join(proc, name, "labels_dkt31aseg.nii.gz"))
                nib.save(nib.Nifti1Image(fields[k], np.eye(4)), os.path.join(fdir, name + "_fwd.nii.gz"))
            out = os.path.join(tmp, "o")
            with contextlib.redirect_stdout(io.StringIO()):
                aj.build(argparse.Namespace(out=out, processed_dir=proc, label_name="dkt31aseg", subjects_file=None,
                                            fwd=os.path.join(fdir, "{subject_dir}_fwd.nii.gz"), components="xyz",
                                            signs="+++", units="mm", eval_summary=None, identity=False, workers=1))
            ref = {k: _read(os.path.join(out, k + ".nii.gz")) for k in ("atlas", "atlas_seg", "atlas_mean",
                                                                         "atlas_seg_vote")}
            with open(os.path.join(out, "atlas_jacw.json")) as f:
                info = json.load(f)
            acc = AS.JacobianAtlasAccumulator(n, SMALL, np.uint16)
            for k in reversed(range(n)):                 # order does not matter
                acc.add(k, F.warp(imgs[k], fields[k], 1), F.warp(labs[k], fields[k], 0), fields[k])
            st = acc.finish()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        d = float(np.max(np.abs(st["A_J"].astype(np.float64) - ref["atlas"])))
        _say("accumulator vs atlas_jacw.build: atlas max |diff| %.2e, label changed %.4f (ref %.4f), "
             "J <= 0 %d (ref %d), zero-weight %d"
             % (d, st["label_changed_frac_in_brain"], info["label_changed_frac_in_brain"],
                st["nonpositive_jacobian_voxels"], info["nonpositive_jacobian_voxels"], st["zero_weight_voxels"]))
        self.assertLess(d, 1e-6)
        self.assertLess(float(np.max(np.abs(st["mean"] - ref["atlas_mean"]))), 1e-6)
        np.testing.assert_array_equal(st["wvote"], ref["atlas_seg"])
        np.testing.assert_array_equal(st["vote"], ref["atlas_seg_vote"])
        self.assertEqual(st["wvote"].dtype, np.uint16)
        self.assertGreater(st["label_changed_frac_in_brain"], 0.0)       # the weights matter (non-tied)
        self.assertAlmostEqual(st["label_changed_frac_in_brain"], info["label_changed_frac_in_brain"], places=9)
        self.assertEqual(st["nonpositive_jacobian_voxels"], info["nonpositive_jacobian_voxels"])
        self.assertEqual(st["zero_weight_voxels"], info["zero_weight_voxels"])
        self.assertEqual(st["n"], n)
        self.assertEqual(sorted(st["sums"]), sorted(AS.SUM_KEYS))
        self.assertTrue(all(v.dtype == np.float32 for v in st["sums"].values()))
        self.assertGreater(float(np.max(np.abs(st["A_J"] - st["mean"]))), 1e-3)   # J varies

    def test_stats_match_group_stats_and_zero_head(self):
        imgs, labs, fields = _small_group(seed=3)
        n = len(imgs)
        acc = AS.JacobianAtlasAccumulator(n, SMALL, np.uint16)
        for k in range(n):
            acc.add(k, F.warp(imgs[k], fields[k], 1), F.warp(labs[k], fields[k], 0), fields[k])
        st = acc.finish()
        s = {k: tf.constant(v[None, ..., None]) for k, v in st["sums"].items()}
        ref = TPL.group_stats(s["S_wW"], s["S_w"], s["S_W"], s["S_WW"], s["S_l"], s["S_c"], n)
        for a, b in (("A_J", "A"), ("mean", "M"), ("SD", "SD"), ("L", "L"), ("support", "support")):
            np.testing.assert_allclose(st[a], ref[b].numpy()[0, ..., 0], atol=2e-5, err_msg=a)
        np.testing.assert_array_equal(st["mask"], ref["mask"].numpy()[0, ..., 0] > 0)
        np.testing.assert_array_equal(st["mask"], st["support"] >= 0.5)
        # learned with the zero-initialised head == jacw exactly
        T, delta, m, sc = TP.apply_head(TemplateHead(TemplateHeadConfig(channels=8)), st)
        np.testing.assert_array_equal(T, st["A_J"])
        self.assertEqual(float(np.abs(delta).max()), 0.0)
        T0, d0, m0, s0 = TP.apply_head(None, st)
        np.testing.assert_array_equal(T0, st["A_J"])
        self.assertEqual((m, sc), (m0, s0))
        mk = st["mask"]
        self.assertAlmostEqual(m, float(st["A_J"][mk].mean()), places=4)
        self.assertAlmostEqual(sc, float(st["A_J"][mk].std()), places=4)
        free_memory()

    def test_missing_subject(self):
        acc = AS.JacobianAtlasAccumulator(2, SMALL, np.uint16)
        acc.add(0, np.ones(SMALL, np.float32), np.ones(SMALL, np.uint16), np.zeros(SMALL + (3,), np.float32))
        with self.assertRaises(RuntimeError):
            acc.finish()
        with self.assertRaises(ValueError):
            AS.stats_from_sums(*([np.zeros(SMALL)] * 6), n=0)


# ============================================================================ resolve_template
class TestResolveTemplate(unittest.TestCase):

    HEAD = _head_record(TemplateHeadConfig())

    def test_auto_table(self):
        cases = [
            (("deform", self.HEAD, True, 1), ("mean", "0")),
            (("rigid", self.HEAD, True, 5), ("mean", "1")),
            (("affine", self.HEAD, True, 5), ("mean", "1")),
            (("deform", None, True, 5), ("mean", "2")),
            (("affine+deform", None, False, 5), ("mean", "2")),
            (("deform", V1_RECORD, True, 5), ("jacw", "3")),
            (("deform", V1_RECORD, False, 5), ("jacw", "3")),
            (("deform", self.HEAD, False, 5), ("jacw", "4")),
            (("affine+deform", self.HEAD, False, 5), ("jacw", "4")),
            (("deform", self.HEAD, True, 5), ("learned", "5")),
            (("affine+deform", self.HEAD, True, 5), ("jacw", "5b")),
        ]
        for (branches, rec, full, n), want in cases:
            used, rule, reason = TP.resolve_template("auto", branches, rec, full, n)
            self.assertEqual((used, rule), want, (branches, full, n))
            self.assertIn("auto rule %s" % rule, reason)
        self.assertTrue(TP.has_head(self.HEAD))
        self.assertFalse(TP.has_head(V1_RECORD) or TP.has_head(None))

    def test_explicit_modes(self):
        ok = TP.resolve_template
        self.assertEqual(ok("mean", "rigid", self.HEAD, True, 1)[:2], ("mean", None))
        self.assertEqual(ok("jacw", "deform", None, False, 2)[:2], ("jacw", None))
        self.assertEqual(ok("jacw", "affine+deform", self.HEAD, True, 2)[:2], ("jacw", None))
        self.assertEqual(ok("learned", "deform", self.HEAD, True, 2)[:2], ("learned", None))
        used, _, reason = ok("learned", "affine+deform", self.HEAD, True, 2)
        self.assertEqual(used, "learned")
        self.assertIn("det(A_i)", reason)
        bad = [("jacw", "rigid", self.HEAD, True, 3, "--branches deform or affine+deform"),
               ("learned", "affine", self.HEAD, True, 3, "--branches deform or affine+deform"),
               ("learned", "deform", None, True, 3, "no template record"),
               ("learned", "deform", V1_RECORD, True, 3, "head 'none'"),
               ("learned", "deform", self.HEAD, False, 3, "full level chain"),
               ("jacw", "deform", self.HEAD, True, 1, "at least 2 subjects"),
               ("x", "deform", None, True, 3, "must be one of")]
        for req, br, rec, full, n, msg in bad:
            with self.assertRaises(ValueError) as cm:
                ok(req, br, rec, full, n)
            self.assertIn(msg, str(cm.exception))

    def test_cli(self):
        tmp = tempfile.mkdtemp(prefix="bgr_tplp_cli_")
        try:
            ck, proc = os.path.join(tmp, "ck"), os.path.join(tmp, "proc")
            os.makedirs(ck)
            os.makedirs(proc)

            def parse(*extra):
                return CLI.parse_args(["run", "--checkpoint", ck, "--processed-dir", proc,
                                       "--out", os.path.join(tmp, "out")] + list(extra))
            self.assertEqual(parse().template, "auto")
            for mode in TP.MODES:
                self.assertEqual(parse("--template", mode).template, mode)
            self.assertEqual(parse("--branches", "rigid", "--template", "mean").template, "mean")
            self.assertEqual(tuple(CLI.TEMPLATE_MODES), TP.MODES)
            for mode in ("jacw", "learned"):
                for br in ("rigid", "affine"):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                        parse("--branches", br, "--template", mode)
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("--template %s needs --branches deform or affine+deform" % mode, err.getvalue())
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                CLI.parse_args(["check-streaming", "--checkpoint", ck, "--processed-dir", proc,
                                "--out", os.path.join(tmp, "c.json"), "--template", "jacw"])
            self.assertIn("unrecognized arguments: --template", err.getvalue())
            out = os.path.join(tmp, "out2")                    # new outputs are overwrite-protected
            os.makedirs(out)
            open(os.path.join(out, "template_stats.npz"), "w").close()
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                CLI.parse_args(["run", "--checkpoint", ck, "--processed-dir", proc, "--out", out])
            self.assertIn("already holds outputs (template_stats.npz)", err.getvalue())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================ loader
class TestTemplateLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="bgr_tplp_load_")
        cls.hc = TemplateHeadConfig(channels=8, dtype="float16", seed=4)
        cls.head = _random_head(cls.hc, 1)
        cls.weights = [v.numpy() for v in cls.head.variables]
        args = default_args(4)
        cls.ck_head = _save_run(cls.tmp, "head", _level4(5), args, head=cls.head, record=_head_record(cls.hc))
        cls.ck_v1 = _save_run(cls.tmp, "v1", _level4(6), args, record=V1_RECORD)
        cls.ck_old = _save_run(cls.tmp, "old", _level4(7), args)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        free_memory()

    def test_head_restored_float32(self):
        loaded = LD.load_model(self.ck_head, "deform")
        t = loaded.template
        self.assertEqual(sorted(t), ["head", "head_dtype", "record"])
        self.assertEqual(t["head_dtype"], {"checkpoint": "float16", "used": "float32"})
        self.assertEqual(t["record"]["head_config"], self.hc.to_record())
        head = t["head"]
        self.assertEqual(head.config.dtype, "float32")
        self.assertEqual(head.config.channels, 8)
        self.assertTrue(all(lay.compute_dtype == "float32" for lay in head.hidden + [head.out_conv]))
        got = [v.numpy() for v in head.variables]
        self.assertEqual(len(got), len(self.weights))
        for a, b in zip(got, self.weights):
            np.testing.assert_array_equal(a, b)
        head2, rec, prefix = LD.load_template_head(self.ck_head)
        self.assertEqual(rec["head"], "h1")
        self.assertEqual(prefix, os.path.abspath(self.ck_head))
        for a, b in zip([v.numpy() for v in head2.variables], self.weights):
            np.testing.assert_array_equal(a, b)
        del loaded, head, head2
        free_memory()

    def test_v1_old_and_bad_records(self):
        loaded = LD.load_model(self.ck_v1, "deform")
        self.assertEqual((loaded.template["head"], loaded.template["head_dtype"]), (None, None))
        self.assertEqual(loaded.template["record"]["head"], "none")
        self.assertIsNone(LD.load_model(self.ck_old, "rigid").template)
        for ck in (self.ck_v1, self.ck_old):
            with self.assertRaises(LD.LoaderError) as cm:
                LD.load_template_head(ck)
            self.assertIn("no template head", str(cm.exception))
        # a bad record (unknown key) and a head record whose checkpoint lacks the head
        bad = os.path.join(self.tmp, "bad")
        shutil.copytree(os.path.join(self.tmp, "v1"), bad)
        cfg_path = os.path.join(bad, "config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
        cfg["template"]["bogus"] = 1
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        prefix = self.ck_v1.replace(os.path.join(self.tmp, "v1"), bad)
        with self.assertRaises(LD.LoaderError) as cm:
            LD.load_model(prefix, "deform")
        self.assertIn("bad template record", str(cm.exception))
        cfg["template"] = _head_record(self.hc)
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        with self.assertRaises(LD.LoaderError) as cm:
            LD.load_model(prefix, "deform")
        self.assertIn("restore of", str(cm.exception))
        free_memory()


# ============================================================================ end to end
class TestTemplateRun(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="bgr_tplp_run_")
        cls.proc = os.path.join(cls.tmp, "proc")
        cls.dirs, cls.images = write_subjects(cls.proc, 3, textured=True, seed=2)
        cls.sdirs = [os.path.basename(d) for d in cls.dirs]
        cls.labels = [_read(os.path.join(d, "labels_dkt31aseg.nii.gz")) for d in cls.dirs]
        cls.hc = TemplateHeadConfig(channels=8, dtype="float16", seed=4)
        args = default_args(4)
        cls.ck_old = _save_run(cls.tmp, "old", _level4(5), args)
        cls.ck_head = _save_run(cls.tmp, "head", _level4(5), args, head=_random_head(cls.hc, 2),
                                record=_head_record(cls.hc))
        m2, frozen, cascade = _level2_cascade(3)
        cls.ck_l2 = _save_run(cls.tmp, "l2head", m2, default_args(2), head=_random_head(cls.hc, 3),
                              record=_head_record(cls.hc), extra=frozen.checkpoint_extra(), cascade=cascade)
        del m2, frozen
        free_memory()
        cls.res = {}
        runs = (("old_default", cls.ck_old, ("--branches", "deform")),
                ("old_mean", cls.ck_old, ("--branches", "deform", "--template", "mean")),
                ("rigid_auto", cls.ck_head, ("--branches", "rigid")),
                ("rigid_mean", cls.ck_head, ("--branches", "rigid", "--template", "mean")),
                ("affine_auto", cls.ck_head, ("--branches", "affine")),
                ("affine_mean", cls.ck_head, ("--branches", "affine", "--template", "mean")),
                ("learned_rc", cls.ck_head, ("--branches", "deform", "--recenter", "1")),
                ("affdef", cls.ck_head, ("--branches", "affine+deform")),
                ("l2_lv4", cls.ck_l2, ("--branches", "deform", "--levels", "4")),
                ("refuse_nohead", cls.ck_old, ("--branches", "deform", "--template", "learned")),
                ("refuse_partial", cls.ck_l2, ("--branches", "deform", "--levels", "4", "--template", "learned")))
        with _OpDeterminism():
            for name, ck, extra in runs:
                cls.res[name] = cls._run(ck, name, *extra)
            orig = TP.apply_head

            def nan_head(head, stats):
                T, d, m, s = orig(head, stats)
                T = T.copy()
                T[80, 100, 90] = np.nan
                return T, d, m, s
            with mock.patch.object(TP, "apply_head", side_effect=nan_head):
                cls.res["nan"] = cls._run(cls.ck_old, "nan", "--branches", "deform", "--template", "jacw")

    @classmethod
    def _run(cls, ck, name, *extra):
        out = os.path.join(cls.tmp, "out_" + name)
        args = CLI.parse_args(["run", "--checkpoint", ck, "--processed-dir", cls.proc, "--out", out,
                               "--check-internal", "0", "--store-dir", os.path.join(cls.tmp, "store")]
                              + list(extra))
        code = PR.run_predict(args, configure_device=False)
        free_memory()
        with open(os.path.join(out, "predict.json")) as f:
            return code, json.load(f), out

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        free_memory()

    def _ok(self, name):
        code, rec, out = self.res[name]
        self.assertEqual(code, 0, (name, rec.get("message")))
        self.assertEqual(set(rec), set(PR.PREDICT_KEYS))
        return rec, out

    def _same_outputs(self, a, b):
        ra, oa = self._ok(a)
        rb, ob = self._ok(b)
        self.assertEqual(ra["outputs"], rb["outputs"])
        self.assertEqual(sorted(os.listdir(oa)), sorted(os.listdir(ob)))
        ha, hb = _nifti_hashes(oa), _nifti_hashes(ob)
        self.assertEqual(sorted(ha), sorted(hb))
        self.assertEqual(ha, hb, (a, b))
        return ra, rb

    def test_default_equals_mean(self):
        r0, r1 = self._same_outputs("old_default", "old_mean")
        self.assertEqual(r0["template"], {"requested": "auto", "used": "mean", "rule": "2",
                                          "reason": "auto rule 2: " + TP.AUTO_RULES["2"]})
        self.assertEqual((r1["template"]["requested"], r1["template"]["used"], r1["template"]["rule"]),
                         ("mean", "mean", None))
        names = sorted(os.listdir(self.res["old_default"][2]))
        self.assertEqual([n for n in names if n.startswith("atlas")], ["atlas.nii.gz", "atlas_seg.nii.gz"])
        self.assertNotIn("template_stats.npz", names)

    def test_linear_branches_on_head_checkpoint_are_mean(self):
        for br in ("rigid", "affine"):
            ra, _ = self._same_outputs(br + "_auto", br + "_mean")
            self.assertEqual((ra["template"]["used"], ra["template"]["rule"]), ("mean", "1"))

    def test_learned_with_recenter(self):
        rec, out = self._ok("learned_rc")
        t = rec["template"]
        _say("learned: m %.4f s %.4f delta rms rel %.4g max %.4g support %d zero-weight %d J<=0 %d changed %.4f"
             % (t["m"], t["s"], t["delta_rms_rel"], t["delta_max_abs"], t["support_voxels"], t["zero_weight_voxels"],
                t["nonpositive_jacobian_voxels"], t["label_changed_frac_in_brain"]))
        self.assertEqual(set(t), TEMPLATE_REC_KEYS)
        self.assertEqual((t["requested"], t["used"], t["rule"], t["n"]), ("auto", "learned", "5", 3))
        self.assertEqual(t["head"], self.hc.to_record())
        self.assertEqual(t["head_dtype"], {"checkpoint": "float16", "used": "float32"})
        self.assertGreater(t["delta_rms_rel"], 1e-4)
        self.assertEqual(sorted(t["timing_s"]), ["head", "stats", "write"])
        for f in TEMPLATE_FILES + LEARNED_FILES + ("template_stats.npz",):
            self.assertIn(f, rec["outputs"])
            self.assertTrue(os.path.isfile(os.path.join(out, f)), f)
        self.assertEqual(rec["recenter"]["status"], "ok")
        hist = [h["mean_mm"] for h in rec["recenter"]["centrality_by_round"]]
        self.assertLess(hist[1], hist[0])
        # reference: an accumulator fed with the WRITTEN (re-centred) fields
        acc = AS.JacobianAtlasAccumulator(3, CN.GRID_SHAPE, self.labels[0].dtype)
        for k, s in enumerate(self.sdirs):
            fwd = _read(os.path.join(out, s + "_fwd.nii.gz")).astype(np.float32)    # 1 mm grid: mm == vox
            moved, wl = CN.moved_and_labels(self.images[k], self.labels[k], fwd)
            np.testing.assert_array_equal(moved, _read(os.path.join(out, s + "_moved.nii.gz")))
            acc.add(k, moved, wl, fwd)
            del fwd, moved, wl
        st = acc.finish()
        rd = {f: _read(os.path.join(out, f)) for f in TEMPLATE_FILES + LEARNED_FILES}
        np.testing.assert_allclose(rd["atlas_jacw.nii.gz"], st["A_J"], atol=1e-6)
        np.testing.assert_allclose(rd["atlas_mean.nii.gz"], st["mean"], atol=1e-6)
        np.testing.assert_array_equal(rd["atlas_seg.nii.gz"], st["wvote"])
        np.testing.assert_array_equal(rd["atlas_seg_vote.nii.gz"], st["vote"])
        np.testing.assert_array_equal(rd["atlas.nii.gz"], rd["atlas_learned.nii.gz"])
        np.testing.assert_allclose(rd["atlas.nii.gz"], rd["atlas_jacw.nii.gz"] + rd["atlas_delta.nii.gz"], atol=1e-6)
        self.assertEqual(t["support_voxels"], int(st["mask"].sum()))
        self.assertEqual(t["zero_weight_voxels"], st["zero_weight_voxels"])
        self.assertEqual(t["nonpositive_jacobian_voxels"], st["nonpositive_jacobian_voxels"])
        head, _, _ = LD.load_template_head(self.ck_head)
        T, delta, m, s = TP.apply_head(head, st)
        np.testing.assert_allclose(rd["atlas_learned.nii.gz"], T, atol=1e-5)
        self.assertAlmostEqual(t["m"], m, places=5)
        self.assertAlmostEqual(t["s"], s, places=5)
        self.assertEqual(float(np.abs(delta[~st["mask"] & (st["support"] == 0)]).max()), 0.0)  # support mask
        with np.load(os.path.join(out, "template_stats.npz")) as z:
            self.assertEqual(sorted(z.files), sorted(AS.SUM_KEYS + ("n", "m", "s")))
            self.assertEqual(int(z["n"]), 3)
            self.assertAlmostEqual(float(z["m"]), t["m"], places=5)
            self.assertAlmostEqual(float(z["s"]), t["s"], places=5)
            for k in AS.SUM_KEYS:
                self.assertEqual(z[k].dtype, np.float32)
                np.testing.assert_allclose(z[k], st["sums"][k], rtol=1e-6, atol=1e-5, err_msg=k)
        del st, rd, acc, head
        free_memory()

    def test_affine_deform_is_jacw(self):
        rec, out = self._ok("affdef")
        t = rec["template"]
        self.assertEqual((t["used"], t["rule"], t["head"], t["head_dtype"]), ("jacw", "5b", None, None))
        self.assertIn("det(A_i)", t["reason"])
        self.assertEqual(float(t["delta_rms_rel"]), 0.0)
        for f in TEMPLATE_FILES + ("template_stats.npz",):
            self.assertTrue(os.path.isfile(os.path.join(out, f)), f)
        for f in LEARNED_FILES:
            self.assertFalse(os.path.exists(os.path.join(out, f)), f)
        np.testing.assert_array_equal(_read(os.path.join(out, "atlas.nii.gz")),
                                      _read(os.path.join(out, "atlas_jacw.nii.gz")))

    def test_partial_plan_is_jacw(self):
        rec, out = self._ok("l2_lv4")
        self.assertEqual((rec["template"]["used"], rec["template"]["rule"]), ("jacw", "4"))
        self.assertEqual(rec["levels"]["selected"], [4])
        self.assertTrue(os.path.isfile(os.path.join(out, "atlas_jacw.nii.gz")))
        self.assertFalse(os.path.exists(os.path.join(out, "atlas_learned.nii.gz")))

    def test_refusals_exit2(self):
        for name, msg in (("refuse_nohead", "needs a checkpoint with a template head"),
                          ("refuse_partial", "full level chain")):
            code, rec, out = self.res[name]
            self.assertEqual(code, CLI.EXIT_INPUT, rec["message"])
            self.assertEqual(rec["status"], "error")
            self.assertIn(msg, rec["message"])
            self.assertEqual(rec["template"], {"requested": "learned"})
            self.assertFalse(glob.glob(os.path.join(out, "*.nii.gz")))

    def test_nonfinite_template_exit3(self):
        code, rec, out = self.res["nan"]
        self.assertEqual(code, CLI.EXIT_NONFINITE, rec["message"])
        self.assertEqual(rec["status"], "nonfinite")
        self.assertIn("non-finite jacw template", rec["message"])
        self.assertEqual(rec["template"]["nonfinite_values"], 1)
        self.assertFalse(glob.glob(os.path.join(out, "atlas*")))
        self.assertFalse(os.path.exists(os.path.join(out, "template_stats.npz")))
        for s in self.sdirs:
            self.assertTrue(os.path.isfile(os.path.join(out, s + "_fwd.nii.gz")))
        self.assertEqual(rec["outputs"][-1], "predict.json")
        self.assertNotIn("atlas.nii.gz", rec["outputs"])


if __name__ == "__main__":
    unittest.main()
