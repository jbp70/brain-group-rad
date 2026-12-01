"""Learned template V3 (--train-parts template_head; learned-template design 8.1-8.3, section 14
tests 4 (V3 part), 8, 9, 13, 14; NITs N2-1..N2-4).

Level-1 deform steps do not fit the local GPU, so the Trainer tests run at LEVEL-4 shapes
(40 x 56 x 48; the template functions and the chunked forward are shape-generic, the level-1
restriction is a parser rule):

* test 8 (TestChunkedForward): `chunked_forward.deform_eval(model, x, chunk)` == the model's
  eval-mode deform call for N 5 (config B, split group conv, randomised weights incl. BN
  statistics), float32 <= 1e-4 voxels; mixed_float16 + float32_fine recorded (bound 1e-2);
  precondition errors.
* tests 9 / 4 (TestTemplateStep): the V3 step trains the head only (loss decreases on a fixed
  group, every model variable incl. BN statistics bitwise unchanged, n_vars_updated == head
  variables, trace once), the chunked path gives the unchunked loss, Trainer errors.
* test 14 (TestPostprocessOnehot): DeformPostprocess(with_onehot=False) = the default dict minus
  'onehot', same generator draws; default graph unchanged.
* test 13 (TestCheckerCompat): check_mixed_run with r_level1.sh's fixed flags passes on run dirs
  written from the real V0 / V3 step logs and main.py's record builders; the v1.0 init record fails.
"""
from tests import tf_setup  # noqa: F401  (log level, TF32 off, GPU memory growth)

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from data_loading import params as P
from data_loading.postprocess import DeformPostprocess
from models import chunked_forward as CF
from models.group_net import GroupRegLevelModel
from models.template_config import TemplateConfig, TemplateHeadConfig
from models.template_head import TemplateHead
from runtime import args as A
from runtime import checkpoint as C
from runtime import fixed_data as fd
from runtime import optimizers as O
from runtime import template as TPL
from runtime.logging import RunLogger, make_run_dir
from runtime.run import DEFORM_DIAG_KEYS, DEFORM_LOSS_KEYS, ENC_GRAD_KEYS, PAIR_COUNT_KEY, Trainer, TrainConfig
from runtime.schedulers import ScheduleConfig
from tests.runtime_helpers import free_memory, narrow_config, synthetic_group, tiny_config
from tests.test_cascade import randomize
from tests.test_check_mixed_run import cmr

LEVEL = 4
N = 4
FEAT_KEYS = ("diag_feat_spread", "diag_feat_rel_spread", "diag_dead_frac")


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


# ---------------------------------------------------------------------------- test 8
class TestChunkedForward(unittest.TestCase):
    N5 = 5

    def tearDown(self):
        tf.keras.mixed_precision.set_global_policy("float32")
        free_memory()

    def model(self, seed, **kw):
        m = GroupRegLevelModel(LEVEL, narrow_config(group_config="B", deform_decoder=True, dropout=0.0, seed=1),
                               split_group_conv=True, lean_sampler=True, **kw).build_model(self.N5)
        randomize(m, seed, 0.02)
        return m

    def compare(self, model, chunk):
        x = tf.constant(fd.synthetic_deform_group(LEVEL, self.N5, seed=0)["images"])
        ref = model(x, task="deform", training=False)
        got = tf.function(lambda t: CF.deform_eval(model, t, chunk))(x)
        self.assertEqual(sorted(got), ["u", "u_inv", "v", "v_raw"])
        return {k: max_abs(got[k].numpy(), ref[k].numpy()) for k in ("v_raw", "v", "u", "u_inv")}, ref

    def test_matches_model_fp32(self):
        model = self.model(7)
        for chunk in (2, 5):
            d, ref = self.compare(model, chunk)
            print("\n[chunked] fp32 chunk %d max |diff| (vox) %s; max |u| %.3g" % (
                chunk, d, float(tf.reduce_max(tf.abs(ref["u"])))), file=sys.stderr)
            self.assertGreater(float(tf.reduce_max(tf.abs(ref["u"]))), 1e-2)     # non-trivial fields
            for k, v in d.items():
                self.assertLessEqual(v, 1e-4, (chunk, k))

    def test_matches_model_mixed_float32_fine(self):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        model = self.model(8, deform_decoder_dtype="float32_fine")
        d, _ = self.compare(model, 2)
        print("\n[chunked] mixed_float16 + float32_fine chunk 2 max |diff| (vox) %s" % d, file=sys.stderr)
        for k, v in d.items():
            self.assertLessEqual(v, 1e-2, k)

    def test_preconditions(self):
        for gc in ("A", "E"):
            m = GroupRegLevelModel(LEVEL, narrow_config(group_config=gc, deform_decoder=True), split_group_conv=True)
            with self.assertRaisesRegex(ValueError, "without encoder group blocks"):
                CF.deform_eval(m, tf.zeros((2,) + tuple(P.LEVEL_SHAPE[LEVEL]) + (1,)), 2)
        m = GroupRegLevelModel(LEVEL, narrow_config(group_config="B", deform_decoder=True))
        with self.assertRaisesRegex(ValueError, "split_group_conv True"):
            CF.check_supported(m, 2)
        m = GroupRegLevelModel(LEVEL, narrow_config(group_config="B", deform_decoder=False), split_group_conv=True)
        with self.assertRaisesRegex(ValueError, "deform decoder"):
            CF.check_supported(m, 2)
        m = GroupRegLevelModel(LEVEL, narrow_config(group_config="B", deform_decoder=True), split_group_conv=True)
        for bad in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "chunk must be an integer >= 1"):
                CF.check_supported(m, bad)
        with self.assertRaisesRegex(ValueError, "built model"):
            CF.check_supported(m, 2)


# ---------------------------------------------------------------------------- tests 9 / 4
def v3_config(chunk=0, **kw):
    return TemplateConfig(head="h1", head_config=TemplateHeadConfig(), lambda_fwd_ncc=1.0,
                          train_parts="template_head", reg_chunk=chunk, **kw)


class TrainerBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dgroup = fd.synthetic_deform_group(LEVEL, N, seed=0)
        cls.S = synthetic_group(LEVEL, N, "rigid", seed=0)["S"]

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bgr_tpl_v3_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        free_memory()

    def make_model(self, group_config="A", split=False):
        model = GroupRegLevelModel(LEVEL, narrow_config(dropout=0.0, seed=1, deform_decoder=True,
                                                        group_config=group_config),
                                   gradient_checkpointing="full", lean_sampler=True,
                                   split_group_conv=split).build_model(N)
        model.set_bn_stats_frozen(True)
        return model

    def make(self, template, head, parts="template_head", model=None, logger=None, **cfg_kw):
        model = model or self.make_model()
        cfg = TrainConfig(level=LEVEL, group_size=N, steps=100, val_every=0, log_every=1,
                          task_ratio={"deform": 1.0},
                          schedule=ScheduleConfig("constant", base_lr=1e-3, total_steps=100, warmup_steps=0),
                          seed=0, lean_sampler=True, flip_prob=0.0, train_parts=parts, template=template, **cfg_kw)
        return Trainer(model, O.make_optimizer("adam", lr=1e-3), {"deform": fd.FixedGroupSource(self.dgroup["batch"])},
                       self.S, cfg, logger=logger, template_head=head)


class TestTemplateStep(TrainerBase):
    def test_v3_trains_head_only(self):
        """Tests 9 and 4 (V3 part)."""
        head = TemplateHead(TemplateHeadConfig())
        paths = make_run_dir(self.tmp, "v3")
        logger = RunLogger(paths, backend="jsonl", tensorboard=False, quiet=True)
        model = self.make_model()
        randomize(model, 11, 0.01)                # non-zero registration fields
        tr = self.make(v3_config(), head, model=model, logger=logger)
        self.assertFalse(tr.postprocess["deform"].with_onehot)
        hv = list(head.trainable_variables)
        self.assertEqual([v.ref() for v in tr.train_variables], [v.ref() for v in hv])
        before = [v.numpy().copy() for v in model.variables]
        x = tf.constant(self.dgroup["images"])
        outs = (("deform", "u"), ("rigid", "A"), ("affine", "A"))
        out0 = [model(x, task=t, training=False)[k].numpy() for t, k in outs]
        losses = []
        for _ in range(30):
            res = tr.train_step("deform", self.dgroup["batch"])
            self.assertTrue(res["finite"])
            self.assertEqual(res["n_vars_updated"], len(hv))
            losses.append(res["loss"])
        print("\n[v3] loss %.5f -> %.5f (first / last 5 mean %.5f / %.5f)" % (
            losses[0], losses[-1], np.mean(losses[:5]), np.mean(losses[-5:])), file=sys.stderr)
        self.assertLess(np.mean(losses[-5:]), np.mean(losses[:5]))
        self.assertTrue(all(np.array_equal(a, v.numpy()) for a, v in zip(before, model.variables)))
        for (t, k), ref in zip(outs, out0):
            np.testing.assert_array_equal(model(x, task=t, training=False)[k].numpy(), ref)
        self.assertEqual(tr.trace_counts, {"deform": 1})
        # test 4 (V3): gradients for the head only; no encoder gradient, no backward-loss key
        self.assertEqual((res["diag_enc_grad_norm_raw"], res["diag_enc_grad_norm_eff"]), (0.0, 0.0))
        want = [k for k in TPL.TRAIN_LOG_KEYS if k != "fwd_dice"]
        self.assertTrue(all(k in res for k in want), [k for k in want if k not in res])
        self.assertFalse([k for k in DEFORM_LOSS_KEYS if k != "loss" and k in res])
        self.assertTrue(all(k in res for k in DEFORM_DIAG_KEYS))
        self.assertGreater(res["diag_u_max_vox"], 1e-3)
        self.assertGreater(res["delta_rms_rel"], 0.0)
        opt_shapes = sorted(tuple(v.shape) for v in O.inner_optimizer(tr.optimizer).variables() if v.shape.rank)
        self.assertEqual(opt_shapes, sorted([tuple(v.shape) for v in hv] * 2))
        # fit() + summary with a step that logs no backward-loss keys
        summary = tr.fit(3)
        logger.close()
        self.assertIsNone(summary["window_deform"])
        self.assertEqual(summary["trace_counts"], {"deform": 1})
        with open(logger.metrics_path) as f:
            recs = [json.loads(line)["data"] for line in f]
        logged = set().union(*[set(r) for r in recs])
        for k in want + ["loss", "grad_norm"] + list(ENC_GRAD_KEYS):
            self.assertIn("train_deform/" + k, logged)
        self.assertNotIn("train_deform/soft_dice_tmpl", logged)

    def test_chunked_step_matches_unchunked(self):
        model = self.make_model("B", split=True)
        randomize(model, 9, 0.02)                 # non-zero fields (the zero SVF head gives u = 0)
        res = {}
        for chunk in (0, 2):
            head = TemplateHead(TemplateHeadConfig())
            tr = self.make(v3_config(chunk), head, model=model)
            res[chunk] = tr.train_step("deform", self.dgroup["batch"])
            self.assertEqual(tr.trace_counts, {"deform": 1})
        d = abs(res[2]["loss"] - res[0]["loss"]) / abs(res[0]["loss"])
        print("\n[v3] chunked vs unchunked step loss rel diff %.2e" % d, file=sys.stderr)
        self.assertLessEqual(d, 1e-4)
        self.assertGreater(res[0]["diag_u_max_vox"], 1e-2)
        self.assertTrue(all(k in res[0] for k in FEAT_KEYS))
        self.assertFalse([k for k in FEAT_KEYS if k in res[2]])           # no decoder features held
        for k in ("diag_v_rms_vox", "diag_u_max_vox"):
            self.assertLessEqual(abs(res[2][k] - res[0][k]), 1e-4, k)

    def test_trainer_errors(self):
        head = TemplateHead(TemplateHeadConfig())
        model = self.make_model()
        cases = ((dict(template=TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="template_head"),
                       head=None), "needs a template head"),
                 (dict(template=v3_config(lambda_fwd_dice=1.0), head=head), "forward Dice"),
                 (dict(template=v3_config(), head=head, cascade_skip_prob=0.1), "no deform stage skip"),
                 (dict(template=v3_config(2), head=head), "without encoder group blocks"))
        for kw, msg in cases:
            with self.subTest(msg=msg):
                with self.assertRaises(ValueError) as cm:
                    self.make(model=model, **kw)
                self.assertIn(msg, str(cm.exception))


# ---------------------------------------------------------------------------- test 14
class TestPostprocessOnehot(unittest.TestCase):
    def tearDown(self):
        free_memory()

    def test_without_onehot(self):
        g = fd.synthetic_deform_group(LEVEL, N, seed=1)
        kw = dict(flip_prob=0.5, p_pdice=0.3, seed=5, min_pairs="n")
        a, b = DeformPostprocess(LEVEL, **kw), DeformPostprocess(LEVEL, **kw, with_onehot=False)
        self.assertTrue(a.with_onehot)
        for _ in range(3):                      # several draws: same RNG stream
            ra, rb = a(*g["batch"]), b(*g["batch"])
            self.assertEqual(sorted(rb), sorted(k for k in ra if k != "onehot"))
            self.assertIn("onehot", ra)
            for k in rb:
                np.testing.assert_array_equal(ra[k].numpy(), rb[k].numpy(), k)
            np.testing.assert_array_equal(a.generator.state.numpy(), b.generator.state.numpy())

    def test_default_graph_unchanged(self):
        g = fd.synthetic_deform_group(LEVEL, N, seed=1)
        spec = [tf.TensorSpec(np.shape(t), tf.as_dtype(np.asarray(t).dtype)) for t in g["batch"]]

        def types(**kw):
            pp = DeformPostprocess(LEVEL, seed=0, **kw)
            fn = tf.function(lambda img, lab: pp(img, lab), input_signature=spec)
            return [op.type for op in fn.get_concrete_function().graph.get_operations()]

        default, explicit, without = types(), types(with_onehot=True), types(with_onehot=False)
        self.assertEqual(default, explicit)
        self.assertIn("OneHot", default)
        self.assertNotIn("OneHot", without)
        # without = default minus the one-hot op (+ its constants) and its output Identity
        skip = ("OneHot", "Const", "Identity")
        self.assertEqual([t for t in default if t not in skip], [t for t in without if t not in skip])
        self.assertEqual(default.count("Identity") - without.count("Identity"), 1)


# ---------------------------------------------------------------------------- test 13
BASE_ARGV = ["--data", "/x/data", "--level", "1", "--cascade-from", "/x/r2/ckpt/last", "--level1-init",
             "/x/r1/ckpt/last", "--task-ratio", "deform:1", "--bn-recal-batches", "0", "--group-size", "8",
             "--deform-group-size", str(N), "--min-pairs", "n", "--p-pdice", "0.1"]
V0_ARGV = BASE_ARGV + ["--train-parts", "deform"]
V3_ARGV = BASE_ARGV + ["--train-parts", "template_head", "--template-head", "h1", "--lambda-fwd-ncc", "1"]
STEPS = 3


def r_level1_check(run_dir, steps=STEPS):
    """check_mixed_run with slurm/r_level1.sh's fixed flags (deform-only ratio, no recal, no skip)."""
    return cmr.check(run_dir, ["deform"], steps, expect_cascade=True, expect_cascade_stages=2,
                     expect_init_weights="full", expect_enc_grad=True, expect_min_pairs="n",
                     max_nonfinite_frac=0.06, max_window_nonfinite_frac=0.05, memory_budget_mb=36864,
                     project_steps=steps)


class TestCheckerCompat(TrainerBase):
    """Test 13 (R1-2 guard, N2-1 / N2-3)."""

    def records(self, args, model):
        """config.json blocks main.py writes for a fresh --level1-init run (design 6.1 / 6.3)."""
        l1 = GroupRegLevelModel(1, tiny_config(deform_decoder=True))      # level/parts only (unbuilt)
        src = {"checkpoint": "/x/r2/ckpt/last/last-15000", "source_config": "/x/r2/config.json",
               "source_level": 2, "source_step": 15000}
        init = C.cascade_init_record(l1, src)
        init["level1_init"] = {"checkpoint": "/x/r1/ckpt/last/last-6000", "source_config": "/x/r1/config.json",
                               "source_step": 6000, "fingerprints_checked": True, "restored_vars": 0}
        fp = C.weight_fingerprint(model)
        cascade = {"source_checkpoint": src["checkpoint"], "source_config": src["source_config"],
                   "source_level": 2, "source_step": 15000, "fingerprint": fp,
                   "S_rel_diff_vs_level4": 0.01, "S_rel_diff_vs_level2": 0.01, "skip_prob": 0.0,
                   "skip_stage": 2,
                   "stages": [{"level": 4, "checkpoint_key": "frozen_stage", "fingerprint": fp,
                               "origin_checkpoint": "/x/r4/ckpt/last/last-16000", "origin_step": 16000},
                              {"level": 2, "checkpoint_key": "model", "fingerprint": fp,
                               "origin_checkpoint": src["checkpoint"], "origin_step": 15000}],
                   "frozen_integration_grid": "current", "skip_mode": "off", "skip_probs": {},
                   "skip_consistency_warnings": []}
        extra = {"init_weights": init, "cascade": cascade,
                 "bn_recalibration": {"inherited_from": "/x/r1/config.json", "freeze": True, "batches": 0}}
        rec = A.template_record_from_args(args)
        if rec is not None:                     # N2-3: the record iff the template is on
            extra["template"] = rec
        return extra

    def write_run(self, name, argv, template, head):
        args = A.parse_args(argv)
        paths = make_run_dir(self.tmp, name)
        logger = RunLogger(paths, backend="jsonl", tensorboard=False, quiet=True)
        parts = args.train_parts
        tr = self.make(template, head, parts=parts, logger=logger, min_pairs="n", p_pdice=args.p_pdice)
        C.write_config(paths["config"], tr.model.config, A.args_to_dict(args), extra=self.records(args, tr.model))
        summary = tr.fit(STEPS)                 # real step result dicts, logged by fit()
        val = {"val_deform/template_dice": 0.8, "val_deform/pair_dice": 0.7, "val_deform/neg_jac_pct": 0.0,
               "val_deform/inv_consistency_mm": 0.05, "val_deform/centrality_mm": 1e-3,
               "val_deform_frozen/template_dice": 0.79, "val_deform_frozen/pair_dice": 0.69,
               "val_deform_frozen4/template_dice": 0.7, "val_deform_frozen4/pair_dice": 0.6,
               "val/wall_s": 30.0}
        if template is not None:
            val.update({"val_deform/" + k: 0.7 for k in TPL.VAL_KEYS})
        logger.log_metrics(STEPS, val)
        logger.close()
        with open(os.path.join(paths["root"], "fit_summary.json"), "w") as f:
            json.dump({"trace_counts": summary["trace_counts"], "nonfinite_total": summary["nonfinite_total"]}, f)
        os.makedirs(os.path.join(paths["root"], "val_png"), exist_ok=True)
        open(os.path.join(paths["root"], "val_png", "deform_step%07d.png" % STEPS), "wb").close()
        open(os.path.join(paths["ckpt_best"], "best-%d.index" % STEPS), "w").close()
        return paths["root"]

    def test_v0_and_v3_pass(self):
        d0 = self.write_run("v0", V0_ARGV, None, None)
        with open(os.path.join(d0, "config.json")) as f:
            self.assertNotIn("template", json.load(f))
        ok, res = r_level1_check(d0)
        self.assertTrue(ok, [(n, x) for n, p, x in res if not p])
        self.assertFalse([n for n, _, _ in res if n.startswith("template")])
        free_memory()
        d3 = self.write_run("v3", V3_ARGV, v3_config(), TemplateHead(TemplateHeadConfig()))
        ok, res = r_level1_check(d3)
        self.assertTrue(ok, [(n, x) for n, p, x in res if not p])
        names = [n for n, _, _ in res]
        for n in ("template_train", "template_val", "cascade_config", "cascade_stages", "enc_grad_deform",
                  "n_pairs_deform", "init_weights"):
            self.assertIn(n, names)
        with open(os.path.join(d3, "logs", "metrics.jsonl")) as f:
            logged = set().union(*[set(json.loads(line)["data"]) for line in f])
        self.assertIn("train_deform/" + PAIR_COUNT_KEY, logged)
        # the v1.0 init record ('via': 'level1_init', no cross_level) must fail
        bad = os.path.join(self.tmp, "v3_v10")
        shutil.copytree(d3, bad)
        with open(os.path.join(bad, "config.json")) as f:
            cfg = json.load(f)
        iw = cfg["init_weights"]
        iw["via"] = "level1_init"
        del iw["cross_level"]
        with open(os.path.join(bad, "config.json"), "w") as f:
            json.dump(cfg, f)
        ok, res = r_level1_check(bad)
        self.assertFalse(ok)
        self.assertEqual(sorted(n for n, p, _ in res if not p), ["cascade_config", "cascade_stages"])


if __name__ == "__main__":
    unittest.main()
