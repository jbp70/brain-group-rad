"""learned-template FEAT-001 (design 6.1, 6.2, 11, 12, 13; tests 4c, 5, 7, 12): --level1-init,
--train-parts, scripts/compare_checkpoint_parts.py.

* parser rules of --level1-init / --train-parts (exit 2) and TrainConfig.train_parts;
* test 4c: `Trainer._enc_grad_diagnostics` without encoder gradients returns finite zeros;
* test 5 at LEVEL-4 shapes (the level-1 restriction is a parser rule only; level-1 deform steps do
  not fit the local 6000 MB cap): ``train_parts 'deform'`` leaves the encoder, linear decoder,
  centering and every BN statistic bitwise unchanged, trains the deform decoder, keeps the rigid /
  affine outputs bitwise and holds optimizer slots for the deform decoder only; 'all' unchanged;
* test 7 through main.py: level 4 -> 2 -> level-1 source (BN recal + freeze), then a fresh level-1
  run with --level1-init (rigid only, lr 0, so ckpt/last must equal the source's model variables)
  and its resume; the documented failures; `C.load_level1_init` cases on copies of the source run;
* compare_checkpoint_parts.py on checkpoints written here (RunCheckpoint layout).
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

from tests import tf_setup  # noqa: F401  (log level, TF32 off, GPU memory growth)
from tests.runtime_helpers import free_memory, narrow_config, synthetic_group, TINY_ARGS
import numpy as np
import tensorflow as tf

import main as M
from models.config import ModelConfig
from models.group_net import GroupRegLevelModel
from runtime import args as A
from runtime import checkpoint as C
from runtime import fixed_data as fd
from runtime import optimizers as O
from runtime.run import TRAIN_PARTS, Trainer, TrainConfig
from runtime.schedulers import ScheduleConfig

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 4
COMMON = ["--log-backend", "jsonl", "--quiet", "true", "--seed", "0"]


def _parts_tool():
    spec = importlib.util.spec_from_file_location(
        "compare_checkpoint_parts", os.path.join(REPO, "scripts", "compare_checkpoint_parts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_parts(argv):
    """(exit code, stdout, stderr) of compare_checkpoint_parts.main(argv)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = _parts_tool().main(argv)
    return rc, out.getvalue(), err.getvalue()


def _model_keys(prefix):
    """{key: value} of every model variable (no optimizer slot) in checkpoint `prefix`."""
    return {k: tf.train.load_variable(prefix, k) for k, _ in tf.train.list_variables(prefix)
            if k.startswith("model/") and ".OPTIMIZER_SLOT" not in k}


class TestParser(unittest.TestCase):
    BASE = ["--data", "/x/data", "--level", "1", "--cascade-from", "/x/r2/ckpt/last"]
    V0 = BASE + ["--level1-init", "/x/r1/ckpt/last", "--train-parts", "deform", "--task-ratio", "deform:1",
                 "--bn-recal-batches", "0"]

    def fails(self, argv, msg=None):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            A.parse_args(argv)
        self.assertEqual(cm.exception.code, 2, err.getvalue())
        if msg:
            self.assertIn(msg, err.getvalue())

    def test_valid_and_defaults(self):
        self.assertEqual(A.TRAIN_PARTS, ("all", "deform", "template_head"))
        self.assertIs(TRAIN_PARTS, A.TRAIN_PARTS)
        a = A.parse_args(["--data", "/x"])
        self.assertEqual((a.level1_init, a.train_parts), (None, "all"))
        self.assertEqual(A.train_config_from_args(a).train_parts, "all")
        self.assertEqual(TrainConfig().train_parts, "all")
        a = A.parse_args(self.V0)
        self.assertEqual((a.level1_init, a.train_parts), ("/x/r1/ckpt/last", "deform"))
        self.assertEqual(A.train_config_from_args(a).train_parts, "deform")
        a = A.parse_args(self.BASE + ["--level1-init", "/x/r1", "--bn-recal-batches", "0"])   # V-all
        self.assertEqual(a.train_parts, "all")
        a = A.parse_args(self.V0[:-6] + ["--train-parts", "template_head", "--task-ratio", "deform:1",
                                         "--bn-recal-batches", "0", "--cascade-skip-deform", "4:0,2:0",
                                         "--template-head", "h1", "--lambda-fwd-ncc", "1",
                                         "--deform-group-size", "4"])
        self.assertEqual(a.train_parts, "template_head")

    def test_errors(self):
        r1 = ["--level1-init", "/x/r1"]
        self.fails(["--data", "/x", "--level", "2", "--cascade-from", "/x/r4"] + r1 + ["--bn-recal-batches", "0"],
                   "--level1-init needs --level 1")
        self.fails(["--data", "/x", "--level", "1"] + r1, "--level1-init needs --cascade-from")
        self.fails(self.BASE + r1 + ["--bn-recal-batches", "4"], "--level1-init needs --bn-recal-batches 0")
        self.fails(self.BASE + r1 + ["--init-weights", "/x/w"], "mutually exclusive")
        dfm = ["--task-ratio", "deform:1", "--train-parts", "deform"]
        self.fails(["--data", "/x", "--level", "2", "--cascade-from", "/x/r4"] + dfm, "--train-parts deform needs --level 1")
        self.fails(["--data", "/x", "--level", "1"] + dfm, "--train-parts deform needs --cascade-from")
        self.fails(self.BASE + dfm, "--train-parts deform needs --level1-init")
        self.fails(self.BASE + r1 + ["--bn-recal-batches", "0", "--train-parts", "deform",
                                     "--task-ratio", "rigid:1,deform:1"], "deform-only --task-ratio")
        self.fails(self.BASE + r1 + ["--bn-recal-batches", "0", "--train-parts", "template_head",
                                     "--task-ratio", "deform:1", "--cascade-skip-deform", "4:0.15,2:0.15"],
                   "no deform stage skip")
        self.fails(self.V0 + ["--train-parts", "bogus"], "invalid choice")


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rigid = synthetic_group(4, N, "rigid", seed=0)
        cls.dgroup = fd.synthetic_deform_group(4, N, seed=0)

    def tearDown(self):
        free_memory()

    def make(self, parts="all", ratio=None, **model_kw):
        model = GroupRegLevelModel(4, narrow_config(dropout=0.0, seed=1, deform_decoder=True),
                                   **model_kw).build_model(N)
        ratio = ratio or {"deform": 1.0}
        cfg = TrainConfig(level=4, group_size=N, steps=100, val_every=0, log_every=1, task_ratio=ratio,
                          schedule=ScheduleConfig("constant", base_lr=1e-3, total_steps=100, warmup_steps=0),
                          seed=0, lean_sampler=bool(model_kw.get("lean_sampler", False)), train_parts=parts)
        src = {"deform": fd.FixedGroupSource(self.dgroup["batch"]), "rigid": fd.FixedGroupSource(self.rigid["batch"])}
        return model, (lambda: Trainer(model, O.make_optimizer("adam", lr=1e-3), {t: src[t] for t in ratio},
                                       self.rigid["S"], cfg))


class TestEncGradDiagnostics(_Case):
    def test_no_encoder_gradient(self):        # design test 4c
        model, make = self.make()
        tr = make()
        vs = list(model.deform_decoder.trainable_variables)
        gs = [tf.ones_like(v) for v in vs]
        for post in (None, tf.constant(0.5)):
            d = tr._enc_grad_diagnostics(gs, vs, tf.constant(3.0), 1.0, post=post)
            for k in ("diag_enc_grad_norm_raw", "diag_enc_grad_norm_eff"):
                self.assertTrue(np.isfinite(float(d[k])), k)
                self.assertEqual(float(d[k]), 0.0, k)


class TestTrainParts(_Case):
    """Design test 5 at level-4 shapes (gradient checkpointing full, lean sampler, BN frozen)."""
    KW = dict(gradient_checkpointing="full", lean_sampler=True)

    def outputs(self, model, x):
        return {t: [a.numpy() for a in tf.nest.flatten(model(x, task=t, training=False))]
                for t in ("rigid", "affine")}

    def test_deform_parts(self):
        model, make = self.make("deform", **self.KW)
        model.set_bn_stats_frozen(True)
        tr = make()
        dec = list(model.deform_decoder.trainable_variables)
        self.assertEqual([v.ref() for v in tr.train_variables], [v.ref() for v in dec])
        frozen = (list(model.encoder.variables) + list(model.linear_decoder.variables)
                  + list(model.centering.variables))
        bn = [v for v in model.non_trainable_variables if "moving_" in v.name]
        self.assertTrue(bn)
        before = [v.numpy().copy() for v in frozen + bn]
        dec_before = [v.numpy().copy() for v in dec]
        x = tf.constant(self.dgroup["images"])
        out_before = self.outputs(model, x)
        for _ in range(3):
            res = tr.train_step("deform", self.dgroup["batch"])
            self.assertTrue(res["finite"])
            self.assertEqual(int(res["n_vars_updated"]), len(dec))
            self.assertEqual(float(res["diag_enc_grad_norm_raw"]), 0.0)
        self.assertTrue(all(np.array_equal(a, v.numpy()) for a, v in zip(before, frozen + bn)))
        self.assertFalse(all(np.array_equal(a, v.numpy()) for a, v in zip(dec_before, dec)))
        out_after = self.outputs(model, x)
        for t in out_before:
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(out_before[t], out_after[t])), t)
        self.assertEqual(tr.trace_counts, {"deform": 1})
        n_opt_parts = len(O.inner_optimizer(tr.optimizer).variables())
        free_memory()
        # 'all' (today): optimizer on model.trainable_variables, the encoder trains.
        model2, make2 = self.make("all", **self.KW)
        model2.set_bn_stats_frozen(True)
        tr2 = make2()
        self.assertEqual([v.ref() for v in tr2.train_variables], [v.ref() for v in model2.trainable_variables])
        n_all, n_dec = len(model2.trainable_variables), len(model2.deform_decoder.trainable_variables)
        self.assertEqual(len(O.inner_optimizer(tr2.optimizer).variables()) - n_opt_parts, 2 * (n_all - n_dec))
        enc = model2.encoder.l3.conv.kernel
        enc_before = enc.numpy().copy()
        for _ in range(3):
            res = tr2.train_step("deform", self.dgroup["batch"])
            self.assertTrue(res["finite"])
            self.assertEqual(int(res["n_vars_updated"]), n_all - len(model2.linear_decoder.trainable_variables))
        self.assertFalse(np.array_equal(enc_before, enc.numpy()))

    def test_trainer_errors(self):
        for parts, ratio, msg in (("bogus", None, "train_parts must be one of"),
                                  ("deform", {"rigid": 1.0, "deform": 1.0}, "deform-only schedule"),
                                  ("template_head", None, "needs a template head")):
            with self.subTest(parts=parts):
                _, make = self.make(parts, ratio=ratio)
                with self.assertRaises(ValueError) as cm:
                    make()
                self.assertIn(msg, str(cm.exception))
                free_memory()


class TestLevel1InitMain(unittest.TestCase):
    """Design test 7 through main.py (TestLevel1CascadeMain pattern: overfit-synthetic, TINY widths,
    rigid only, AMP + --split-group-conv at level 1; the level-1 deform step does not fit locally)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="bgr_l1init_")
        cls.res = os.path.join(cls.tmp, "results")
        cls.common = (["--overfit-one-group", "--overfit-synthetic", "--task-ratio", "rigid:1",
                       "--deform-decoder", "true", "--deform-residual-affine", "false", "--group-size", "2",
                       "--log-every", "1", "--val-every", "0", "--val-png", "false", "--results", cls.res]
                      + TINY_ARGS + COMMON)
        cls.l1 = ["--level", "1", "--deform-group-size", "2", "--amp", "true", "--split-group-conv", "true"]
        try:
            assert M.main(cls.common + ["--level", "4", "--run-name", "a4", "--overfit-max-steps", "3"]) in (0, 1)
            free_memory()
            for name, steps in (("a2", "3"), ("b2", "2")):          # b2: another level-2 chain
                assert M.main(cls.common + ["--level", "2", "--run-name", name, "--cascade-from", cls.last("a4"),
                                            "--overfit-max-steps", steps, "--bn-recal-batches", "4"]) in (0, 1)
                free_memory()
            assert M.main(cls.common + cls.l1 + ["--run-name", "a1", "--cascade-from", cls.last("a2"),
                                                 "--bn-recal-batches", "4", "--bn-recal-freeze", "true",
                                                 "--overfit-max-steps", "2"]) in (0, 1)
        finally:
            tf.keras.mixed_precision.set_global_policy("float32")
            free_memory()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        tf.keras.mixed_precision.set_global_policy("float32")
        free_memory()

    @classmethod
    def last(cls, name):
        return os.path.join(cls.res, name, "ckpt", "last")

    def tearDown(self):
        tf.keras.mixed_precision.set_global_policy("float32")
        free_memory()

    def fine_tune(self, name, extra=(), cascade="a2", init=None, steps="1"):
        return M.main(self.common + self.l1 + ["--run-name", name, "--cascade-from", self.last(cascade),
                                               "--level1-init", init or self.last("a1"), "--bn-recal-batches", "0",
                                               "--lr", "0", "--overfit-max-steps", steps] + list(extra))

    def config(self, name):
        with open(os.path.join(self.res, name, "config.json")) as f:
            return json.load(f)

    def test_fresh_and_resume(self):
        src = tf.train.latest_checkpoint(self.last("a1"))
        src_cfg = os.path.abspath(os.path.join(self.res, "a1", "config.json"))
        self.assertTrue(self.config("a1")["bn_recalibration"]["freeze"])
        self.assertIn(self.fine_tune("ft"), (0, 1))
        cfg = self.config("ft")
        iw = cfg["init_weights"]
        self.assertEqual((iw["via"], iw["cross_level"], iw["mode"]), ("cascade", [2, 1], "full"))
        self.assertEqual(iw["source_level"], 2)
        sub = iw["level1_init"]
        self.assertEqual(sub, {"checkpoint": os.path.abspath(src), "source_config": src_cfg, "source_step": 2,
                               "fingerprints_checked": True, "restored_vars": iw["n_restored_vars"]})
        self.assertGreater(sub["restored_vars"], 0)
        self.assertEqual(cfg["bn_recalibration"], {"inherited_from": src_cfg, "freeze": True, "batches": 0})
        self.assertEqual((cfg["args"]["level1_init"], cfg["args"]["train_parts"]), (self.last("a1"), "all"))
        self.assertEqual([s["level"] for s in cfg["cascade"]["stages"]], [4, 2])
        # lr 0 + the inherited BN freeze: every model variable equals the source's (restore check).
        ref = _model_keys(src)
        got = _model_keys(tf.train.latest_checkpoint(self.last("ft")))
        self.assertEqual(sorted(got), sorted(ref))
        diff = [k for k in ref if not np.array_equal(ref[k], got[k])]
        self.assertEqual(diff, [])
        # Checkpoint layout of the real model (compare_checkpoint_parts.py prefixes).
        # (The centering layer holds no variables, so model/centering/ has no key.)
        tops = sorted({"/".join(k.split("/")[:2]) for k in got})
        print("\n[level1-init] model checkpoint prefixes %s" % tops, file=sys.stderr)
        for p in ("model/encoder", "model/linear_decoder", "model/deform_decoder"):
            self.assertIn(p, tops)
        self.assertTrue(any("moving_mean" in k for k in got))
        rc, out, err = _run_parts(["--run", os.path.join(self.res, "ft"), "--ref", self.last("a1")])
        self.assertEqual(rc, 0, err)
        summary = json.loads(out)
        self.assertEqual((summary["train_parts"], summary["differing"]), ("all", []))
        self.assertEqual(set(summary["groups"]) - {"centering"}, {"encoder", "linear_decoder", "bn_stats"})
        print("[level1-init] parts check %s" % summary["groups"], file=sys.stderr)
        # Resume: --level1-init is not read (missing path), the freeze is re-applied from the record.
        self.assertIn(self.fine_tune("ft", init=os.path.join(self.tmp, "gone", "ckpt", "last"), steps="2"), (0, 1))
        cfg2 = self.config("ft")
        self.assertEqual(cfg2["init_weights"], iw)
        self.assertEqual(cfg2["bn_recalibration"], cfg["bn_recalibration"])
        last = tf.train.latest_checkpoint(self.last("ft"))
        self.assertEqual(int(tf.train.load_variable(last, C.STEP_KEY)), 2)
        got = _model_keys(last)
        self.assertEqual([k for k in ref if not np.array_equal(ref[k], got[k])], [])

    def test_failures(self):
        cases = [("x_path", dict(init=os.path.join(self.tmp, "nope", "ckpt", "last")), "neither a checkpoint"),
                 ("x_level2", dict(init=self.last("a2")), "is level 2"),
                 ("x_fp", dict(cascade="b2"), "not the chain the level-1 source was trained on (level 2")]
        for name, kw, msg in cases:
            with self.subTest(name):
                with self.assertRaises(SystemExit) as cm:
                    self.fine_tune(name, **kw)
                text = str(cm.exception.code)
                self.assertTrue(text.startswith("main.py: --level1-init"), text)
                self.assertIn(msg, text)
                self.assertFalse(os.path.exists(os.path.join(self.res, name)))
                tf.keras.mixed_precision.set_global_policy("float32")
                free_memory()
        # Review N1: --train-parts deform on a source with trainable BN is refused at startup.
        unfrozen = self.copy_source("bn_unfrozen", lambda c: c["bn_recalibration"].update(freeze=False))
        with self.assertRaises(SystemExit) as cm:
            self.fine_tune("x_bnfree", extra=["--task-ratio", "deform:1", "--train-parts", "deform"], init=unfrozen)
        text = str(cm.exception.code)
        self.assertTrue(text.startswith("main.py: --level1-init"), text)
        self.assertIn("--train-parts deform needs a level-1 source with frozen BN statistics", text)
        self.assertFalse(os.path.exists(os.path.join(self.res, "x_bnfree")))
        tf.keras.mixed_precision.set_global_policy("float32")
        free_memory()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            M.main(self.common + self.l1 + ["--run-name", "x_recal", "--cascade-from", self.last("a2"),
                                            "--level1-init", self.last("a1"), "--bn-recal-batches", "4"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--level1-init needs --bn-recal-batches 0", err.getvalue())

    def copy_source(self, name, edit):
        d = os.path.join(self.tmp, "copies", name)
        shutil.copytree(os.path.join(self.res, "a1"), d)
        path = os.path.join(d, "config.json")
        with open(path) as f:
            cfg = json.load(f)
        edit(cfg)
        with open(path, "w") as f:
            json.dump(cfg, f)
        return os.path.join(d, "ckpt", "last")

    def test_load_level1_init(self):
        saved = self.config("a1")
        mc = ModelConfig.from_dict(saved["model_config"])
        prefix, cfg, info = C.load_level1_init(self.last("a1"), mc, "native")
        self.assertEqual(prefix, os.path.abspath(tf.train.latest_checkpoint(self.last("a1"))))
        self.assertEqual(cfg["args"]["level"], 1)
        stages = {s["level"]: s["fingerprint"] for s in saved["cascade"]["stages"]}
        self.assertEqual(info["stage_fingerprints"], {4: stages[4], 2: stages[2]})
        self.assertEqual((info["source_step"], info["bn_freeze"]), (2, True))
        self.assertEqual(info["source_config"], os.path.abspath(os.path.join(self.res, "a1", "config.json")))

        def set_mc(c):
            c["model_config"]["integration_steps"] = int(c["model_config"]["integration_steps"]) + 1

        def set_grid(c):
            c["cascade"]["frozen_integration_grid"] = "current"

        cases = [("mc", set_mc, "model config differs", "native"),
                 ("grid", set_grid, "frozen integration grid", "native"),
                 ("nobn", lambda c: c.pop("bn_recalibration"), "no bn_recalibration record", "native"),
                 ("nostages", lambda c: c["cascade"].pop("stages"), "stages for levels 4 and 2", "native")]
        for name, edit, msg, grid in cases:
            with self.subTest(name):
                path = self.copy_source(name, edit)
                with self.assertRaises(ValueError) as cm:
                    C.load_level1_init(path, mc, grid)
                self.assertIn(msg, str(cm.exception))
        with self.assertRaises(ValueError) as cm:                     # grid mismatch the other way
            C.load_level1_init(self.last("a1"), mc, "current")
        self.assertIn("frozen integration grid", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            C.load_level1_init(self.last("a2"), mc, "native")
        self.assertIn("is level 2", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            C.load_level1_init(os.path.join(self.tmp, "nope"), mc, "native")
        self.assertIn("neither a checkpoint prefix", str(cm.exception))
        self.assertIs(C._strict_restore, C.restore_model_strict)


class _Tiny(tf.keras.Model):
    """Model with the GroupRegLevelModel part names (checkpoint keys model/<part>/...)."""

    def __init__(self):
        super().__init__()
        self.encoder = tf.keras.Sequential([tf.keras.layers.Dense(3), tf.keras.layers.BatchNormalization()])
        self.linear_decoder = tf.keras.layers.Dense(2)
        self.centering = tf.keras.layers.Dense(2)
        self.deform_decoder = tf.keras.Sequential([tf.keras.layers.Dense(2), tf.keras.layers.BatchNormalization()])

    def call(self, x, training=False):
        h = self.encoder(x, training=training)
        return self.linear_decoder(h) + self.centering(h) + self.deform_decoder(h, training=training)


class TestCompareCheckpointParts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bgr_parts_")
        self.model = _Tiny()
        self.model(tf.zeros([2, 4]))
        self.opt = O.make_optimizer("adam", lr=1e-2)
        O.build_optimizer(self.opt, self.model.trainable_variables)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        free_memory()

    def save(self, name, parts=None):
        root = os.path.join(self.tmp, name)
        os.makedirs(root)
        if parts is not None:
            with open(os.path.join(root, "config.json"), "w") as f:
                json.dump({"args": {"train_parts": parts}}, f)
        step = tf.Variable(1, dtype=tf.int64)
        ck = C.RunCheckpoint(os.path.join(root, "ckpt", "last"), os.path.join(root, "ckpt", "best"),
                             self.model, self.opt, step)
        ck.save_last()
        return root

    def bump(self, var):
        var.assign_add(tf.ones_like(var))

    def test_cases(self):
        ref = os.path.join(self.save("ref"), "ckpt", "last")
        rc, out, err = _run_parts(["--run", self.save("same"), "--ref", ref])
        self.assertEqual(rc, 0, err)
        s = json.loads(out)
        self.assertEqual((s["train_parts"], s["differing"]), ("all", []))
        self.assertEqual(set(s["groups"]), {"encoder", "linear_decoder", "centering", "bn_stats"})
        # Optimizer slots / iterations differ (one Adam step on the encoder, values restored): ignored.
        enc = self.model.encoder.layers[0].kernel
        old = enc.numpy().copy()
        self.opt.apply_gradients([(tf.ones_like(enc), enc)])
        enc.assign(old)
        rc, _, err = _run_parts(["--run", self.save("slots", "deform"), "--ref", ref])
        self.assertEqual(rc, 0, err)
        p_ref = tf.train.latest_checkpoint(ref)
        p_new = tf.train.latest_checkpoint(os.path.join(self.tmp, "slots", "ckpt", "last"))
        tool = _parts_tool()
        changed = [k for k, _ in tf.train.list_variables(p_new) if not tool.key_groups(k, "deform")
                   and not np.array_equal(tf.train.load_variable(p_new, k), tf.train.load_variable(p_ref, k))]
        self.assertTrue(changed)                     # the ignored optimizer state did change
        print("\n[parts] ignored changed keys %s" % changed[:4], file=sys.stderr)
        # A deform-decoder variable: allowed for 'deform', a difference for 'template_head'.
        self.bump(self.model.deform_decoder.layers[0].kernel)
        rc, _, err = _run_parts(["--run", self.save("dfm", "deform"), "--ref", ref])
        self.assertEqual(rc, 0, err)
        rc, out, err = _run_parts(["--run", self.save("dfm_th", "template_head"), "--ref", ref])
        self.assertEqual(rc, 1)
        self.assertIn("model/deform_decoder/", err)
        self.assertTrue(all(k.startswith("model/deform_decoder/") for k in json.loads(out)["differing"]))
        # A BN statistic anywhere (here in the deform decoder) differs even for 'deform'.
        self.bump(self.model.deform_decoder.layers[1].moving_mean)
        rc, _, err = _run_parts(["--run", self.save("bn", "deform"), "--ref", ref])
        self.assertEqual(rc, 1)
        self.assertIn("moving_mean", err)
        # An encoder variable: always a difference, named on stderr.
        self.model.deform_decoder.layers[1].moving_mean.assign_sub(tf.ones([2]))
        self.bump(enc)
        rc, out, err = _run_parts(["--run", self.save("enc", "deform"), "--ref", ref,
                                   "--out", os.path.join(self.tmp, "enc.json")])
        self.assertEqual(rc, 1)
        diff = json.loads(out)["differing"]
        self.assertTrue(diff and all(k.startswith("model/encoder/") for k in diff), diff)
        self.assertIn(diff[0], err)
        with open(os.path.join(self.tmp, "enc.json")) as f:
            self.assertEqual(json.load(f)["differing"], diff)
        rc, _, err = _run_parts(["--run", os.path.join(self.tmp, "missing"), "--ref", ref])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
