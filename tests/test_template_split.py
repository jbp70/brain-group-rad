"""lt-memfix: split backward of the learned-template deform step (`TrainConfig.template_backward`).

Report `.agents/tasks/learned-template/memfix-report.md`. Level-4 shapes [N 4, 40, 56, 48] with tiny
widths and the level-1 recipe knobs (gradient checkpointing full, lean sampler, lean losses, split
group conv, float32_fine deform decoder, pair recompute, min pairs n, BN frozen, --train-parts
deform; level-1 steps do not fit the local 6000 MB GPU, and the split is shape-generic).

* TestSplitGradient: 'split' == 'single' (the single tape of 311bc8c) in loss, logs, the set of
  updated variables and every applied gradient (captured at `apply_gradients`), for V1 (no head),
  V2 (random head), V2 + forward Dice, a task weight without task grad norm, and under AMP;
* TestSplitSwitch: template off / V3 build no split ops (identical graphs for both values), a bad
  value is rejected;
* TestSplitMemory (GPU memory measurement, deferred to a fresh process): peaks of the production
  step via tests/gpu/measure_template_memory.py (one configuration per process): the split removes
  most of the template increment over v0 that the single tape adds.
"""
from tests import tf_setup  # noqa: F401  (log level, TF32 off, GPU memory growth)

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import tensorflow as tf

from data_loading import params as P
from models import transforms as tfm
from models.group_net import GroupRegLevelModel
from models.template_config import TemplateConfig, TemplateHeadConfig
from models.template_head import TemplateHead
from runtime import fixed_data as fd
from runtime import optimizers as O
from runtime import template as TPL
from runtime.run import Trainer, TrainConfig, TEMPLATE_BACKWARDS
from runtime.schedulers import ScheduleConfig
from tests.runtime_helpers import free_memory, tiny_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 4
LEVEL = 4
MEASURE = os.path.join(REPO, "tests", "gpu", "measure_template_memory.py")


def v1_cfg():
    return TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform")


def v2_cfg(**kw):
    return TemplateConfig(head="h1", head_config=TemplateHeadConfig(seed=3), lambda_fwd_ncc=1.0, lambda_anchor=0.1,
                          train_parts="deform", **kw)


def _graph_names(concrete):
    gd = concrete.graph.as_graph_def()
    names = [n.name for n in gd.node]
    for fn in gd.library.function:
        names += [n.name for n in fn.node_def]
    return names


def _op_types(concrete):
    gd = concrete.graph.as_graph_def()
    ops = [n.op for n in gd.node]
    for fn in gd.library.function:
        ops += [n.op for n in fn.node_def]
    return sorted(ops)


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.group = fd.synthetic_deform_group(LEVEL, N, seed=0)
        shape = tuple(P.LEVEL_SHAPE[LEVEL])
        mask = np.asarray(cls.group["base_labels"]).reshape(shape) > 0
        cls.S = tfm.brain_second_moment(mask, P.LEVEL_SPACING[LEVEL])

    def tearDown(self):
        tf.keras.mixed_precision.set_global_policy("float32")
        free_memory()

    def build(self, tcfg, amp=False):
        """(model, head or None) with non-zero SVF / head output kernels (the zero inits would make
        every upstream decoder gradient exactly 0)."""
        if amp:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        try:
            model = GroupRegLevelModel(LEVEL, tiny_config(deform_decoder=True, group_config="B"),
                                       gradient_checkpointing="full", lean_sampler=True, split_group_conv=True,
                                       deform_decoder_dtype="float32_fine").build_model(N)
            head = TemplateHead(tcfg.head_config) if tcfg is not None and tcfg.head == "h1" else None
        finally:
            tf.keras.mixed_precision.set_global_policy("float32")
        model.set_bn_stats_frozen(True)
        rng = np.random.default_rng(11)
        layers = [model.deform_decoder.svf_head] + ([head.out_conv] if head is not None else [])
        for layer in layers:
            layer.kernel.assign(rng.normal(scale=0.02, size=layer.kernel.shape).astype(np.float32))
        return model, head

    def trainer(self, model, head, tcfg, backward, amp=False, parts="deform", **kw):
        cfg_kw = dict(lambda_pdice=1.0, lambda_dice_tmpl=1.0, lambda_ncc_tmpl=1.0, lambda_ncc_pair=1.0,
                      lambda_smooth=15.0, p_pdice=0.1, min_pairs="n", max_pairs=64, pair_recompute=True,
                      lean_sampler=True, lean_losses=True)
        cfg_kw.update(kw)
        cfg = TrainConfig(level=LEVEL, group_size=N, deform_group_size=N, steps=10, val_every=0, log_every=1,
                          task_ratio={"deform": 1.0}, seed=0, amp=bool(amp), train_parts=parts, template=tcfg,
                          template_backward=backward,
                          schedule=ScheduleConfig("constant", base_lr=1e-4, total_steps=10, warmup_steps=0),
                          **cfg_kw)
        opt = O.make_optimizer("adam", lr=1e-4, amp=bool(amp))
        return Trainer(model, opt, {"deform": fd.FixedGroupSource(self.group["batch"])}, self.S, cfg,
                       template_head=head)


class TestSplitGradient(_Case):
    """Applied gradients of one step, 'split' vs 'single', same weights and the same batch (both
    trainers' post-processes start from the same seed)."""

    def step_grads(self, tr):
        """(result dict, {var ref: applied gradient numpy}) of one deform step; apply_gradients is
        replaced by a copy of the gradients into variables (no update, weights stay equal)."""
        store = {v.ref(): tf.Variable(tf.zeros(v.shape, tf.float32), trainable=False) for v in tr.train_variables}
        seen = set()

        def fake_apply(self_opt, grads_and_vars, *a, **k):
            del self_opt, a, k
            for g, v in grads_and_vars:
                store[v.ref()].assign(tf.cast(tf.convert_to_tensor(g), tf.float32))
                seen.add(v.ref())

        with mock.patch.object(type(tr.optimizer), "apply_gradients", fake_apply):
            res = tr.train_step("deform", self.group["batch"])
        return res, {r: store[r].numpy() for r in seen}

    def compare(self, tcfg, amp=False, tol_var=1e-3, tol_global=1e-4, **kw):
        model, head = self.build(tcfg, amp=amp)
        ra, ga = self.step_grads(self.trainer(model, head, tcfg, "single", amp=amp, **kw))
        rb, gb = self.step_grads(self.trainer(model, head, tcfg, "split", amp=amp, **kw))
        self.assertTrue(bool(ra["finite"]) and bool(rb["finite"]))
        self.assertEqual(sorted(k for k in ra if not k.startswith("diag_")),
                         sorted(k for k in rb if not k.startswith("diag_")))
        self.assertEqual(int(ra["n_vars_updated"]), int(rb["n_vars_updated"]))
        self.assertEqual(set(ga), set(gb))
        for k in ("loss", "fwd_ncc", "fwd_ncc_loss", "tmpl", "pdice", "smooth", "ncc_tmpl", "ncc_pair"):
            if k not in ra:
                continue
            self.assertAlmostEqual(float(ra[k]), float(rb[k]), places=5, msg=k)
        names = {v.ref(): v.name for v in model.trainable_variables + (head.trainable_variables if head else [])}
        gmax = max(float(np.max(np.abs(g))) for g in ga.values())
        sq_d = sq_a = 0.0
        worst = []
        for r, a in ga.items():
            a, b = a.astype(np.float64), gb[r].astype(np.float64)
            sq_d += float(np.sum((a - b) ** 2))
            sq_a += float(np.sum(a ** 2))
            m = float(np.max(np.abs(a)))
            if m < 1e-6 * gmax:           # numerically zero (the centred SVF bias)
                continue
            worst.append((float(np.max(np.abs(a - b))) / m, names.get(r, "?")))
        worst.sort(reverse=True)
        glob = float(np.sqrt(sq_d / max(sq_a, 1e-300)))
        sys.stderr.write("\n[split vs single, amp %s] %d gradients, global rel err %.2e, worst %s\n"
                         % (amp, len(worst), glob, worst[:2]))
        self.assertGreater(len(worst), 10)
        self.assertLess(glob, tol_global)
        self.assertLess(worst[0][0], tol_var, worst[:3])
        if head is not None:              # the head gets its gradient from pass 2 only
            hv = {v.ref() for v in head.trainable_variables}
            self.assertTrue(hv <= set(gb))
            self.assertGreater(max(float(np.max(np.abs(gb[r]))) for r in hv), 0.0)
        return ra, rb

    def test_v1_no_head(self):
        self.compare(v1_cfg(), task_grad_norm=12.0)

    def test_v2_head(self):
        ra, rb = self.compare(v2_cfg(), task_grad_norm=12.0)
        for k in TPL.HEAD_LOG_KEYS:
            self.assertAlmostEqual(float(ra[k]), float(rb[k]), places=6, msg=k)

    def test_v2_forward_dice(self):
        ra, rb = self.compare(v2_cfg(lambda_fwd_dice=1.0))
        self.assertAlmostEqual(float(ra["fwd_dice"]), float(rb["fwd_dice"]), places=6)

    def test_task_weight_without_grad_norm(self):
        self.compare(v2_cfg(), task_loss_weights={"deform": 3.0}, lambda_ncc_tmpl=0.0)

    def test_amp(self):
        # mixed_float16 encoder / deep decoder stages: both orders of the same sums round
        # differently in float16, so the bound is looser than float32's.
        # measured: worst per-variable 9.3e-4 (a deep-stage BN gamma), global 8.5e-6
        self.compare(v2_cfg(), amp=True, tol_var=1e-2, tol_global=1e-4, task_grad_norm=12.0)


class TestSplitSwitch(_Case):
    def test_template_off_and_v3_unchanged(self):
        model, _ = self.build(None)
        graphs = [_op_types(self.trainer(model, None, None, b, parts="deform")._steps["deform"]
                            .get_concrete_function()) for b in TEMPLATE_BACKWARDS]
        self.assertEqual(graphs[0], graphs[1])
        free_memory()
        tcfg = TemplateConfig(head="h1", head_config=TemplateHeadConfig(), lambda_fwd_ncc=1.0,
                              train_parts="template_head")
        model, head = self.build(tcfg)
        graphs = [_op_types(self.trainer(model, head, tcfg, b, parts="template_head")._steps["deform"]
                            .get_concrete_function()) for b in TEMPLATE_BACKWARDS]
        self.assertEqual(graphs[0], graphs[1])

    def test_split_builds_template_ops_and_bad_value(self):
        tcfg = v1_cfg()
        model, _ = self.build(tcfg)
        names = _graph_names(self.trainer(model, None, tcfg, "split")._steps["deform"].get_concrete_function())
        self.assertTrue(any(TPL.NAME_SCOPE in n for n in names))
        with self.assertRaises(ValueError) as cm:
            self.trainer(model, None, tcfg, "two")
        self.assertIn("template_backward", str(cm.exception))


@unittest.skipUnless(tf.config.list_physical_devices("GPU"), "needs a GPU")
@unittest.skipIf(tf_setup.DEFER_MEMORY_TESTS, tf_setup.DEFER_MEMORY_REASON)
class TestSplitMemory(unittest.TestCase):
    """Production-step peaks (level 4 tiny, N 4, AMP, 6000 MB limit), one configuration per
    subprocess (measure_template_memory.py --mode trainer). Step-1 means (MiB): v0 607, v2 681
    single / 605 split, v2_fdice 1015 single / 615 split; run-to-run noise about +-15 MiB."""

    def run_cfg(self, out, config, backward):
        cmd = [sys.executable, MEASURE, "--level", "4", "--widths", "tiny", "--config", config, "--mode", "trainer",
               "--backward", backward, "--warmup", "1", "--steps", "2", "--out", out]
        subprocess.run(cmd, cwd=REPO, check=True, stdout=subprocess.DEVNULL, timeout=1800)
        with open(out) as f:
            recs = json.load(f)["results"]
        rec = [r for r in recs if r["config"] == config and r.get("backward") == backward][-1]
        self.assertEqual(rec["status"], "ok", rec)
        return max(rec["peak_mb"], rec["warmup_peak_mb"])

    def test_split_removes_the_template_increment(self):
        tmp = tempfile.mkdtemp(prefix="bgr_ltsplit_mem_")
        try:
            p = {}
            for config, backward in (("v0", "single"), ("v2_fdice", "single"), ("v2_fdice", "split"),
                                     ("v2", "single"), ("v2", "split")):
                p[(config, backward)] = self.run_cfg(os.path.join(tmp, "%s_%s.json" % (config, backward)), config,
                                                     backward)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        v0 = p[("v0", "single")]
        sys.stderr.write("\n[template split memory, level 4 tiny N 4] v0 %.0f | v2 single / split %.0f / %.0f | "
                         "v2_fdice single / split %.0f / %.0f MiB\n"
                         % (v0, p[("v2", "single")], p[("v2", "split")], p[("v2_fdice", "single")],
                            p[("v2_fdice", "split")]))
        inc_single = p[("v2_fdice", "single")] - v0
        self.assertGreater(inc_single, 150.0)
        self.assertLess(p[("v2_fdice", "split")] - v0, 0.25 * inc_single)
        self.assertLess(p[("v2", "split")] + 20.0, p[("v2", "single")])


if __name__ == "__main__":
    unittest.main()
