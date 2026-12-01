"""TF-free tests of the learned-template configuration (learned-template design 6.3 / 11, NIT N2-3):
models.template_config (TemplateHeadConfig, TemplateConfig, records) and the runtime.args flags,
rules, template_on / template_config_from_args / template_record_from_args.

Runs in the py3.8 env without TensorFlow (tests/run_tests_wsl.sh TF-free list, which asserts that
TF was not imported); no tests.tf_setup import.
"""
import contextlib
import io
import json
import unittest

from models import template_config as TC
from runtime import args as A

BASE = ["--data", "/x/data", "--level", "1", "--cascade-from", "/x/r2/ckpt/last"]
V0 = BASE + ["--level1-init", "/x/r1/ckpt/last", "--train-parts", "deform", "--task-ratio", "deform:1",
             "--bn-recal-batches", "0", "--deform-group-size", "4"]
V1 = V0 + ["--lambda-fwd-ncc", "1"]
V2 = V1 + ["--template-head", "h1"]
V3 = (BASE + ["--level1-init", "/x/r1/ckpt/last", "--train-parts", "template_head", "--task-ratio", "deform:1",
              "--bn-recal-batches", "0", "--deform-group-size", "8", "--template-head", "h1",
              "--lambda-fwd-ncc", "1"])


class TestParser(unittest.TestCase):
    def fails(self, argv, msg=None):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            A.parse_args(argv)
        self.assertEqual(cm.exception.code, 2, err.getvalue())
        if msg:
            self.assertIn(msg, err.getvalue())

    def test_defaults_off(self):
        a = A.parse_args(["--data", "/x"])
        self.assertEqual((a.template_head, a.template_head_channels, a.template_head_dtype),
                         ("none", 16, "float32"))
        self.assertEqual((a.lambda_fwd_ncc, a.lambda_fwd_dice, a.lambda_template_anchor), (0.0, 0.0, 0.1))
        self.assertEqual((a.template_fwd_mode, a.template_jacobian_grad, a.template_reg_chunk), ("loo", True, 0))
        self.assertFalse(A.template_on(a))
        self.assertIsNone(A.template_config_from_args(a))
        self.assertIsNone(A.template_record_from_args(a))
        a = A.parse_args(V0)                     # V0: the fine-tune setup, template off
        self.assertFalse(A.template_on(a))
        self.assertIsNone(A.template_record_from_args(a))
        d = A.args_to_dict(a)
        self.assertEqual(d["template_head"], "none")
        self.assertEqual(d["lambda_fwd_ncc"], 0.0)

    def test_template_on_rule(self):
        class NS(object):
            pass
        ns = NS()
        self.assertFalse(A.template_on(ns))      # an old Namespace without the fields = off
        for attr, val in (("template_head", "h1"), ("lambda_fwd_ncc", 0.5), ("lambda_fwd_dice", 1.0)):
            ns = NS()
            setattr(ns, attr, val)
            self.assertTrue(A.template_on(ns), attr)

    def test_valid_arms(self):
        a = A.parse_args(V1)
        cfg = A.template_config_from_args(a)
        self.assertEqual((cfg.head, cfg.head_config, cfg.lambda_fwd_ncc, cfg.fwd_mode, cfg.train_parts),
                         ("none", None, 1.0, "loo", "deform"))
        self.assertEqual(cfg.atlas_default, "jacw")
        a = A.parse_args(V2 + ["--seed", "7", "--template-head-channels", "8", "--amp", "true",
                               "--template-head-dtype", "float16"])
        cfg = A.template_config_from_args(a)
        self.assertEqual(cfg.head_config, TC.TemplateHeadConfig(channels=8, dtype="float16", seed=7))
        rec = A.template_record_from_args(a)
        self.assertEqual(rec["version"], 1)
        self.assertEqual(rec["atlas_default"], "learned")
        self.assertEqual(rec["head_config"]["channels"], 8)
        self.assertEqual(sorted(rec), sorted(["version", "head", "head_config", "lambda_fwd_ncc", "lambda_fwd_dice",
                                              "lambda_anchor", "fwd_mode", "jacobian_grad", "train_parts",
                                              "reg_chunk", "atlas_default"]))
        a = A.parse_args(V3 + ["--template-reg-chunk", "2"])
        self.assertEqual(A.template_config_from_args(a).reg_chunk, 2)
        a = A.parse_args(V0[:-2] + ["--deform-group-size", "2", "--lambda-fwd-ncc", "1",
                                    "--template-fwd-mode", "inclusive"])
        self.assertEqual(A.template_config_from_args(a).fwd_mode, "inclusive")
        a = A.parse_args(V0 + ["--lambda-fwd-dice", "1"])           # forward Dice alone is on
        self.assertTrue(A.template_on(a))
        a = A.parse_args(V2 + ["--template-jacobian-grad", "false"])
        self.assertFalse(A.template_config_from_args(a).jacobian_grad)

    def test_errors(self):
        self.fails(V2 + ["--template-head-channels", "7"], "--template-head-channels must be in [8, 16]")
        self.fails(V2 + ["--template-head-channels", "17"], "--template-head-channels must be in [8, 16]")
        self.fails(V2 + ["--template-head-dtype", "float16"], "--template-head-dtype float16 needs --amp true")
        for flag in ("--lambda-fwd-ncc", "--lambda-fwd-dice", "--lambda-template-anchor"):
            self.fails(V2 + [flag, "-1"], "%s must be finite and >= 0" % flag)
            self.fails(V2 + [flag, "nan"], "%s must be finite and >= 0" % flag)
        self.fails(V0 + ["--template-head", "h1"], "--template-head h1 needs --lambda-fwd-ncc > 0")
        self.fails(["--data", "/x", "--level", "2", "--cascade-from", "/x/r4", "--lambda-fwd-ncc", "1"],
                   "needs --level 1")
        self.fails(["--data", "/x", "--level", "1", "--lambda-fwd-ncc", "1"], "needs --cascade-from")
        self.fails(BASE + ["--lambda-fwd-ncc", "1", "--task-ratio", "rigid:1"], "needs 'deform' in --task-ratio")
        self.fails(BASE + ["--lambda-fwd-ncc", "1", "--task-ratio", "deform:1"],
                   "needs --train-parts deform or template_head, got all")
        self.fails(V3 + ["--lambda-fwd-dice", "1"], "--lambda-fwd-dice > 0 is not available with --train-parts "
                                                    "template_head")
        self.fails(V0[:-2] + ["--deform-group-size", "2", "--lambda-fwd-ncc", "1"],
                   "--template-fwd-mode loo needs --deform-group-size >= 3, got 2")
        self.fails(V0[:-2] + ["--deform-group-size", "1", "--lambda-fwd-ncc", "1", "--template-fwd-mode",
                              "inclusive"])
        self.fails(V2 + ["--template-fwd-mode", "bogus"], "invalid choice")
        self.fails(V2 + ["--template-head", "h2"], "invalid choice")
        self.fails(V2 + ["--template-reg-chunk", "-1"], "--template-reg-chunk must be >= 0")
        self.fails(V2 + ["--template-reg-chunk", "2"], "--template-reg-chunk > 0 needs --train-parts template_head")
        v3_nohead = [x for x in V3 if x not in ("--template-head", "h1")]
        self.fails(v3_nohead, "--train-parts template_head needs --template-head h1")

    def test_v3_group_size_rules(self):
        """FEAT-003: int32 bounds of the V3 level-1 forward (design K8 / 8.2)."""
        self.assertEqual((A.TEMPLATE_UNCHUNKED_MAX_N, A.TEMPLATE_CHUNKED_MAX_N), (9, 19))
        v3 = V3[:]
        i = v3.index("--deform-group-size")

        def with_n(n):
            out = list(v3)
            out[i + 1] = str(n)
            return out

        A.parse_args(with_n(9))                                   # unchunked up to N 9
        self.fails(with_n(10), "with --deform-group-size 10 > 9 needs --template-reg-chunk > 0")
        self.fails(with_n(16), "exceeds the int32 per-tensor element limit above N 9")
        a = A.parse_args(with_n(16) + ["--template-reg-chunk", "4"])
        self.assertEqual((a.deform_group_size, A.template_config_from_args(a).reg_chunk), (16, 4))
        A.parse_args(with_n(19) + ["--template-reg-chunk", "9"])
        self.fails(with_n(16) + ["--template-reg-chunk", "10"], "--template-reg-chunk must be <= 9")
        self.fails(with_n(20) + ["--template-reg-chunk", "4"], "--deform-group-size must be <= 19, got 20")
        A.parse_args(V2 + ["--deform-group-size", "12"])          # V0-V2: no V3 bound


class TestRecords(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(TC.TRAIN_PARTS, A.TRAIN_PARTS)
        self.assertEqual(TC.FWD_MODES, ("loo", "inclusive"))
        self.assertEqual(TC.HEADS, ("none", "h1"))

    def test_head_config(self):
        hc = TC.TemplateHeadConfig()
        self.assertEqual((hc.variant, hc.channels, hc.n_hidden, hc.negative_slope, hc.dtype, hc.seed),
                         ("h1", 16, 3, 0.01, "float32", 0))
        rec = hc.to_record()
        self.assertEqual(json.loads(json.dumps(rec)), rec)
        self.assertEqual(TC.TemplateHeadConfig.from_record(json.loads(json.dumps(rec))), hc)
        with self.assertRaises(ValueError):
            TC.TemplateHeadConfig.from_record(dict(rec, bogus=1))
        with self.assertRaises(ValueError):
            TC.TemplateHeadConfig.from_record([1, 2])
        for kw in ({"variant": "h2"}, {"channels": 7}, {"channels": 17}, {"channels": True}, {"channels": 12.0},
                   {"n_hidden": 0}, {"negative_slope": -0.1}, {"negative_slope": float("inf")},
                   {"dtype": "float64"}, {"seed": 1.5}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                TC.TemplateHeadConfig(**kw)

    def test_template_config_round_trip(self):
        hc = TC.TemplateHeadConfig(channels=12, dtype="float16", seed=3)
        for cfg in (TC.TemplateConfig(head="none", lambda_fwd_ncc=1.0, train_parts="deform"),
                    TC.TemplateConfig(head="h1", head_config=hc, lambda_fwd_ncc=1.0, lambda_fwd_dice=0.5,
                                      fwd_mode="inclusive", jacobian_grad=False, train_parts="deform"),
                    TC.TemplateConfig(head="h1", head_config=hc, lambda_fwd_ncc=2.0, train_parts="template_head",
                                      reg_chunk=4)):
            with self.subTest(cfg=cfg):
                rec = json.loads(json.dumps(cfg.to_record()))
                self.assertEqual(TC.TemplateConfig.from_record(rec), cfg)
                self.assertEqual(rec["atlas_default"], "learned" if cfg.head == "h1" else "jacw")
                with self.assertRaises(ValueError):
                    TC.TemplateConfig.from_record(dict(rec, bogus=1))
                with self.assertRaises(ValueError):
                    TC.TemplateConfig.from_record(dict(rec, version=2))
                with self.assertRaises(ValueError):
                    TC.TemplateConfig.from_record(dict(rec, atlas_default="mean"))
        # a head record that is a dict is accepted and becomes a TemplateHeadConfig
        cfg = TC.TemplateConfig(head="h1", head_config=hc.to_record(), lambda_fwd_ncc=1.0, train_parts="deform")
        self.assertEqual(cfg.head_config, hc)

    def test_template_config_errors(self):
        hc = TC.TemplateHeadConfig()
        for kw in ({"head": "h2"}, {"head": "h1"}, {"head": "none", "head_config": hc},
                   {"lambda_fwd_ncc": -1.0}, {"lambda_anchor": float("nan")}, {"lambda_fwd_dice": True},
                   {"fwd_mode": "x"}, {"jacobian_grad": 1}, {"train_parts": "x"}, {"reg_chunk": -1},
                   {"reg_chunk": 1.0}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                TC.TemplateConfig(**kw)


if __name__ == "__main__":
    unittest.main()
