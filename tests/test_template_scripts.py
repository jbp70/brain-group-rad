"""learned-template FEAT-005 (design 10, 14 item 12): scripts/template_loo.py with a template head
(TF). A head checkpoint written the trainer's way (RunCheckpoint extra template_head + config.json
template record, tests/test_template_predict._save_run): a zero head (the initial state) gives a
learned LOO template equal to the LOO A_J; a random head gives the head applied to the LOO
statistics (`inference.template.apply_head`), and `--checkpoint auto` resolves the predict run's
checkpoint when predict.json template.used is learned.
"""
from tests import tf_setup  # noqa: F401  (log level, TF32 off, GPU memory limit)
from tests import test_template_predict as TPP
from tests import test_template_tools as TT
from tests.predict_helpers import default_args
from tests.runtime_helpers import free_memory
import csv
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from inference import template as TP
from models.template_config import TemplateHeadConfig
from models.template_head import TemplateHead


class TestTemplateLooHead(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="lt_loo_head_")
        cls.proc = os.path.join(cls.tmp, "proc")
        cls.imgs, labs = TT.write_processed(cls.proc, 4)
        cls.pred = os.path.join(cls.tmp, "pred")
        cls.parts = TT.write_predict_dir(cls.pred, cls.imgs, labs)
        cls.hc = TemplateHeadConfig(channels=8, seed=2)
        args = default_args(4)
        cls.ck_zero = TPP._save_run(cls.tmp, "zero", TPP._level4(3), args, head=TemplateHead(cls.hc),
                                    record=TPP._head_record(cls.hc))
        cls.head = TPP._random_head(cls.hc, 7)
        cls.ck_rand = TPP._save_run(cls.tmp, "rand", TPP._level4(4), args, head=cls.head,
                                    record=TPP._head_record(cls.hc))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        free_memory()

    def run_loo(self, out, *extra):
        rc, _, err = TT.quiet(TT.LOO.main, ["--predict-dir", self.pred, "--processed-dir", self.proc, "--out", out,
                                            "--lncc-window", "5"] + list(extra))
        self.assertEqual(rc, 0, err)
        with open(os.path.join(out, "per_subject.csv")) as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(out, "summary.json")) as f:
            return rows, json.load(f)

    def test_zero_head_equals_jacw(self):
        rows, s = self.run_loo(os.path.join(self.tmp, "out_zero"), "--checkpoint", self.ck_zero)
        self.assertTrue(s["head"])
        self.assertEqual(s["checkpoint"], os.path.abspath(self.ck_zero))
        for r in rows:
            for kind in ("lncc", "ncc"):
                self.assertEqual(r["fwd_%s_learned_loo" % kind], r["fwd_%s_jacw_loo" % kind])
                self.assertEqual(r["fwd_%s_learned" % kind], r["fwd_%s_jacw" % kind])
        g = s["guard"]["learned_minus_jacw_loo"]
        self.assertEqual((g["mean"], g["frac_positive"], s["guard"]["frac_learned_gt_jacw_loo"]), (0.0, 0.0, 0.0))

    def test_random_head_and_auto(self):
        # --checkpoint auto: a predict.json that says the run used its learned head
        pj = os.path.join(self.pred, "predict.json")
        with open(pj) as f:
            orig = f.read()
        rec = json.loads(orig)
        rec["checkpoint"]["prefix"] = os.path.abspath(self.ck_rand)
        rec["template"]["used"] = "learned"
        try:
            with open(pj, "w") as f:
                json.dump(rec, f, indent=1)
            rows, s = self.run_loo(os.path.join(self.tmp, "out_rand"), "--checkpoint", "auto")
        finally:
            with open(pj, "w") as f:
                f.write(orig)
        self.assertEqual(s["checkpoint"], os.path.abspath(self.ck_rand))
        diff = 0.0
        for k, r in enumerate(rows):
            st = TT.recomputed_loo(self.parts, k)
            T, _, _, _ = TP.apply_head(self.head, TT.LOO.head_stats(st))
            lncc, ncc = TT.LOO.forward_fit(T, self.parts[k][2], self.imgs[k], 5)
            self.assertAlmostEqual(float(r["fwd_lncc_learned_loo"]), lncc, delta=1e-4)
            self.assertAlmostEqual(float(r["fwd_ncc_learned_loo"]), ncc, delta=1e-4)
            diff = max(diff, abs(float(r["fwd_lncc_learned_loo"]) - float(r["fwd_lncc_jacw_loo"])))
        self.assertGreater(diff, 1e-6)          # the random head changes the template
        print("\n[template-loo] random head: max |learned - jacw| LOO LNCC %.3g" % diff)
        self.assertIn("learned_minus_jacw_loo", s["guard"])


if __name__ == "__main__":
    unittest.main()
