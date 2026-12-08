"""TF-free tests of the learned-template evaluation / memory tools (learned-template design 10,
14 item 12; FEAT-005): scripts/make_subsets.py, scripts/template_memory_select.py (Jay's Q8
fallback order, the V3 N / STEPS rule, the forward-Dice headroom), scripts/template_detail.py,
scripts/template_loo.py without a head and scripts/template_ncurve_table.py.

Runs in the py3.8 env without TensorFlow (tests/run_tests_wsl.sh TF-free list, which asserts that
TF was not imported); no tests.tf_setup import. `write_predict_dir` is reused by
tests/test_template_scripts.py (the head case, TF).
"""
import contextlib
import csv
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest

import nibabel as nib
import numpy as np
from scipy import ndimage

from evaluation import atlas_stats as AS
from evaluation import fields as F
from evaluation import metrics as EM

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = (20, 22, 18)


def load_script(name):
    spec = importlib.util.spec_from_file_location("lt_test_" + name, os.path.join(REPO, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MS = load_script("make_subsets")
SEL = load_script("template_memory_select")
LOO = load_script("template_loo")
DET = load_script("template_detail")
NCT = load_script("template_ncurve_table")


def quiet(fn, *a, **kw):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(*a, **kw)
    return rc, out.getvalue(), err.getvalue()


def save(path, arr, affine=None):
    nib.save(nib.Nifti1Image(np.asarray(arr), np.eye(4) if affine is None else affine), path)


def ball_labels(shape, k=0):
    """Label map with every coarse class of atlas_sharpness_decomp (brain = a ball)."""
    g = np.indices(shape).astype(np.float32)
    c = (np.array(shape, np.float32) - 1) / 2
    r = np.sqrt(sum((g[i] - c[i]) ** 2 for i in range(3)))
    R = min(shape) / 2.0 - 1.0
    lab = np.zeros(shape, np.int32)
    lab[r < R] = 1002                                     # cortex shell
    lab[r < 0.7 * R] = 2                                  # white matter
    lab[(r < 0.7 * R) & (g[0] > c[0] + 1 + k * 0.3)] = 41
    lab[r < 0.3 * R] = 4                                  # ventricles
    lab[(r < 0.5 * R) & (r >= 0.3 * R) & (g[1] < c[1])] = 10   # deep GM
    lab[(r < R) & (r >= 0.7 * R) & (g[2] < c[2] - 0.5 * R)] = 8   # cerebellum cortex
    return lab, r < R


def write_processed(root, n, shape=GRID, seed=0):
    """n subject folders <s>_T1w with image.nii.gz and labels_dkt31aseg.nii.gz; returns images, labels."""
    rng = np.random.RandomState(seed)
    imgs, labs = [], []
    for k in range(n):
        lab, brain = ball_labels(shape, k)
        img = ndimage.gaussian_filter(rng.rand(*shape), 1.0)
        img = (0.2 + 0.8 * (img - img.min()) / (np.ptp(img) + 1e-9)) * brain
        img[(lab == 1002) & (rng.rand(*shape) < 0.3)] = 0.1        # sulcal "CSF"
        d = os.path.join(root, "s%02d_T1w" % k)
        os.makedirs(d)
        save(os.path.join(d, "image.nii.gz"), img.astype(np.float32))
        save(os.path.join(d, "labels_dkt31aseg.nii.gz"), lab.astype(np.int16))
        imgs.append(img.astype(np.float32))
        labs.append(lab)
    return imgs, labs


def smooth_field(shape, rng, amp, sigma=2.5):
    f = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma) for _ in range(3)], -1)
    return (amp * f / np.abs(f).max()).astype(np.float32)


def write_predict_dir(out, imgs, labs, seed=1):
    """A predict.py run --template jacw output on GRID (identity affine: mm == voxels): moved /
    fwd / inv per subject, template_stats.npz (float32 sums, n, m, s), atlas.nii.gz (= A_J),
    atlas_seg.nii.gz; returns the per-subject (moved, fwd) arrays."""
    os.makedirs(out)
    rng = np.random.default_rng(seed)
    n = len(imgs)
    acc = AS.JacobianAtlasAccumulator(n, imgs[0].shape, np.int32)
    parts = []
    for k, (img, lab) in enumerate(zip(imgs, labs)):
        fwd = smooth_field(img.shape, rng, 1.2 + 0.2 * k)
        inv = -fwd
        moved = F.warp(img, fwd, 1).astype(np.float32)
        acc.add(k, moved, F.warp(lab, fwd, 0), fwd)
        sd = "s%02d_T1w" % k
        save(os.path.join(out, sd + "_moved.nii.gz"), moved)
        save(os.path.join(out, sd + "_fwd.nii.gz"), fwd)
        save(os.path.join(out, sd + "_inv.nii.gz"), inv)
        parts.append((moved, fwd, inv))
    st = acc.finish()
    arrays = dict(st["sums"])
    arrays.update(n=np.asarray(n, np.int64), m=np.asarray(0.5, np.float32), s=np.asarray(0.2, np.float32))
    np.savez(os.path.join(out, "template_stats.npz"), **arrays)
    save(os.path.join(out, "atlas.nii.gz"), st["A_J"])
    save(os.path.join(out, "atlas_seg.nii.gz"), st["wvote"].astype(np.int16))
    with open(os.path.join(out, "predict.json"), "w") as f:
        json.dump({"status": "ok", "checkpoint": {"prefix": "/nowhere/ckpt/last-1", "step": 1},
                   "template": {"requested": "jacw", "used": "jacw"}}, f, indent=1)
    return parts


def recomputed_loo(parts, k):
    """stats_from_sums of the group without subject k, summed from the arrays directly (float64)."""
    acc = {key: 0.0 for key in AS.SUM_KEYS}
    for j, (moved, fwd, _) in enumerate(parts):
        if j == k:
            continue
        c = LOO.contributions(moved, fwd)
        for key in AS.SUM_KEYS:
            acc[key] = acc[key] + c[key]
    return AS.stats_from_sums(acc["S_wW"], acc["S_w"], acc["S_W"], acc["S_WW"], acc["S_l"], acc["S_c"],
                              len(parts) - 1)


# ============================================================================ make_subsets
class TestMakeSubsets(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lt_subsets_")
        self.proc = os.path.join(self.tmp, "proc")
        for k in range(12):
            d = os.path.join(self.proc, "s%02d_T1w" % k)
            os.makedirs(d)
            open(os.path.join(d, "image.nii.gz"), "w").close()
        os.makedirs(os.path.join(self.proc, "not_a_subject"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_ms(self, out, *extra):
        return quiet(MS.main, ["--processed-dir", self.proc, "--out", os.path.join(self.tmp, out)] + list(extra))

    def lists(self, out):
        d = os.path.join(self.tmp, out)
        res = {}
        for name in sorted(os.listdir(d)):
            if name.endswith(".txt"):
                with open(os.path.join(d, name)) as f:
                    res[name[:-4]] = f.read().split()
        return res

    def test_sizes_disjoint_and_seed(self):
        rc, _, err = self.run_ms("a", "--sizes", "4,10", "--repeats", "3,2", "--seed", "3")
        self.assertEqual(rc, 0, err)
        got = self.lists("a")
        self.assertEqual(sorted(got), ["N10_r1", "N10_r2", "N4_r1", "N4_r2", "N4_r3"])
        for name, subs in got.items():
            self.assertEqual(len(subs), int(name[1:].split("_")[0]))
            self.assertEqual(len(set(subs)), len(subs))
            self.assertEqual(subs, sorted(subs))
            self.assertTrue(all(s.endswith("_T1w") for s in subs))
        four = got["N4_r1"] + got["N4_r2"] + got["N4_r3"]
        self.assertEqual(len(set(four)), 12)                      # 3 x 4 = all 12: disjoint
        with open(os.path.join(self.tmp, "a", "subsets.json")) as f:
            rec = json.load(f)
        self.assertEqual(rec["disjoint"], {"4": True, "10": False})   # 2 x 10 > 12: fresh second draw
        self.assertEqual((rec["n_subjects"], rec["sizes"], rec["repeats"], rec["seed"]), (12, [4, 10], [3, 2], 3))
        self.assertEqual(rec["subsets"], got)
        # same seed -> same lists; a size's lists do not depend on the other sizes
        self.run_ms("b", "--sizes", "4,10", "--repeats", "3,2", "--seed", "3")
        self.assertEqual(self.lists("b"), got)
        self.run_ms("c", "--sizes", "4", "--repeats", "3", "--seed", "3")
        self.assertEqual(self.lists("c"), {k: v for k, v in got.items() if k.startswith("N4_")})
        self.run_ms("d", "--sizes", "4,10", "--repeats", "3,2", "--seed", "4")
        self.assertNotEqual(self.lists("d"), got)

    def test_errors(self):
        for extra in (("--sizes", "13", "--repeats", "1"), ("--sizes", "4,10", "--repeats", "1"),
                      ("--sizes", "1", "--repeats", "1"), ("--sizes", "4", "--repeats", "0"),
                      ("--sizes", "4,x", "--repeats", "1,1")):
            with self.subTest(extra=extra):
                rc, _, err = self.run_ms("e", *extra)
                self.assertEqual(rc, 2)
                self.assertIn("ERROR", err)
                self.assertFalse(os.path.exists(os.path.join(self.tmp, "e")))
        rc, _, err = self.run_ms("e", "--sizes", "13", "--repeats", "1")
        self.assertIn("size 13 exceeds the 12 subjects", err)


# ============================================================================ memory selection
def rec(name, status="ok", peak=39000.0, step=20.0, used=44000, total=49152, limit=42500):
    return {"name": name, "status": status, "gpu_peak_mb": peak, "mean_deform_step_s": step,
            "poll_max_used_mib": used, "poll_total_mib": total, "gpu_memory_limit_mb": limit}


def records(**over):
    """A full template_memory.json record set where everything passes; over[name] = dict of changes
    (None = record missing)."""
    base = {"v3_n16_c4": rec("v3_n16_c4", peak=33000.0, step=24.0), "v3_n12_c4": rec("v3_n12_c4", peak=30000.0, step=19.0),
            "v3_n8": rec("v3_n8", peak=28000.0, step=13.0), "v0": rec("v0", peak=38500.0, step=21.0),
            "v2": rec("v2", peak=41000.0, step=23.0), "v2_lim43500": rec("v2_lim43500", peak=41100.0, limit=43500),
            "v2_fp16": rec("v2_fp16", peak=40000.0), "v2_c8": rec("v2_c8", peak=40100.0),
            "v2_fp16_c8": rec("v2_fp16_c8", peak=39500.0), "v1": rec("v1", peak=39800.0),
            "v2_fdice": rec("v2_fdice", peak=40900.0), "v2_nojacgrad": rec("v2_nojacgrad", peak=39900.0)}
    short = {"peak": "gpu_peak_mb", "step": "mean_deform_step_s", "used": "poll_max_used_mib"}
    for k, v in over.items():
        if v is None:
            base.pop(k)
        else:
            base[k].update({short.get(a, a): b for a, b in v.items()})
    return list(base.values())


FAIL = {"peak": 41600.0}           # TF peak above 42500 - 1000


class TestMemorySelect(unittest.TestCase):

    def test_pass_rule(self):
        self.assertTrue(SEL.check(rec("x", peak=41500.0), 42500)[0])
        self.assertFalse(SEL.check(rec("x", peak=41500.5), 42500)[0])
        self.assertFalse(SEL.check(rec("x", status="oom"), 42500)[0])
        ok, why = SEL.check(rec("x", used=48700), 42500)          # 48700 > 49152 - 512
        self.assertFalse(ok)
        self.assertIn("poll max used", why[0])
        self.assertTrue(SEL.check(rec("x", used=48640), 42500)[0])
        ok, why = SEL.check(rec("x", used=None), 42500)
        self.assertEqual((ok, why), (False, ["no gpu_poll data"]))
        self.assertEqual(SEL.check(None, 42500), (False, ["not measured"]))

    def v2(self, **over):
        return SEL.select(records(**over))["v2"]

    def test_q8_order(self):
        v = self.v2()
        self.assertEqual((v["choice"], v["step"], v["tf_mem_limit_mb"], v["head_flags"], v["needs_ok"]),
                         ("v2", "0", 42500, "", None))
        # (1) v2 fails, the same head at 43500 with >= 2 GiB physical headroom
        v = self.v2(v2=FAIL, v2_lim43500={"peak": 42400.0, "used": 47000})
        self.assertEqual((v["choice"], v["step"], v["tf_mem_limit_mb"], v["head_flags"]), ("v2_lim43500", "1", 43500, ""))
        self.assertIn("--template-head h1", v["extra_args"])
        # 43500 above the TF margin (peak > 42500) -> fp16
        v = self.v2(v2=FAIL, v2_lim43500={"peak": 42600.0, "used": 46000})
        self.assertEqual(v["choice"], "v2_fp16")
        # 43500 fails the 2 GiB physical rule -> (2) fp16
        v = self.v2(v2=FAIL, v2_lim43500={"peak": 42400.0, "used": 47500})
        self.assertEqual((v["choice"], v["step"], v["tf_mem_limit_mb"], v["head_flags"]),
                         ("v2_fp16", "2", 42500, "--template-head-dtype float16"))
        self.assertTrue(v["extra_args"].endswith("--template-head-dtype float16"), v["extra_args"])
        lim_fail = {"status": "oom"}
        v = self.v2(v2=FAIL, v2_lim43500=lim_fail, v2_fp16=FAIL)
        self.assertEqual((v["choice"], v["step"], v["head_flags"]), ("v2_c8", "3", "--template-head-channels 8"))
        v = self.v2(v2=FAIL, v2_lim43500=lim_fail, v2_fp16=FAIL, v2_c8=FAIL)
        self.assertEqual((v["choice"], v["step"], v["head_flags"]),
                         ("v2_fp16_c8", "3b", "--template-head-dtype float16 --template-head-channels 8"))
        v = self.v2(v2=FAIL, v2_lim43500=lim_fail, v2_fp16=FAIL, v2_c8=FAIL, v2_fp16_c8=FAIL)
        self.assertEqual((v["choice"], v["step"], v["head_flags"], v["needs_ok"]),
                         ("v2_nojacgrad", "4", "--template-jacobian-grad false", "Jay's ok"))
        sel = SEL.select(records(v2=FAIL, v2_lim43500=lim_fail, v2_fp16=FAIL, v2_c8=FAIL, v2_fp16_c8=FAIL,
                                 v2_nojacgrad=FAIL))
        v = sel["v2"]
        self.assertEqual((v["choice"], v["step"], v["deform_n"], v["needs_ok"]), (None, "5", 3, "Jay's explicit ok"))
        self.assertIn("DEFORM_N=3", sel["env"]["V2"])
        self.assertEqual(len(v["tried"]), 6)
        # a missing record counts as not measured (falls through)
        v = self.v2(v2=None)
        self.assertEqual(v["choice"], "v2_lim43500")
        self.assertIn("v2: not measured", v["tried"][0])

    def test_v1_v0(self):
        sel = SEL.select(records())
        self.assertEqual((sel["v1"]["tf_mem_limit_mb"], sel["v1"]["flagged"]), (42500, False))
        self.assertEqual(sel["v1"]["extra_args"], "--group-config B --lambda-smooth 15 --lambda-fwd-ncc 1")
        self.assertEqual((sel["v0"]["pass"], sel["v0"]["flagged"]), (True, False))
        self.assertEqual(sel["env"]["V0"], 'TF_MEM_LIMIT_MB=42500 EXTRA_ARGS="--group-config B --lambda-smooth 15"')
        sel = SEL.select(records(v1=FAIL, v2_lim43500={"peak": 42000.0, "used": 46000}))
        self.assertEqual((sel["v1"]["tf_mem_limit_mb"], sel["v1"]["flagged"]), (43500, False))
        sel = SEL.select(records(v1=FAIL, v2_lim43500={"status": "oom"}, v0={"status": "timeout"}))
        self.assertEqual((sel["v1"]["tf_mem_limit_mb"], sel["v1"]["flagged"]), (None, True))
        self.assertEqual((sel["v0"]["pass"], sel["v0"]["flagged"]), (False, True))

    def test_v3_rule(self):
        sel = SEL.select(records())
        v3 = sel["v3"]
        self.assertEqual((v3["deform_n"], v3["chunk"], v3["t_step_s"]), (16, 4, 24.0))
        self.assertEqual(v3["steps"], 2500)            # floor(0.95 * 72000 / 24 / 500) * 500 = 5 * 500
        self.assertTrue(v3["extra_args"].endswith("--template-reg-chunk 4"), v3["extra_args"])
        self.assertIn("DEFORM_N=16", sel["env"]["V3"])
        self.assertIn("STEPS=2500", sel["env"]["V3"])
        # N 16 too slow -> N 12 (19 s -> floor(3600 / 500) * 500 = 3500)
        v3 = SEL.select(records(v3_n16_c4={"step": 26.0}))["v3"]
        self.assertEqual((v3["deform_n"], v3["chunk"], v3["steps"]), (12, 4, 3500))
        # N 16 / 12 fail memory -> N 8 unchunked, capped at 6000 steps (13 s -> 5000)
        v3 = SEL.select(records(v3_n16_c4={"status": "oom"}, v3_n12_c4=FAIL))["v3"]
        self.assertEqual((v3["deform_n"], v3["chunk"], v3["steps"]), (8, 0, 5000))
        self.assertNotIn("--template-reg-chunk", v3["extra_args"])
        self.assertEqual(SEL.v3_steps(5.0), 6000)
        self.assertEqual(SEL.v3_steps(20.0), 3000)        # 3420 -> 3000
        # V2's head dtype / channels carry over (not the Jacobian-gradient flag)
        sel = SEL.select(records(v2=FAIL, v2_lim43500={"status": "oom"}))
        self.assertIn("--template-head-dtype float16", sel["v3"]["extra_args"])
        sel = SEL.select(records(v2=FAIL, v2_lim43500={"status": "oom"}, v2_fp16=FAIL, v2_c8=FAIL, v2_fp16_c8=FAIL))
        self.assertEqual(sel["v3"]["head_flags"], "")
        self.assertNotIn("jacobian", sel["v3"]["extra_args"])
        sel = SEL.select(records(v3_n16_c4=FAIL, v3_n12_c4=FAIL, v3_n8={"step": 30.0}))
        self.assertEqual((sel["v3"]["deform_n"], sel["v3"]["flagged"], sel["env"]["V3"]), (None, True, None))

    def test_fwd_dice_headroom(self):
        f = SEL.select(records())["fwd_dice"]
        self.assertEqual((f["headroom_ok"], f["headroom_mib"]), (True, 1600.0))
        f = SEL.select(records(v2_fdice={"peak": 41100.0}))["fwd_dice"]
        self.assertEqual((f["headroom_ok"], f["headroom_mib"]), (False, 1400.0))
        f = SEL.select(records(v2_fdice={"status": "oom", "peak": None}))["fwd_dice"]
        self.assertEqual((f["headroom_ok"], f["headroom_mib"]), (False, None))

    def test_main(self):
        tmp = tempfile.mkdtemp(prefix="lt_sel_")
        try:
            mj = os.path.join(tmp, "template_memory.json")
            with open(mj, "w") as f:
                json.dump({"job": "77", "skip_steps": 2, "records": records()}, f)
            out = os.path.join(tmp, "o", "selection.json")
            rc, stdout, _ = quiet(SEL.main, ["--memory-json", mj, "--out", out])
            self.assertEqual(rc, 0)
            with open(out) as f:
                sel = json.load(f)
            self.assertEqual(sorted(sel), sorted(["rule", "configs", "v0", "v1", "v2", "v3", "fwd_dice", "env",
                                                  "memory_json", "job"]))
            self.assertEqual(sel["job"], "77")
            self.assertEqual(len(sel["configs"]), 12)
            for line in ("V0: TF_MEM_LIMIT_MB=42500", "V2: TF_MEM_LIMIT_MB=42500", "V3: TF_MEM_LIMIT_MB=42500 DEFORM_N=16",
                         "forward Dice headroom ok: True"):
                self.assertIn(line, stdout)
            rc, _, err = quiet(SEL.main, ["--memory-json", os.path.join(tmp, "missing.json"), "--out", out])
            self.assertEqual(rc, 2)
            self.assertIn("cannot read", err)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_reference_json_and_train_hours(self):
        """lt-memfix rerun: v0 / V3 from the reference job only; v1 / v2 and the fallbacks never."""
        new = [r for r in records() if r["name"] in ("v1", "v2", "v2_lim43500", "v2_fp16", "v2_c8", "v2_fdice")]
        old = records(v2={"status": "oom"}, v1={"status": "oom"}, v0={"peak": 36708.0})
        merged = SEL.merge_reference(new, old)
        by = {r["name"]: r for r in merged}
        self.assertEqual(sorted(by), sorted(["v1", "v2", "v2_lim43500", "v2_fp16", "v2_c8", "v2_fdice", "v0",
                                             "v3_n16_c4", "v3_n12_c4", "v3_n8"]))     # no v2_fp16_c8 / nojacgrad
        self.assertEqual((by["v2"]["status"], by["v1"]["status"]), ("ok", "ok"))     # the new job wins
        self.assertEqual((by["v0"]["source"], by["v0"]["gpu_peak_mb"]), ("reference", 36708.0))
        self.assertNotIn("source", by["v2"])
        sel = SEL.select(merged)
        self.assertEqual((sel["v2"]["choice"], sel["v0"]["flagged"], sel["v3"]["deform_n"]), ("v2", False, 16))
        self.assertEqual(sel["configs"]["v0"]["source"], "reference")
        self.assertEqual((sel["v2"]["t_step_s"], sel["v2"]["train_hours"]), (23.0, 19.17))   # 3000 x 23 s
        self.assertEqual((sel["v1"]["t_step_s"], sel["v1"]["train_hours"]), (20.0, 16.67))
        self.assertIsNone(SEL.select(records(v2=FAIL, v2_lim43500={"status": "oom"}, v2_fp16=FAIL, v2_c8=FAIL,
                                             v2_fp16_c8=FAIL, v2_nojacgrad=FAIL))["v2"]["train_hours"])
        tmp = tempfile.mkdtemp(prefix="lt_sel_ref_")
        try:
            mj, rj = os.path.join(tmp, "new.json"), os.path.join(tmp, "old.json")
            for path, recs, job in ((mj, new, "88"), (rj, old, "10702477")):
                with open(path, "w") as f:
                    json.dump({"job": job, "records": recs}, f)
            out = os.path.join(tmp, "selection.json")
            rc, stdout, _ = quiet(SEL.main, ["--memory-json", mj, "--out", out, "--reference-json", rj])
            self.assertEqual(rc, 0)
            with open(out) as f:
                sel = json.load(f)
            self.assertEqual((sel["job"], sel["reference_job"]), ("88", "10702477"))
            self.assertEqual(sel["reference_json"], os.path.abspath(rj))
            self.assertIn("[reference job]", stdout)
            self.assertIn("3000 steps ~ 19.17 h", stdout)
            rc, _, err = quiet(SEL.main, ["--memory-json", mj, "--out", out, "--reference-json",
                                          os.path.join(tmp, "missing.json")])
            self.assertEqual(rc, 2)
            self.assertIn("cannot read", err)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================ template_detail
class TestTemplateDetail(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="lt_detail_")
        cls.shape = (32, 32, 32)
        cls.proc = os.path.join(cls.tmp, "proc")
        imgs, labs = write_processed(cls.proc, 3, cls.shape)
        cls.pred = os.path.join(cls.tmp, "pred")
        write_predict_dir(cls.pred, imgs, labs)
        rng = np.random.RandomState(5)
        st = AS.stats_from_sums(*[np.load(os.path.join(cls.pred, "template_stats.npz"))[k] for k in AS.SUM_KEYS],
                                n=3)
        cls.delta = (0.05 * ndimage.gaussian_filter(rng.standard_normal(cls.shape), 1.0)).astype(np.float32)
        save(os.path.join(cls.pred, "atlas_mean.nii.gz"), st["M"])
        save(os.path.join(cls.pred, "atlas_jacw.nii.gz"), st["A"])
        save(os.path.join(cls.pred, "atlas_learned.nii.gz"), st["A"] + cls.delta)
        save(os.path.join(cls.pred, "atlas_delta.nii.gz"), cls.delta)
        cls.st = st

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_arm_with_stats(self):
        out = os.path.join(self.tmp, "out_arm")
        p = self.pred
        rc, _, err = quiet(DET.main, ["--processed-dir", self.proc, "--atlas-seg", os.path.join(p, "atlas_seg.nii.gz"),
                                      "--atlas", "mean=" + os.path.join(p, "atlas_mean.nii.gz"),
                                      "--atlas", "jacw=" + os.path.join(p, "atlas_jacw.nii.gz"),
                                      "--atlas", "learned=" + os.path.join(p, "atlas_learned.nii.gz"),
                                      "--stats", os.path.join(p, "template_stats.npz"), "--spectrum-subjects", "2",
                                      "--out", out])
        self.assertEqual(rc, 0, err)
        with open(os.path.join(out, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual(sorted(s["atlases"]), ["jacw", "learned", "mean"])
        self.assertEqual(sorted(s["regions"]), sorted(["all", "edge3", "wm", "cortex", "deep_gm", "ventricles",
                                                       "cerebellum"]))
        self.assertEqual(len(s["native"]["subjects"]), 2)
        self.assertTrue(0.0 < s["native"]["csf_frac"] < 1.0)
        for name, a in s["atlases"].items():
            for r in ("all", "edge3", "wm", "cortex"):
                self.assertTrue(np.isfinite(a["grad"][r]) and a["grad"][r] > 0, (name, r, a["grad"]))
            for b in ("0.10-0.20", "0.20-0.30"):
                self.assertTrue(np.isfinite(a["band_ratio_vs_native"][b]) and a["band_ratio_vs_native"][b] > 0)
            self.assertTrue(0.0 <= a["overshoot_frac"] <= 1.0)
            self.assertTrue(np.isfinite(a["csf_frac"]))
        # gradient = np.gradient magnitude over the region of the coarse classes
        T = self.st["A"]
        g = np.gradient(T)
        mag = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
        seg = np.asarray(nib.load(os.path.join(p, "atlas_seg.nii.gz")).dataobj).astype(np.int32)
        idx = DET.ASD.region_index(DET.ASD.coarse(seg))["all"]
        self.assertAlmostEqual(s["atlases"]["jacw"]["grad"]["all"], float(mag.ravel()[idx].mean()), places=5)
        m = self.st["mask"]
        out_ = (T < self.st["M"] - 2.5 * self.st["SD"]) | (T > self.st["M"] + 2.5 * self.st["SD"])
        self.assertAlmostEqual(s["atlases"]["jacw"]["overshoot_frac"], float(out_[m].mean()), places=6)
        self.assertAlmostEqual(s["delta"]["max_abs"], float(np.abs(self.delta).max()), places=6)
        self.assertAlmostEqual(s["delta"]["rms_rel"], s["delta"]["rms"] / 0.2, places=5)
        with open(os.path.join(out, "table.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["name"] for r in rows], ["mean", "jacw", "learned"])
        self.assertIn("grad_cortex", rows[0])
        # contrast block (PET template design D11): independent numpy computation
        cls_ = DET.ASD.coarse(seg)
        edge = (cls_ > 0) & ~ndimage.binary_erosion(cls_ > 0, iterations=3)
        Td = T.astype(np.float64)
        wmc = abs(Td[(cls_ == 1) & ~edge].mean() - Td[(cls_ == 2) & ~edge].mean())
        p9010 = np.percentile(Td[seg > 0], 90) - np.percentile(Td[seg > 0], 10)
        rj = s["atlases"]["jacw"]
        self.assertAlmostEqual(rj["contrast"]["wm_cortex"], wmc, places=6)
        self.assertAlmostEqual(rj["contrast"]["p90_p10"], p9010, places=6)
        for kind, c in (("wm_cortex", wmc), ("p90_p10", p9010)):
            for r in ("all", "cortex"):
                self.assertAlmostEqual(rj["grad_norm"][kind][r], rj["grad"][r] / c, places=6)
        cols = list(rows[0].keys())
        new = ["contrast_wm_cortex", "contrast_p90_p10", "gradn_wmc_all", "gradn_wmc_cortex", "gradn_p9010_all",
               "gradn_p9010_cortex"]
        self.assertEqual(cols[-6:], new)
        self.assertEqual(cols.index("overshoot_frac"), len(cols) - 7)
        self.assertAlmostEqual(float(rows[1]["gradn_p9010_cortex"]), rj["grad_norm"]["p90_p10"]["cortex"], places=6)
        # a constant atlas has no contrast -> NaN normalised sharpness
        con = DET.contrast(np.ones(seg.shape, np.float32), DET.ASD.region_index(cls_), seg)
        self.assertEqual(con["p90_p10"], 0.0)
        gn = DET.grad_normalised({"all": 0.1, "cortex": 0.2}, con)
        self.assertTrue(np.isnan(gn["p90_p10"]["cortex"]) and np.isnan(gn["wm_cortex"]["all"]))

    def test_eval_summary_and_errors(self):
        summ = os.path.join(self.tmp, "eval_summary.json")
        with open(summ, "w") as f:
            json.dump({"atlas": os.path.join(self.pred, "atlas.nii.gz"),
                       "atlas_seg": os.path.join(self.pred, "atlas_seg.nii.gz")}, f)
        out = os.path.join(self.tmp, "out_base")
        rc, _, err = quiet(DET.main, ["--processed-dir", self.proc, "--eval-summary", "ants=" + summ,
                                      "--spectrum-subjects", "1", "--out", out])
        self.assertEqual(rc, 0, err)
        with open(os.path.join(out, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual(list(s["atlases"]), ["ants"])
        self.assertNotIn("overshoot_frac", s["atlases"]["ants"])
        self.assertIsNone(s["delta"])
        rc, _, err = quiet(DET.main, ["--processed-dir", self.proc, "--atlas-seg", os.path.join(self.pred, "atlas_seg.nii.gz"),
                                      "--atlas", "x=" + os.path.join(self.tmp, "missing.nii.gz"), "--out", out])
        self.assertEqual(rc, 1)
        self.assertIn("missing file", err)
        rc, _, err = quiet(DET.main, ["--processed-dir", self.proc, "--atlas-seg", os.path.join(self.pred, "atlas_seg.nii.gz"),
                                      "--atlas", "nameonly", "--out", out])
        self.assertEqual(rc, 2)


# ============================================================================ template_loo
class TestTemplateLoo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="lt_loo_")
        cls.proc = os.path.join(cls.tmp, "proc")
        cls.imgs, labs = write_processed(cls.proc, 4)
        cls.pred = os.path.join(cls.tmp, "pred")
        cls.parts = write_predict_dir(cls.pred, cls.imgs, labs)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_subtraction_equals_recomputation(self):
        sums, n = LOO.load_sums(os.path.join(self.pred, "template_stats.npz"))
        self.assertEqual(n, 4)
        for k in range(n):
            moved, fwd, _ = self.parts[k]
            a = LOO.loo_stats(sums, n, LOO.contributions(moved, fwd))
            b = recomputed_loo(self.parts, k)
            for key in ("A", "M", "SD", "L", "support"):
                np.testing.assert_allclose(a[key], b[key], atol=1e-4, err_msg="%s subject %d" % (key, k))
            np.testing.assert_array_equal(a["mask"], b["mask"])

    def test_run_without_head(self):
        out = os.path.join(self.tmp, "out")
        rc, _, err = quiet(LOO.main, ["--predict-dir", self.pred, "--processed-dir", self.proc, "--out", out,
                                      "--lncc-window", "5"])
        self.assertEqual(rc, 0, err)
        with open(os.path.join(out, "per_subject.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["subject"] for r in rows], ["s%02d" % k for k in range(4)])
        self.assertNotIn("fwd_lncc_learned_loo", rows[0])
        atlas = np.asarray(nib.load(os.path.join(self.pred, "atlas.nii.gz")).dataobj, np.float32)
        for k, r in enumerate(rows):
            _, _, inv = self.parts[k]
            img = self.imgs[k]
            st = recomputed_loo(self.parts, k)
            for kind, T in (("mean", st["M"]), ("jacw", st["A"])):
                lncc, ncc = LOO.forward_fit(T, inv, img, 5)
                self.assertAlmostEqual(float(r["fwd_lncc_%s_loo" % kind]), lncc, delta=1e-4)
                self.assertAlmostEqual(float(r["fwd_ncc_%s_loo" % kind]), ncc, delta=1e-4)
            m = img > 0
            want = EM.lncc(F.warp(atlas, inv, 1), img, m, 5)
            self.assertAlmostEqual(float(r["fwd_lncc_atlas"]), want, places=6)
            self.assertAlmostEqual(float(r["fwd_lncc_jacw"]), want, delta=1e-5)     # atlas == inclusive A_J
        with open(os.path.join(out, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual((s["n_total"], s["n_evaluated"], s["head"], s["checkpoint"]), (4, 4, False, None))
        self.assertIn("jacw_minus_mean_loo", s["guard"])
        self.assertNotIn("learned_minus_jacw_loo", s["guard"])
        self.assertAlmostEqual(s["metrics"]["fwd_lncc_jacw_loo"]["mean"],
                               float(np.mean([float(r["fwd_lncc_jacw_loo"]) for r in rows])), places=6)
        # --checkpoint auto on a jacw run -> no head; a seeded subset
        rc, _, err = quiet(LOO.main, ["--predict-dir", self.pred, "--processed-dir", self.proc, "--out", out + "2",
                                      "--checkpoint", "auto", "--subjects", "2", "--seed", "1"])
        self.assertEqual(rc, 0, err)
        with open(os.path.join(out + "2", "summary.json")) as f:
            s2 = json.load(f)
        self.assertEqual((s2["n_evaluated"], s2["head"]), (2, False))

    def test_errors(self):
        out = os.path.join(self.tmp, "err")
        bad = os.path.join(self.tmp, "pred_missing")
        shutil.copytree(self.pred, bad)
        os.remove(os.path.join(bad, "s02_T1w_inv.nii.gz"))
        rc, _, err = quiet(LOO.main, ["--predict-dir", bad, "--processed-dir", self.proc, "--out", out])
        self.assertEqual(rc, 1)
        self.assertIn("s02_T1w_inv.nii.gz", err)
        os.remove(os.path.join(bad, "template_stats.npz"))
        rc, _, err = quiet(LOO.main, ["--predict-dir", bad, "--processed-dir", self.proc, "--out", out])
        self.assertEqual(rc, 1)
        self.assertIn("template_stats.npz", err)
        lst = os.path.join(self.tmp, "three.txt")
        with open(lst, "w") as f:
            f.write("s00_T1w\ns01_T1w\ns02_T1w\n")
        rc, _, err = quiet(LOO.main, ["--predict-dir", self.pred, "--processed-dir", self.proc, "--out", out,
                                      "--subjects-file", lst])
        self.assertEqual(rc, 1)
        self.assertIn("n = 4 but 3 subjects", err)


# ============================================================================ n-curve table
class TestNcurveTable(unittest.TestCase):

    def test_table(self):
        tmp = tempfile.mkdtemp(prefix="lt_nct_")
        try:
            root = os.path.join(tmp, "root")

            def put(path, obj):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    json.dump(obj, f)

            vals = {("armA", "N4_r1"): 0.60, ("armA", "N4_r2"): 0.64, ("armA", "N10_r1"): 0.70}
            for (arm, run), v in vals.items():
                d = os.path.join(root, arm, run)
                for kind, off in (("mean", 0.0), ("jacw", 0.01)):
                    put(os.path.join(d, "eval_%s" % kind, "summary.json"),
                        {"subject_metrics": {"template_lncc": {"mean": v + off + 0.1},
                                             "forward_lncc": {"mean": v + off}}})
                put(os.path.join(d, "loo", "summary.json"),
                    {"metrics": {"fwd_lncc_mean_loo": {"mean": v - 0.05}, "fwd_lncc_jacw_loo": {"mean": v - 0.04}}})
                if run != "N10_r1":
                    put(os.path.join(d, "detail", "summary.json"),
                        {"atlases": {"mean": {"grad": {"cortex": v / 10}}, "jacw": {"grad": {"cortex": v / 9}}}})
            os.makedirs(os.path.join(root, "subsets"))
            os.makedirs(os.path.join(root, "_table", "N4_r1"))
            out = os.path.join(tmp, "out")
            rc, _, err = quiet(NCT.main, ["--root", root, "--out", out])
            self.assertEqual(rc, 0, err)
            with open(os.path.join(out, "table.csv")) as f:
                rows = list(csv.DictReader(f))
            key = {(r["name"], int(r["n"]), r["kind"]): r for r in rows}
            self.assertEqual(sorted(key), [("armA", 4, "jacw"), ("armA", 4, "mean"), ("armA", 10, "jacw"),
                                           ("armA", 10, "mean")])       # no learned rows (all NaN)
            r = key[("armA", 4, "jacw")]
            self.assertEqual(int(r["repeats"]), 2)
            self.assertAlmostEqual(float(r["fwd_lncc_mean"]), 0.63, places=6)
            self.assertAlmostEqual(float(r["fwd_lncc_sd"]), 0.02, places=6)
            self.assertAlmostEqual(float(r["fwd_lncc_loo_mean"]), 0.58, places=6)
            self.assertAlmostEqual(float(r["template_lncc_mean"]), 0.73, places=6)
            self.assertAlmostEqual(float(r["cortex_grad_mean"]), (0.60 + 0.64) / 2 / 9, places=6)
            r10 = key[("armA", 10, "mean")]
            self.assertEqual(r10["cortex_grad_mean"], "nan")           # missing detail -> NaN
            self.assertAlmostEqual(float(r10["fwd_lncc_sd"]), 0.0)
            self.assertTrue(os.path.isfile(os.path.join(out, "ncurve.png")))
            with open(os.path.join(out, "table.md")) as f:
                md = f.read()
            self.assertIn("| armA | 4 | jacw | 2 |", md)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
