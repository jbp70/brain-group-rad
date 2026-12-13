"""TF-free tests of the PET population-template evaluation (PET-template plan D9-D12, FEAT-003):
scripts/pet_template_eval.py (spec expansion, subset, eval with the convention gate, consistency
vs a brute-force reference, loo / detail stages, table, figure staging),
scripts/figure_atlas.py --column (parse_columns) and slurm/pet_template_eval.sh (header,
bash -n, BGR_DRY_RUN stub run).

Runs in the py3.8 env without TensorFlow (tests/run_tests_wsl.sh TF-free list). Synthetic data:
two processed datasets <pid>_T1w / <pid>_PET on one tiny grid with identical labels
(labels_synthseg DK-like ids 1001 / 2001 cortex + 2 / 41 white matter, labels_train18) and fake
method outputs in the predict layout (fwd / inv / moved per subject, atlas, atlas_seg; 'ours'
also atlas_mean / atlas_seg_vote / atlas_jacw / template_stats.npz / predict.json).
"""
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy import ndimage

from evaluation import atlas_stats as AS
from evaluation import fields as F
from evaluation import metrics as EM
from tests.test_template_tools import quiet, save, smooth_field

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SH = os.path.join(REPO, "slurm", "pet_template_eval.sh")
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
BASH = shutil.which("bash")
GRID = (24, 26, 22)
PIDS = ["p01", "p02", "p03", "p04"]
try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


def load_script(name):
    spec = importlib.util.spec_from_file_location("pte_test_" + name, os.path.join(REPO, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod        # forked pool workers pickle module functions by name
    spec.loader.exec_module(mod)
    return mod


PTE = load_script("pet_template_eval")
FA = load_script("figure_atlas")


def _read(path):
    with open(path) as f:
        return f.read()


def _json(path):
    with open(path) as f:
        return json.load(f)


def _csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def subject_labels(shape, k):
    """Ball brain: cortex shell 1001 (left) / 2001 (right), white matter 2 / 41; train18 1 = WM, 2 = cortex."""
    g = np.indices(shape).astype(np.float32)
    c = (np.array(shape, np.float32) - 1) / 2 + np.array([0.3 * k, -0.2 * k, 0.1 * k], np.float32)
    r = np.sqrt(sum((g[i] - c[i]) ** 2 for i in range(3)))
    R = min(shape) / 2.0 - 1.0
    left = g[0] < c[0]
    lab = np.zeros(shape, np.int16)
    lab[(r < R) & left] = 1001
    lab[(r < R) & ~left] = 2001
    lab[(r < 0.5 * R) & left] = 2
    lab[(r < 0.5 * R) & ~left] = 41
    t18 = np.zeros(shape, np.uint8)
    t18[lab >= 1000] = 2
    t18[(lab == 2) | (lab == 41)] = 1
    return lab, t18


def write_dataset(root, pids, suffix, values, seed):
    """Processed dataset: <pid>_<suffix>/{image, labels_synthseg, labels_train18}.nii.gz + meta.json."""
    rng = np.random.RandomState(seed)
    out = []
    for k, pid in enumerate(pids):
        lab, t18 = subject_labels(GRID, k)
        img = np.zeros(GRID, np.float32)
        img[t18 == 1], img[t18 == 2] = values
        img += 0.3 * ndimage.gaussian_filter(rng.standard_normal(GRID), 1.0) * (lab > 0)
        img = np.clip(img, 0.01, None) * (lab > 0)
        d = os.path.join(root, "%s_%s" % (pid, suffix))
        os.makedirs(d)
        save(os.path.join(d, "image.nii.gz"), img.astype(np.float32))
        save(os.path.join(d, "labels_synthseg.nii.gz"), lab)
        save(os.path.join(d, "labels_train18.nii.gz"), t18)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"row": {"subject": pid, "dataset": "x"}, "status": "completed"}, f)
        out.append((os.path.basename(d), img.astype(np.float32), lab))
    return out


def inverse_of(fwd, iters=15):
    inv = -fwd
    for _ in range(iters):
        inv = -np.stack([ndimage.map_coordinates(fwd[..., c], np.indices(fwd.shape[:3]) + np.moveaxis(inv, -1, 0),
                                                 order=1, mode="nearest") for c in range(3)], -1)
    return inv.astype(np.float32)


def write_method(out, subs, fields, ours=False, bad_moved=False):
    """Predict-layout outputs of one method (identity affine: mm == voxels, xyz +++ mm)."""
    os.makedirs(out)
    acc = AS.JacobianAtlasAccumulator(len(subs), GRID, np.int32)
    for k, ((sd, img, lab), fwd) in enumerate(zip(subs, fields)):
        inv = inverse_of(fwd)
        moved = F.warp(img, -fwd if bad_moved else fwd, 1).astype(np.float32)
        acc.add(k, moved, F.warp(lab.astype(np.int32), fwd, 0), fwd)
        save(os.path.join(out, sd + "_fwd.nii.gz"), fwd)
        save(os.path.join(out, sd + "_inv.nii.gz"), inv)
        save(os.path.join(out, sd + "_moved.nii.gz"), moved)
    st = acc.finish()
    if ours:
        arrays = dict(st["sums"])
        arrays.update(n=np.asarray(len(subs), np.int64), m=np.asarray(0.5, np.float32), s=np.asarray(0.2, np.float32))
        np.savez(os.path.join(out, "template_stats.npz"), **arrays)
        save(os.path.join(out, "atlas.nii.gz"), st["A_J"])
        save(os.path.join(out, "atlas_seg.nii.gz"), st["wvote"].astype(np.int16))
        save(os.path.join(out, "atlas_jacw.nii.gz"), st["A_J"])
        save(os.path.join(out, "atlas_mean.nii.gz"), st["mean"])
        save(os.path.join(out, "atlas_seg_vote.nii.gz"), st["vote"].astype(np.int16))
        with open(os.path.join(out, "predict.json"), "w") as f:
            json.dump({"status": "ok", "template": {"requested": "jacw", "used": "jacw"}}, f)
    else:
        save(os.path.join(out, "atlas.nii.gz"), st["mean"])
        save(os.path.join(out, "atlas_seg.nii.gz"), st["vote"].astype(np.int16))


def make_spec(extra_methods=None):
    m = {"identity": {"identity": True, "title": "Identity"},
         "fake": {"fields": "{proj}/methods/fake_{mod}", "title": "Fake"},
         "ours": {"fields": "{proj}/methods/ours_{mod}", "ours": True, "primary": "jacw", "title": "Ours",
                  "templates": {"mean": ["atlas_mean.nii.gz", "atlas_seg_vote.nii.gz"],
                                "jacw": ["atlas_jacw.nii.gz", "atlas_seg.nii.gz"]}},
         "bad": {"modalities": ["t1"], "fields": "{proj}/methods/bad_t1"},
         "identity_n3": {"identity": True, "subset": "n3"}}
    m.update(extra_methods or {})
    return {"processed": {"t1": "{proj}/proc_t1", "pet": "{proj}/proc_pet"},
            "pairs_18": "6", "subsets": {"n3": "{proj}/subset_n3.txt"},
            "roots": {"eval": "{proj}/eval", "consistency": "{proj}/cons", "loo": "{proj}/loo",
                      "detail": "{proj}/detail", "out": "{proj}/out"},
            "methods": m, "figure_columns": ["fake", "ours:mean", "ours:jacw", "missing"],
            "figure_reference": "t1:ours:jacw"}


def ref_compose(a, b, x):
    """Brute force u(x) = a(x) + b(x + a(x)), trilinear with edge clamping, float64."""
    n = np.array(a.shape[:3])
    p = np.clip(np.asarray(x, np.float64) + a[tuple(x)], 0, n - 1)
    i0 = np.minimum(np.floor(p).astype(int), n - 2)
    t = p - i0
    v = np.zeros(3)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[0] if dx else 1 - t[0]) * (t[1] if dy else 1 - t[1]) * (t[2] if dz else 1 - t[2])
                v += w * b[i0[0] + dx, i0[1] + dy, i0[2] + dz].astype(np.float64)
    return a[tuple(x)].astype(np.float64) + v


# ============================================================================ spec expansion
class TestSpec(unittest.TestCase):

    def test_default_spec(self):
        spec = PTE.load_spec("/tmp/x")
        parts = PTE.eval_parts(spec, 12)
        names = [p["name"] for p in parts]
        self.assertEqual(len(names), 34)
        self.assertEqual(len(set(names)), 34)
        for n in ("t1_identity", "pet_identity_t18", "t1_ants", "pet_brainmorph_t18", "t1_ours_synth",
                  "t1_ours_synth_mean", "pet_ours_synthv2_jacw", "pet_ours_synthv2_mean", "t1_ours_ltv2_t18",
                  "pet_multimorph", "t1_multimorph_t18"):
            self.assertIn(n, names)
        for n in ("pet_ours_ltv2", "t1_ours_synth_jacw", "t1_ours_synthv2_learned", "pet_multimorph_n101",
                  "pet_ours_synthv2_n101", "t1_identity_n101"):
            self.assertNotIn(n, names)
        by = {p["name"]: p for p in parts}
        a = by["pet_ours_synthv2"]["argv"]
        F_ = "/tmp/x/results/predict_adni_tau/pet_v2_synthv2_tta_flip8_rc2/fields"
        self.assertEqual(a[:5], ["run", "--processed-dir", "/tmp/x/data/processed/adni_tau_pet_mni_v2", "--label-name",
                                 "synthseg"])
        t1v2 = by["t1_ours_synthv2"]["argv"]
        self.assertEqual(t1v2[t1v2.index("--fwd") + 1],
                         "/tmp/x/results/predict_adni_tau/t1_synthv2_tta_flip8_rc2/fields/{subject_dir}_fwd.nii.gz")
        t1p = by["t1_ants"]["argv"]
        self.assertEqual(t1p[t1p.index("--processed-dir") + 1], "/tmp/x/data/processed/adni_tau_t1_mni")
        for name, F2 in (("pet_ants", "/tmp/x/baselines/ants/adni_tau_pet_v2_results/deformable_nolinear"),
                         ("pet_brainmorph", "/tmp/x/baselines/brainmorph/adni_tau_pet_v2_results/tps_0"),
                         ("pet_multimorph", "/tmp/x/baselines/multimorph/adni_tau_pet_v2_results"),
                         ("t1_multimorph", "/tmp/x/baselines/multimorph/adni_tau_t1_results"),
                         ("pet_ours_synth", "/tmp/x/results/predict_adni_tau/pet_v2_synth_tta_flip8_rc2/fields")):
            av = by[name]["argv"]
            self.assertEqual(av[av.index("--fwd") + 1], F2 + "/{subject_dir}_fwd.nii.gz", name)
            self.assertNotIn("--subjects-file", av)
        for flag, val in (("--atlas", F_ + "/atlas.nii.gz"), ("--atlas-seg", F_ + "/atlas_seg.nii.gz"),
                          ("--pairs", "all"), ("--fwd", F_ + "/{subject_dir}_fwd.nii.gz"), ("--components", "xyz"),
                          ("--signs", "+++"), ("--units", "mm"), ("--workers", "12"),
                          ("--out", "/tmp/x/results/eval_adni_tau/pet_ours_synthv2")):
            self.assertEqual(a[a.index(flag) + 1], val, flag)
        self.assertIn("--forward-metrics", a)
        self.assertNotIn("--subjects-file", a)
        t18 = by["pet_ours_synthv2_t18"]["argv"]
        self.assertNotIn("--atlas-seg", t18)
        self.assertNotIn("--forward-metrics", t18)
        self.assertEqual(t18[t18.index("--label-name") + 1], "train18")
        self.assertEqual(t18[t18.index("--pairs") + 1], "4040")
        self.assertEqual(t18[t18.index("--seed") + 1], "0")
        self.assertEqual(t18[t18.index("--atlas") + 1], F_ + "/atlas.nii.gz")
        tp = by["pet_ours_synthv2_mean"]["argv"]
        self.assertEqual(tp[tp.index("--atlas") + 1], F_ + "/atlas_mean.nii.gz")
        self.assertEqual(tp[tp.index("--atlas-seg") + 1], F_ + "/atlas_seg_vote.nii.gz")
        self.assertEqual(tp[tp.index("--pairs") + 1], "none")
        ident = by["t1_identity"]["argv"]
        self.assertIn("--identity", ident)
        self.assertNotIn("--fwd", ident)
        self.assertNotIn("--atlas", ident)
        self.assertIsNone(by["t1_identity"]["gate"])
        g = by["t1_ants"]["gate"]
        self.assertEqual(g["argv"][0], "check-convention")
        self.assertEqual(g["argv"][g["argv"].index("--moved") + 1],
                         "/tmp/x/baselines/ants/adni_tau_t1_results/deformable_nolinear/{subject_dir}_moved.nii.gz")
        self.assertEqual(g["conv"], {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False})
        cons = {p["name"]: p for p in PTE.consistency_parts(spec)}
        self.assertEqual(cons["identity"]["note"], "zero by construction")
        self.assertIsNotNone(cons["ours_ltv2"]["note"])
        self.assertIsNone(cons["ants"]["note"])
        self.assertIsNone(cons["multimorph"]["subjects"])
        self.assertEqual((cons["multimorph"]["proc_b"], cons["multimorph"]["fields_b"]),
                         ("/tmp/x/data/processed/adni_tau_pet_mni_v2", "/tmp/x/baselines/multimorph/adni_tau_pet_v2_results"))
        self.assertEqual(cons["ours_synthv2"]["fields_a"], "/tmp/x/results/predict_adni_tau/t1_synthv2_tta_flip8_rc2/fields")
        loo = [p["name"] for p in PTE.loo_parts(spec)]
        self.assertEqual(loo, ["t1_ours_synth", "pet_ours_synth", "t1_ours_synthv2", "pet_ours_synthv2", "t1_ours_ltv2"])
        lp = PTE.loo_parts(spec)[0]
        self.assertEqual(lp["out"], "/tmp/x/results/template_loo/adni_t1_ours_synth")
        self.assertEqual(lp["argv"][lp["argv"].index("--checkpoint") + 1], "auto")
        det = {p["name"]: p for p in PTE.detail_parts(spec)}
        self.assertNotIn("t1_identity", det)
        self.assertIn("--eval-summary", det["pet_ants"]["argv"])
        dv = det["t1_ours_synthv2"]["argv"]
        self.assertEqual([dv[i + 1].split("=")[0] for i, x in enumerate(dv) if x == "--atlas"],
                         ["mean", "jacw", "learned"])
        cols = [c["key"] for c in PTE.figure_columns(spec, "pet")]
        self.assertEqual(cols, ["pet_brainmorph", "pet_ants", "pet_multimorph", "pet_ours_synth_mean",
                                "pet_ours_synth_jacw", "pet_ours_synthv2_learned", "t1_ours_synthv2_learned"])
        self.assertEqual(len(PTE.figure_columns(spec, "t1")), 6)

    def test_spec_override_and_parts_stage(self):
        tmp = tempfile.mkdtemp(prefix="pte_spec_")
        try:
            sp = os.path.join(tmp, "spec.json")
            with open(sp, "w") as f:
                json.dump(make_spec(), f)
            spec = PTE.load_spec(tmp, sp)
            self.assertEqual(spec["processed"]["t1"], tmp + "/proc_t1")
            self.assertEqual(spec["label_name"], "synthseg")              # default kept
            names = [p["name"] for p in PTE.eval_parts(spec)]
            self.assertEqual(names, ["t1_identity", "t1_identity_t18", "pet_identity", "pet_identity_t18",
                                     "t1_fake", "t1_fake_t18", "pet_fake", "pet_fake_t18",
                                     "t1_ours", "t1_ours_mean", "t1_ours_t18", "pet_ours", "pet_ours_mean", "pet_ours_t18",
                                     "t1_bad", "t1_bad_t18", "t1_identity_n3", "t1_identity_n3_t18", "pet_identity_n3",
                                     "pet_identity_n3_t18"])
            by = {p["name"]: p for p in PTE.eval_parts(spec)}
            self.assertEqual(by["pet_identity_n3"]["argv"][by["pet_identity_n3"]["argv"].index("--subjects-file") + 1],
                             tmp + "/subset_n3.txt")
            self.assertEqual(by["t1_fake_t18"]["argv"][by["t1_fake_t18"]["argv"].index("--pairs") + 1], "6")
            rc, out, err = quiet(PTE.main, ["parts", "--proj", tmp, "--spec", sp])
            self.assertEqual(rc, 0, err)
            self.assertIn("t1_ours_mean", out)
            self.assertIn("skipped (zero by construction)", out)
            self.assertIn("python scripts/template_loo.py", out)
            self.assertFalse(os.path.exists(os.path.join(tmp, "eval")))
            rc, out, _ = quiet(PTE.main, ["eval", "--proj", tmp, "--spec", sp, "--dry-run", "--only", "t1_*"])
            self.assertEqual(rc, 0)
            runs = [ln for ln in out.splitlines() if ln.startswith("RUN ")]
            self.assertEqual(len(runs), 11)
            self.assertEqual(len([ln for ln in out.splitlines() if ln.startswith("GATE ")]), 3)
            with open(sp, "w") as f:
                json.dump({"methods": {"x": {"title": "no fields"}}}, f)
            rc, _, err = quiet(PTE.main, ["parts", "--proj", tmp, "--spec", sp])
            self.assertEqual(rc, 2)
            self.assertIn("fields", err)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_spec_points_pet_at_another_dataset(self):
        """A recipe-2 PET dataset (adni_tau_pet_mni_v2): spec 'processed' + per-modality 'fields' dicts reach every
        stage; string fields keep the '{mod}' pattern."""
        tmp = tempfile.mkdtemp(prefix="pte_v2_")
        try:
            sp = os.path.join(tmp, "spec.json")
            v2 = "{proj}/data/processed/adni_tau_pet_mni_v2"
            with open(sp, "w") as f:
                json.dump({"processed": {"t1": "{proj}/data/processed/adni_tau_t1_mni", "pet": v2},
                           "roots": {k: "{proj}/results/v2/" + k for k in ("eval", "consistency", "loo", "detail",
                                                                            "out")},
                           "methods": {"identity": {"identity": True},
                                       "ants": {"fields": {"t1": "{proj}/b/ants/adni_tau_t1_results/d",
                                                           "pet": "{proj}/b/ants/adni_tau_pet_v2_results/d"}},
                                       "bm": {"fields": "{proj}/b/bm/adni_tau_{mod}_results/tps_0"}}}, f)
            spec = PTE.load_spec(tmp, sp)
            self.assertEqual(spec["processed"]["pet"], tmp + "/data/processed/adni_tau_pet_mni_v2")
            self.assertEqual(PTE.mfields(spec["methods"]["ants"], "pet"), tmp + "/b/ants/adni_tau_pet_v2_results/d")
            self.assertEqual(PTE.mfields(spec["methods"]["ants"], "t1"), tmp + "/b/ants/adni_tau_t1_results/d")
            self.assertEqual(PTE.mfields(spec["methods"]["bm"], "pet"), tmp + "/b/bm/adni_tau_pet_results/tps_0")
            by = {p["name"]: p for p in PTE.eval_parts(spec)}
            a = by["pet_ants"]["argv"]
            self.assertEqual(a[a.index("--processed-dir") + 1], tmp + "/data/processed/adni_tau_pet_mni_v2")
            self.assertEqual(a[a.index("--atlas") + 1], tmp + "/b/ants/adni_tau_pet_v2_results/d/atlas.nii.gz")
            self.assertEqual(a[a.index("--out") + 1], tmp + "/results/v2/eval/pet_ants")
            c = {p["name"]: p for p in PTE.consistency_parts(spec)}["ants"]
            self.assertEqual((c["proc_b"], c["fields_b"]), (tmp + "/data/processed/adni_tau_pet_mni_v2",
                                                            tmp + "/b/ants/adni_tau_pet_v2_results/d"))
            self.assertEqual(PTE.load_spec(tmp)["processed"]["pet"], tmp + "/data/processed/adni_tau_pet_mni_v2")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================ convention gate
def _cv(components="xyz", signs="+++", swap=False, ncc=None):
    d = {"components": components, "signs": signs, "units": "mm", "swap_roles": swap}
    if ncc is not None:
        d["ncc"] = ncc
    return d


class TestGateAccepts(unittest.TestCase):
    """The t1_brainmorph case (job 10772629): best xyz +++ mm NCC 1.0000, runner-up its twin xyz --- swap 0.9998."""
    EXP = _cv()

    def rec(self, ranking, unambiguous=False, identity=0.8902, best=None):
        return {"identity_ncc": identity, "ranking": ranking, "best": best or _conv_key(ranking[0]),
                "unambiguous": unambiguous}

    def test_twin_accepted(self):
        r = self.rec([_cv(ncc=1.0), _cv(signs="---", swap=True, ncc=0.9998), _cv("xzy", "-++", True, 0.9241)])
        ok, why = PTE.gate_accepts(r, self.EXP)
        self.assertTrue(ok, why)
        self.assertIn("twin", why)

    def test_unambiguous_still_accepted(self):
        r = self.rec([_cv(ncc=0.99), _cv(signs="--+", ncc=0.9)], unambiguous=True)
        self.assertTrue(PTE.gate_accepts(r, self.EXP)[0])

    def test_rejections(self):
        twin = _cv(signs="---", swap=True, ncc=0.9998)
        cases = {
            "runner-up not the twin": [_cv(ncc=1.0), _cv(signs="--+", swap=True, ncc=0.9998)],
            "twin without the role swap": [_cv(ncc=1.0), _cv(signs="---", swap=False, ncc=0.9998)],
            "other components": [_cv(ncc=1.0), _cv("yxz", "---", True, 0.9998)],
            "best below 0.999": [_cv(ncc=0.998), twin],
            "best is the twin": [_cv(signs="---", swap=True, ncc=1.0), _cv(ncc=0.9998)],
        }
        for name, rk in cases.items():
            self.assertFalse(PTE.gate_accepts(self.rec(rk), self.EXP)[0], name)
        self.assertFalse(PTE.gate_accepts(self.rec([_cv(ncc=0.9995), twin], identity=0.999), self.EXP)[0],
                         "best not above identity")
        self.assertFalse(PTE.gate_accepts(None, self.EXP)[0])
        self.assertFalse(PTE.gate_accepts(self.rec([_cv(ncc=1.0)]), self.EXP)[0], "ranking too short")

    def test_gate_reuses_twin_record_and_drops_failing_one(self):
        tmp = tempfile.mkdtemp(prefix="pte_gate_")
        try:
            out = os.path.join(tmp, "convention.json")
            g = {"key": "t1_bm", "conv": dict(self.EXP), "out": out, "argv": ["check-convention", "--bogus"]}
            with open(out, "w") as f:
                json.dump(self.rec([_cv(ncc=1.0), _cv(signs="---", swap=True, ncc=0.9998)]), f)
            rc, txt, _ = quiet(lambda: 0 if PTE._gate(g, False) else 1)
            self.assertEqual(rc, 0)
            self.assertIn("passed earlier", txt)
            # a failing record is removed before the re-check; a re-check that crashes (bad argv) fails the gate
            with open(out, "w") as f:
                json.dump(self.rec([_cv(ncc=1.0), _cv(signs="--+", ncc=0.9998)]), f)
            rc, txt, _ = quiet(lambda: 0 if PTE._gate(g, False) else 1)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL", txt)
            self.assertFalse(os.path.exists(out))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _conv_key(d):
    return {k: d.get(k) for k in ("components", "signs", "units", "swap_roles")}


# ============================================================================ subset
class TestSubset(unittest.TestCase):

    def test_subset(self):
        tmp = tempfile.mkdtemp(prefix="pte_subset_")
        try:
            pids = ["a%02d" % k for k in range(7)]
            write_dataset(os.path.join(tmp, "proc_t1"), pids + ["t1only"], "T1w", (0.8, 0.5), 0)
            write_dataset(os.path.join(tmp, "proc_pet"), pids, "PET", (0.4, 0.7), 1)
            os.makedirs(os.path.join(tmp, "proc_pet", "_qc"))
            sp = os.path.join(tmp, "spec.json")
            with open(sp, "w") as f:
                json.dump(make_spec(), f)
            out = os.path.join(tmp, "s.txt")
            rc, o, err = quiet(PTE.main, ["subset", "--proj", tmp, "--spec", sp, "--n", "3", "--out", out])
            self.assertEqual(rc, 0, err)
            got = _read(out).split()
            want = sorted(np.random.RandomState(0).choice(sorted(pids), 3, replace=False).tolist())
            self.assertEqual(got, want)
            self.assertIn("7 patients in both datasets", o)
            rc, o, _ = quiet(PTE.main, ["subset", "--proj", tmp, "--spec", sp, "--n", "3", "--out", out])
            self.assertEqual(rc, 0)
            self.assertIn("unchanged", o)
            rc, _, err = quiet(PTE.main, ["subset", "--proj", tmp, "--spec", sp, "--n", "3", "--seed", "5", "--out", out])
            if sorted(np.random.RandomState(5).choice(sorted(pids), 3, replace=False).tolist()) != want:
                self.assertEqual(rc, 2)
                self.assertIn("different list", err)
            with open(out, "w") as f:
                f.write("a00\na01\na02\n" if want != ["a00", "a01", "a02"] else "a04\na05\na06\n")
            rc, _, err = quiet(PTE.main, ["subset", "--proj", tmp, "--spec", sp, "--n", "3", "--out", out])
            self.assertEqual(rc, 2)
            self.assertIn("ids differ", err)
            rc, _, _ = quiet(PTE.main, ["subset", "--proj", tmp, "--spec", sp, "--n", "8", "--out", out + "2"])
            self.assertEqual(rc, 2)
            rc, _, _ = quiet(PTE.main, ["subset", "--proj", tmp, "--spec", sp, "--n", "3", "--name", "n3"])
            self.assertEqual(rc, 0)
            self.assertEqual(_read(os.path.join(tmp, "subset_n3.txt")).split(), want)
            # no processed data yet (local dry run): a MISSING line and exit 1, no traceback
            empty = os.path.join(tmp, "empty")
            os.makedirs(empty)
            rc, _, err = quiet(PTE.main, ["subset", "--proj", empty, "--spec", sp, "--n", "3", "--dry-run"])
            self.assertEqual(rc, 1)
            self.assertIn("MISSING subset: need at least 2 subjects", err)
            self.assertNotIn("Traceback", err)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================ end-to-end on synthetic data
class TestStages(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tmp = tempfile.mkdtemp(prefix="pte_stages_")
        t1 = write_dataset(os.path.join(tmp, "proc_t1"), PIDS, "T1w", (0.8, 0.5), 0)
        pet = write_dataset(os.path.join(tmp, "proc_pet"), PIDS, "PET", (0.4, 0.7), 1)
        rng = np.random.RandomState(3)
        f_fake = [smooth_field(GRID, rng, 2.0 + 0.2 * k) for k in range(len(PIDS))]
        f_ours = [smooth_field(GRID, rng, 2.0) for _ in PIDS]
        f_ours_pet = [f + smooth_field(GRID, rng, 0.7) for f in f_ours]
        m = os.path.join(tmp, "methods")
        write_method(os.path.join(m, "fake_t1"), t1, f_fake)
        write_method(os.path.join(m, "fake_pet"), pet, f_fake)                 # identical fields
        write_method(os.path.join(m, "ours_t1"), t1, f_ours, ours=True)
        write_method(os.path.join(m, "ours_pet"), pet, f_ours_pet, ours=True)
        write_method(os.path.join(m, "bad_t1"), t1, f_fake, bad_moved=True)
        cls.fields = {"ours_t1": f_ours, "ours_pet": f_ours_pet}
        cls.masks = [lab > 0 for _, _, lab in t1]
        cls.sp = os.path.join(tmp, "spec.json")
        with open(cls.sp, "w") as f:
            json.dump(make_spec(), f)
        cls.base = ["--proj", tmp, "--spec", cls.sp]
        cls.rc_subset = quiet(PTE.main, ["subset"] + cls.base + ["--n", "3", "--name", "n3"])
        cls.rc_eval, cls.out_eval, cls.err_eval = quiet(PTE.main, ["eval"] + cls.base + ["--workers", "2"])
        cls.rc_cons, cls.out_cons, cls.err_cons = quiet(PTE.main, ["consistency"] + cls.base + ["--workers", "2"])
        cls.rc_loo, cls.out_loo, cls.err_loo = quiet(PTE.main, ["loo"] + cls.base)
        cls.rc_det, cls.out_det, cls.err_det = quiet(PTE.main, ["detail"] + cls.base + ["--only", "fake ours"])
        cls.rc_tab = quiet(PTE.main, ["table"] + cls.base)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def ev(self, name):
        return os.path.join(self.tmp, "eval", name)

    def test_eval_outputs_and_gate(self):
        self.assertEqual(self.rc_subset[0], 0, self.rc_subset[2])
        # the two 'bad' parts fail at the convention gate, everything else runs
        self.assertEqual(self.rc_eval, 2, self.out_eval[-3000:] + self.err_eval[-3000:])
        self.assertIn("gate t1_bad: FAIL", self.out_eval)
        self.assertIn("gate t1_fake: PASS", self.out_eval)
        for n in ("t1_bad", "t1_bad_t18"):
            self.assertIn("FAILED %s: convention gate t1_bad failed" % n, self.out_eval)
            self.assertFalse(os.path.exists(os.path.join(self.ev(n), "summary.json")))
        for n in ("t1_identity", "pet_identity_t18", "t1_fake", "pet_fake_t18", "t1_ours", "t1_ours_mean",
                  "pet_ours", "pet_ours_t18", "t1_identity_n3", "pet_identity_n3_t18"):
            self.assertTrue(os.path.isfile(os.path.join(self.ev(n), "summary.json")), n)
        conv = _json(os.path.join(self.ev("t1_fake"), "convention.json"))
        self.assertTrue(conv["unambiguous"])
        s = _json(os.path.join(self.ev("t1_ours"), "summary.json"))
        self.assertEqual((s["n_subjects"], s["n_pairs"]), (4, 12))
        self.assertTrue(s["atlas"].endswith("ours_t1/atlas.nii.gz"))
        self.assertIn("forward_lncc", s["subject_metrics"])
        self.assertEqual(s["convention"], {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False})
        t18 = _json(os.path.join(self.ev("pet_ours_t18"), "summary.json"))
        self.assertEqual((t18["n_pairs"], t18["n_labels"]), (6, 2))
        self.assertEqual(t18["atlas_seg"], "majority vote of the warped labels")
        tm = _json(os.path.join(self.ev("t1_ours_mean"), "summary.json"))
        self.assertEqual(tm["n_pairs"], 0)
        self.assertTrue(tm["atlas"].endswith("atlas_mean.nii.gz"))
        self.assertTrue(tm["atlas_seg"].endswith("atlas_seg_vote.nii.gz"))
        self.assertEqual(_json(os.path.join(self.ev("t1_identity_n3"), "summary.json"))["n_subjects"], 3)
        self.assertTrue(_json(os.path.join(self.ev("pet_identity"), "summary.json"))["identity"])

    def test_rerun_skipped_and_missing(self):
        marker = os.path.join(self.ev("t1_fake"), "summary.json")
        t = os.path.getmtime(marker)
        rc, out, _ = quiet(PTE.main, ["eval"] + self.base + ["--only", "t1_fake*,pet_identity"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("skipped"), 4)       # t1_fake, t1_fake_t18, pet_identity, pet_identity_t18
        self.assertEqual(os.path.getmtime(marker), t)
        sp = os.path.join(self.tmp, "spec_missing.json")
        with open(sp, "w") as f:
            json.dump(make_spec({"gone": {"fields": "{proj}/methods/gone_{mod}"}}), f)
        rc, out, _ = quiet(PTE.main, ["eval", "--proj", self.tmp, "--spec", sp, "--only", "gone"])
        self.assertEqual(rc, 4)
        self.assertEqual(out.count("MISSING"), 4)

    def test_consistency(self):
        self.assertEqual(self.rc_cons, 0, self.out_cons[-2000:] + self.err_cons[-2000:])
        self.assertIn("consistency identity: skipped (zero by construction)", self.out_cons)
        self.assertIn("consistency bad: skipped", self.out_cons)
        z = _json(os.path.join(self.tmp, "cons", "fake", "summary.json"))
        self.assertEqual((z["n_subjects"], z["n_pairs"]), (4, 12))
        self.assertEqual(z["metrics"]["diff_mean_mm"]["mean"], 0.0)
        self.assertEqual(z["metrics"]["diff_p95_mm"]["max"], 0.0)
        self.assertEqual(z["rel"], 0.0)
        s = _json(os.path.join(self.tmp, "cons", "ours", "summary.json"))
        rows = _csv(os.path.join(self.tmp, "cons", "ours", "per_pair.csv"))
        self.assertEqual(len(rows), 12)
        idx = {p: k for k, p in enumerate(PIDS)}
        ia, ib = [inverse_of(f) for f in self.fields["ours_t1"]], [inverse_of(f) for f in self.fields["ours_pet"]]
        for r in rows[:3]:
            i, j = idx[r["moving"]], idx[r["fixed"]]
            vox = np.argwhere(self.masks[j])
            d = np.empty(len(vox))
            da = np.empty(len(vox))
            for k, x in enumerate(vox):
                ua = ref_compose(ia[j], self.fields["ours_t1"][i], x)
                ub = ref_compose(ib[j], self.fields["ours_pet"][i], x)
                d[k], da[k] = np.linalg.norm(ub - ua), np.linalg.norm(ua)
            self.assertLess(abs(float(r["diff_mean_mm"]) - d.mean()), 1e-5)
            self.assertLess(abs(float(r["diff_p95_mm"]) - np.percentile(d, 95)), 1e-5)
            self.assertLess(abs(float(r["diff_median_mm"]) - np.median(d)), 1e-5)
            self.assertLess(abs(float(r["disp_a_mean_mm"]) - da.mean()), 1e-5)
        dm = np.mean([float(r["diff_mean_mm"]) for r in rows])
        self.assertGreater(dm, 0.05)
        self.assertAlmostEqual(s["rel"], dm / np.mean([float(r["disp_a_mean_mm"]) for r in rows]), places=6)
        ps = _csv(os.path.join(self.tmp, "cons", "ours", "per_subject.csv"))
        self.assertEqual([(r["subject"], r["n_pairs"]) for r in ps], [(p, "3") for p in PIDS])
        out = os.path.join(self.tmp, "cons_k5")
        res = quiet(PTE.consistency, os.path.join(self.tmp, "proc_t1"), os.path.join(self.tmp, "methods", "ours_t1"),
                    "xyz +++ mm", os.path.join(self.tmp, "proc_pet"), os.path.join(self.tmp, "methods", "ours_pet"),
                    F.Convention("xyz", "+++", "mm"), "synthseg", None, "5", 0, 1, out)[0]
        self.assertEqual((res["n_pairs"], res["pairs"]), (5, "5"))
        sel = {(r["moving"], r["fixed"]) for r in _csv(os.path.join(out, "per_pair.csv"))}
        from evaluation.evaluate import select_pairs
        self.assertEqual(sel, {(PIDS[i], PIDS[j]) for i, j in select_pairs(4, "5", 0)})
        rc, out_, _ = quiet(PTE.main, ["consistency"] + self.base + ["--only", "fake"])
        self.assertEqual(rc, 0)
        self.assertIn("done", out_)

    def test_loo_and_detail(self):
        self.assertEqual(self.rc_loo, 0, self.out_loo[-2000:] + self.err_loo[-2000:])
        for mod in ("t1", "pet"):
            s = _json(os.path.join(self.tmp, "loo", "adni_%s_ours" % mod, "summary.json"))
            self.assertEqual((s["n_evaluated"], s["head"]), (4, False))
        self.assertEqual(self.rc_det, 0, self.out_det[-2000:] + self.err_det[-2000:])
        d = _json(os.path.join(self.tmp, "detail", "t1_ours", "summary.json"))
        self.assertEqual(sorted(d["atlases"]), ["jacw", "mean"])
        self.assertIn("p90_p10", d["atlases"]["jacw"]["contrast"])
        b = _json(os.path.join(self.tmp, "detail", "pet_fake", "summary.json"))
        self.assertEqual(list(b["atlases"]), ["fake"])
        rc, out, _ = quiet(PTE.main, ["detail"] + self.base + ["--only", "bad", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("RUN detail t1_bad: python scripts/template_detail.py", out)

    def test_table(self):
        self.assertEqual(self.rc_tab[0], 0, self.rc_tab[2])
        t = _json(os.path.join(self.tmp, "out", "table.json"))
        b = t["blocks"]
        s1 = _json(os.path.join(self.ev("t1_fake"), "summary.json"))
        s2 = _json(os.path.join(self.ev("pet_fake"), "summary.json"))
        x1, x2 = s1["subject_metrics"]["template_dice"]["mean"], s2["subject_metrics"]["template_dice"]["mean"]
        self.assertAlmostEqual(b["t1"]["fake"]["template_dice"], x1)
        self.assertAlmostEqual(b["drop"]["fake"]["template_dice"], x2 - x1)
        self.assertAlmostEqual(b["drop"]["fake"]["tdice_drop_mean"], x2 - x1, places=6)
        self.assertEqual(b["drop"]["fake"]["tdice_drop_n"], 4)
        self.assertEqual(b["drop"]["fake"]["cons_mean_mm"], 0.0)
        self.assertAlmostEqual(b["t1"]["fake"]["pair_dice_t18"],
                               _json(os.path.join(self.ev("t1_fake_t18"), "summary.json"))["pair_metrics"]["pair_dice"]["mean"])
        self.assertIsNotNone(b["t1"]["ours"]["loo_fwd_lncc_jacw"])
        self.assertIsNone(b["t1"]["ours"]["loo_fwd_lncc_learned"])
        self.assertIsNotNone(b["pet"]["ours"]["sharp_cortex_norm_p9010"])
        self.assertIn("ours/mean", b["t1"])
        self.assertIsNone(b["t1"]["ours/mean"]["pair_dice"])
        self.assertIsNotNone(b["t1"]["ours/mean"]["template_dice"])
        self.assertIsNone(b["pet"]["bad"]["template_dice"])                      # t1 only
        self.assertIsNone(b["t1"]["identity"]["sharp_cortex"])
        md = _read(os.path.join(self.tmp, "out", "table.md"))
        self.assertIn("n/a", md)
        self.assertIn("## PET - T1", md)
        rows = _csv(os.path.join(self.tmp, "out", "table.csv"))
        self.assertEqual({r["block"] for r in rows}, {"t1", "pet", "drop"})

    @unittest.skipIf(not HAVE_MPL, "matplotlib not available")
    def test_figure(self):
        out = os.path.join(self.tmp, "figout")
        rc, o, err = quiet(PTE.main, ["figure"] + self.base + ["--out", out, "--stage-only"])
        self.assertEqual(rc, 0, err)
        src = os.path.join(out, "fig_src", "pet")
        self.assertEqual(sorted(os.listdir(os.path.join(src, "inputs"))), ["%s.nii.gz" % p for p in PIDS])
        self.assertEqual(os.path.realpath(os.path.join(src, "inputs", "p01.nii.gz")),
                         os.path.realpath(os.path.join(self.tmp, "proc_pet", "p01_PET", "image.nii.gz")))
        for k, f in (("pet_fake", "fake_pet/atlas.nii.gz"), ("pet_ours_mean", "ours_pet/atlas_mean.nii.gz"),
                     ("pet_ours_jacw", "ours_pet/atlas_jacw.nii.gz"), ("t1_ours_jacw", "ours_t1/atlas_jacw.nii.gz")):
            self.assertEqual(os.path.realpath(os.path.join(src, k, "atlas.nii.gz")),
                             os.path.realpath(os.path.join(self.tmp, "methods", f)), k)
        self.assertEqual(os.path.realpath(os.path.join(src, "pet_ours_mean", "atlas_seg.nii.gz")),
                         os.path.realpath(os.path.join(self.tmp, "methods", "ours_pet", "atlas_seg_vote.nii.gz")))
        sp = os.path.join(self.tmp, "spec_fig.json")
        spec = make_spec()
        spec["figure_columns"] = ["fake", "ours:mean", "gone"]
        spec["methods"]["gone"] = {"fields": "{proj}/methods/gone_{mod}"}
        with open(sp, "w") as f:
            json.dump(spec, f)
        rc, o, err = quiet(PTE.main, ["figure", "--proj", self.tmp, "--spec", sp, "--out", out,
                                      "--figure-arg=--zoom=none", "--figure-arg=--y-mm=12", "--figure-arg=--z-mm=11",
                                      "--figure-arg=--upsample=1", "--figure-arg=--dpi=40"])
        self.assertIn("SKIP column pet_gone", o)
        self.assertEqual(rc, 0, o + err)
        self.assertTrue(os.path.isfile(os.path.join(out, "fig_pet_atlas.png")))
        rc, o, _ = quiet(PTE.main, ["figure"] + self.base + ["--out", out, "--dry-run", "--modality", "t1"])
        self.assertEqual(rc, 0)
        self.assertIn("--column 't1_ours_jacw=T1 Ours Jac.-w.'", o)
        self.assertIn("--methods affine_mean,t1_fake,t1_ours_mean,t1_ours_jacw ", o)


# ============================================================================ table with missing inputs
class TestTableMissing(unittest.TestCase):

    def test_missing_and_paired_drop(self):
        tmp = tempfile.mkdtemp(prefix="pte_table_")
        try:
            sp = os.path.join(tmp, "spec.json")
            with open(sp, "w") as f:
                json.dump(make_spec(), f)
            for mod, base in (("t1", 0.70), ("pet", 0.65)):
                d = os.path.join(tmp, "eval", "%s_fake" % mod)
                os.makedirs(d)
                with open(os.path.join(d, "summary.json"), "w") as f:
                    json.dump({"subject_metrics": {"template_dice": {"mean": base, "n": 5},
                                                   "forward_lncc": {"n": 0}},
                               "pair_metrics": {"pair_dice": {"mean": base - 0.1, "n": 20}}}, f)
                with open(os.path.join(d, "per_subject.csv"), "w") as f:
                    f.write("subject,template_dice\n")
                    for k in range(5):
                        f.write("s%d,%r\n" % (k, base + 0.01 * k + (0.003 * k * k if mod == "pet" else 0)))
            rc, out, err = quiet(PTE.main, ["table", "--proj", tmp, "--spec", sp])
            self.assertEqual(rc, 0, err)
            b = _json(os.path.join(tmp, "out", "table.json"))["blocks"]
            self.assertAlmostEqual(b["drop"]["fake"]["template_dice"], -0.05)
            self.assertAlmostEqual(b["drop"]["fake"]["pair_dice"], -0.05)
            self.assertIsNone(b["t1"]["fake"]["forward_lncc"])                    # n 0 -> n/a
            d = np.array([-0.05 + 0.003 * k * k for k in range(5)])
            self.assertAlmostEqual(b["drop"]["fake"]["tdice_drop_mean"], d.mean())
            self.assertAlmostEqual(b["drop"]["fake"]["tdice_drop_sd"], d.std(ddof=1))
            from scipy import stats
            self.assertAlmostEqual(b["drop"]["fake"]["tdice_drop_p"], float(stats.wilcoxon(d)[1]))
            self.assertIsNone(b["drop"]["ours"]["tdice_drop_mean"])
            self.assertIsNone(b["drop"]["fake"]["cons_mean_mm"])
            rows = {(r["block"], r["row"]): r for r in _csv(os.path.join(tmp, "out", "table.csv"))}
            self.assertEqual(rows[("t1", "ours")]["template_dice"], "n/a")
            self.assertEqual(rows[("t1", "fake")]["template_dice"], "0.7")
            self.assertIn("| fake |", _read(os.path.join(tmp, "out", "table.md")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================ figure_atlas --column
class TestFigureColumns(unittest.TestCase):

    def test_parse_columns(self):
        self.assertEqual(FA.parse_columns([]), [])
        self.assertEqual(FA.parse_columns(["pet_ants=PET ANTs SyN", "t1_x=T1 x=evaldir"]),
                         [("pet_ants", "PET ANTs SyN", "pet_ants"), ("t1_x", "T1 x", "evaldir")])
        for bad in (["nokey"], ["=Title"], ["k="], ["k=T="], ["ours=Mine"], ["ours_v2=x"], ["a b=T"],
                    ["k=T", "k=U"]):
            with self.assertRaises(ValueError, msg=str(bad)):
                FA.parse_columns(bad)
        self.assertEqual([FA.is_bold(m[0]) for m in FA.METHODS + FA.EXTRA_METHODS],
                         [m[0].startswith("ours") for m in FA.METHODS + FA.EXTRA_METHODS])
        self.assertTrue(FA.is_bold("pet_ours_synthv2_learned"))
        self.assertFalse(FA.is_bold("pet_ants"))

    def test_main_rejects_bad_column(self):
        with self.assertRaises(SystemExit) as cm:
            quiet(FA.main, ["--src", "/nonexistent", "--column", "ants=X", "--out", "/nonexistent/x.png"])
        self.assertIn("collides", str(cm.exception.code))


# ============================================================================ slurm script
STUB_SING = '''#!/bin/sh
while [ $# -gt 0 ] && [ "$1" != "bash" ]; do shift; done
exec "$@"
'''
SCRIPT_ENV = ("STAGE", "ONLY", "SPEC", "PAIRS", "MODALITY", "WORKERS", "BGR_DRY_RUN", "SLURM_CPUS_PER_TASK",
              "SLURM_JOB_ID", "PROJ", "REPO", "SIF")


def _exe(path, body):
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, 0o755)


class TestSlurmScript(unittest.TestCase):

    def test_header(self):
        text = _read(SH)
        self.assertNotIn("\r", text)
        self.assertTrue(all(ord(c) < 128 for c in text))
        self.assertNotIn("entre", text.lower())
        for line in ("#SBATCH --job-name=bgr-pet-eval", "#SBATCH -A qtim", "#SBATCH -p basic", "#SBATCH -N 1",
                     "#SBATCH --ntasks-per-node=1", "#SBATCH --cpus-per-task=12", "#SBATCH --mem=160G",
                     "#SBATCH --time=24:00:00", "#SBATCH --output=%s/%%x-%%j.out" % LOGS,
                     "#SBATCH --error=%s/%%x-%%j.err" % LOGS):
            self.assertIn(line + "\n", text)
        self.assertNotIn("--gpus", text)
        self.assertNotIn("--nv", text)
        self.assertIn("DO NOT submit without Jay's approval", text)
        self.assertNotRegex(text, r"(?m)^\s*sbatch ")
        self.assertIn("/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif", text)
        i = text.index("singularity exec")
        self.assertIn("</dev/null", text[i:i + 250])
        for s in ("40,602", "~3.5 h per method", "~34 GB", "OMP_NUM_THREADS=1"):
            self.assertIn(s, text)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        r = subprocess.run([BASH, "-n", SH], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_stub_runs(self):
        tmp = tempfile.mkdtemp(prefix="pte_sh_")
        try:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            _exe(os.path.join(bindir, "singularity"), STUB_SING)
            _exe(os.path.join(bindir, "python"), "#!/bin/sh\nexec %s \"$@\"\n" % sys.executable)
            env = {k: v for k, v in os.environ.items() if k not in SCRIPT_ENV}
            env.update(PATH=bindir + os.pathsep + os.environ.get("PATH", ""), PROJ=tmp, REPO=REPO,
                       SIF=os.path.join(tmp, "x.sif"))

            def run(**extra):
                e = dict(env)
                e.update(extra)
                return subprocess.run([BASH, SH], env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      universal_newlines=True, stdin=subprocess.DEVNULL)

            r = run(BGR_DRY_RUN="1", STAGE="eval")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            lines = r.stdout.splitlines()
            runs = [ln for ln in lines if ln.startswith("RUN ")]
            parts = PTE.eval_parts(PTE.load_spec(tmp), 12)
            self.assertEqual(len(runs), len(parts))
            self.assertEqual(len(runs), 34)
            self.assertEqual([ln.split(":", 1)[0][4:] for ln in runs], [p["name"] for p in parts])
            self.assertEqual(len([ln for ln in lines if ln.startswith("GATE ")]), 11)
            self.assertIn("--workers 12", runs[0])
            self.assertIn("--processed-dir %s/data/processed/adni_tau_t1_mni" % tmp, runs[0])
            self.assertFalse(os.path.exists(os.path.join(tmp, "results")))
            r = run(BGR_DRY_RUN="1", STAGE="consistency", ONLY="ants", PAIRS="5", WORKERS="3")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            self.assertEqual(len(runs), 1)
            self.assertTrue(runs[0].startswith("RUN consistency ants: pairs 5 seed 0"), runs[0])
            r = run(BGR_DRY_RUN="1", STAGE="parts")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("figure_pet", r.stdout)
            r = run(BGR_DRY_RUN="1", STAGE="figure", MODALITY="t1")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("RUN figure t1:", r.stdout)
            for bad in ({}, {"STAGE": "bogus"}, {"STAGE": "eval", "WORKERS": "x"}):
                r = run(**bad)
                self.assertEqual(r.returncode, 2, (bad, r.stdout, r.stderr))
                self.assertIn("ERROR", r.stderr)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
