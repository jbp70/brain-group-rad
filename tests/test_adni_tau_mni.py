"""TF-free tests of the ADNI tau MNI-affine preprocessing (scripts/adni_tau_mni.py,
preprocessing/config_adni_tau_t1_mni.yaml, slurm/adni_tau_mni.sh). No ANTs: the register / apply / residual
functions are replaced by exact numpy stand-ins (fake_register / fake_apply / fake_residual of the script).

Run alone: python -m unittest tests.test_adni_tau_mni -v
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "adni_tau_mni.py")
SLURM = os.path.join(REPO, "slurm", "adni_tau_mni.sh")
CONFIG = os.path.join(REPO, "preprocessing", "config_adni_tau_t1_mni.yaml")
CONFIG_LUMIR = os.path.join(REPO, "preprocessing", "config_lumir_ants.yaml")
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
BASH = shutil.which("bash")
try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


def load_script():
    spec = importlib.util.spec_from_file_location("adni_tau_mni_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load_script()
from preprocessing.manifest import read_manifest  # noqa: E402
from preprocessing.nifti import load_data, save_like  # noqa: E402


def quiet(fn, *a, **kw):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(*a, **kw)
    return rc, out.getvalue(), err.getvalue()


def _json(path):
    with open(path) as f:
        return json.load(f)


class TestSelftestChecks(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="adni_mni_t_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_composition_exact(self):
        self.assertLess(M.check_composition(self.tmp), 1e-4)

    def test_labels_exact_shift(self):
        self.assertTrue(M.check_labels_shift(self.tmp))

    def test_itk_roundtrip(self):
        self.assertLess(M.check_itk_roundtrip(self.tmp), 1e-9)

    def test_selftest_command(self):
        rc, out, _ = quiet(M.main, ["selftest"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("PASS"), 5)

    def test_realistic_petproc_legacy_check_fails_new_passes(self):
        """PETproc is masked + clipped like the real pipeline: the QC_VERSION 1 construction flags it (as on real
        data), the end-to-end check of identical inputs does not."""
        new, old = M.check_qc_realistic(self.tmp)
        self.assertGreaterEqual(new, M.FLAG_E2E_NCC)
        self.assertGreater(new, 1.0 - 1e-6)
        self.assertLess(old, M.LEGACY_FLAG_NCC)

    def test_synthetic_petproc_is_masked_and_clipped(self):
        s = M.build_synthetic(self.tmp)
        petp, _ = load_data(os.path.join(s["pet_processed"], s["pid"] + "_bl_PET", "image.nii.gz"), np.float32)
        native, _ = load_data(s["native_path"], np.float32)
        self.assertEqual(float(petp.min()), 0.0)
        self.assertEqual(float(petp.max()), 1.0)
        self.assertGreater(float((petp == 1.0).mean()), 0.0)            # clipped at p99.5
        self.assertGreater(float((petp == 0.0).mean()), 0.5)            # masked
        self.assertGreater(float(native.max()), 5.0)                    # hot extracerebral signal in the native PET


class TestT1Manifest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="adni_mni_m_")
        self.root = os.path.join(self.tmp, "adni_tau_t1")
        for pid, status, labels in (("002_S_4229", "completed", True), ("003_S_0001", "completed", True),
                                    ("003_S_0002", "failed", True), ("003_S_0003", "completed", False),
                                    ("003_S_0004", "completed", True)):
            d = os.path.join(self.root, pid + "_T1w")
            os.makedirs(d)
            open(os.path.join(d, "image.nii.gz"), "w").close()
            if labels:
                open(os.path.join(d, "labels_synthseg.nii.gz"), "w").close()
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump({"status": status, "row": {"subject": pid}}, f)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rows(self):
        out = os.path.join(self.tmp, "m.csv")
        rc, text, _ = quiet(M.main, ["t1-manifest", "--t1-processed", self.root, "--out", out])
        self.assertEqual(rc, 0)
        rows = read_manifest(out)
        self.assertEqual([r.subject for r in rows], ["003_S_0001", "003_S_0004"])
        r = rows[0]
        self.assertEqual((r.dataset, r.contrast, r.skull_stripped, r.in_template_space, r.bias_corrected),
                         ("adni_tau_t1_mni", "T1w", True, False, True))
        self.assertEqual(r.image_path, os.path.abspath(os.path.join(self.root, "003_S_0001_T1w", "image.nii.gz")))
        self.assertEqual(dict(r.label_paths), {})
        self.assertIn("2 rows", text)
        self.assertIn("1 excluded (002_S_4229)", text)
        self.assertIn("2 skipped", text)
        self.assertIn("003_S_0002: status failed", text)
        self.assertIn("003_S_0003: missing labels_synthseg.nii.gz", text)

    def test_exclude_override(self):
        out = os.path.join(self.tmp, "m.csv")
        quiet(M.main, ["t1-manifest", "--t1-processed", self.root, "--out", out, "--exclude", "003_S_0001,003_S_0004"])
        self.assertEqual([r.subject for r in read_manifest(out)], ["002_S_4229"])


class _Layout(unittest.TestCase):
    PIDS = ("001_S_0001", "001_S_0002")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="adni_mni_l_")
        self.s = {pid: M.build_synthetic(self.tmp, pid) for pid in self.PIDS}
        s0 = self.s[self.PIDS[0]]
        self.t1p, self.t1m, self.petp = s0["t1_processed"], s0["t1_mni"], s0["pet_processed"]
        self.out = os.path.join(self.tmp, "pet_mni")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def finish(self, *extra):
        return quiet(M.main, ["t1-finish", "--t1-processed", self.t1p, "--t1-mni", self.t1m] + list(extra))


class TestT1Finish(_Layout):

    def test_outputs_and_rerun(self):
        rc, out, err = self.finish()
        self.assertEqual(rc, 0, out + err)
        from preprocessing.luts import LUTS, apply_lut
        for pid in self.PIDS:
            d = os.path.join(self.t1m, pid + "_T1w")
            lab, img = load_data(os.path.join(d, "labels_synthseg.nii.gz"), np.int32)
            t18, img18 = load_data(os.path.join(d, "labels_train18.nii.gz"), np.int32)
            self.assertEqual(img18.get_data_dtype(), np.uint8)
            self.assertTrue(np.array_equal(t18, apply_lut(lab, LUTS["train18"], "uint8")))
            self.assertEqual(set(np.unique(t18)), {0, 1, 2, 3})
            rec = _json(os.path.join(d, "mni_check.json"))
            self.assertGreater(rec["mat_check_ncc"], 0.999)
            self.assertEqual(rec["n_labels"], 4)
            self.assertTrue(np.allclose(rec["A"], self.s[pid]["A_T1"]))
            self.assertEqual(_json(os.path.join(d, "meta.json")), {"status": "completed", "row": {"subject": pid}})
        rc, out, _ = self.finish()
        self.assertEqual(rc, 0)
        self.assertIn("0 written, 2 existing kept", out)
        rc, out, _ = self.finish("--overwrite", "--patients", self.PIDS[1])
        self.assertIn("1 written, 0 existing kept", out)

    def test_exact_shift(self):
        self.assertTrue(M.check_labels_shift(os.path.join(self.tmp, "x")))

    def test_mat_check_fails(self):
        pid = self.PIDS[1]
        p = os.path.join(self.t1m, pid + "_T1w", "image.nii.gz")
        d, img = load_data(p, np.float32)
        save_like(np.random.RandomState(1).rand(*d.shape) + 0.1, img.affine, p, np.float32)
        rc, out, _ = self.finish()
        self.assertEqual(rc, 1)
        self.assertIn("mat check FAILED %s" % pid, out)
        self.assertNotIn("mat check FAILED %s" % self.PIDS[0], out)

    def test_incomplete_pipeline_skipped(self):
        with open(os.path.join(self.t1m, self.PIDS[0] + "_T1w", "meta.json"), "w") as f:
            json.dump({"status": "partial"}, f)
        rc, out, _ = self.finish()
        self.assertEqual(rc, 0)
        self.assertIn("%s: pipeline meta.json not completed" % self.PIDS[0], out)
        self.assertFalse(os.path.exists(os.path.join(self.t1m, self.PIDS[0] + "_T1w", "mni_check.json")))


class TestPet(_Layout):

    def setUp(self):
        super().setUp()
        self.finish()
        self.calls = []

        def register(fixed, moving, prefix, threads, ants_bin):
            pid = os.path.basename(os.path.dirname(fixed))[:-len("_T1w")]
            self.calls.append(pid)
            return M.fake_register(self.s[pid]["R"])(fixed, moving, prefix, threads, ants_bin)

        self._orig = (M.register_rigid, M.ants_apply, M.register_residual)
        M.register_rigid, M.ants_apply, M.register_residual = register, M.fake_apply, M.fake_residual()

    def tearDown(self):
        M.register_rigid, M.ants_apply, M.register_residual = self._orig
        super().tearDown()

    def qc_of(self, pid):
        return _json(os.path.join(self.out, pid + "_PET", "qc.json"))

    def structured_native(self, pid, seed=0):
        """Replace the linear-field native PET by a smooth random image (a linear field is NCC-invariant to
        shifts, so geometric errors only show on structured content)."""
        from scipy import ndimage
        p = self.s[pid]["native_path"]
        d, img = load_data(p, np.float32)
        r = ndimage.gaussian_filter(np.random.RandomState(seed).rand(*d.shape), 1.0) * 10.0 + 1.0
        save_like(r, img.affine, p, np.float32)

    def pet(self, *extra):
        return quiet(M.main, ["pet", "--pet-processed", self.petp, "--t1-processed", self.t1p, "--t1-mni", self.t1m,
                              "--out-dir", self.out, "--ants-bin", ""] + list(extra))

    def test_end_to_end(self):
        rc, out, err = self.pet()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.calls, list(self.PIDS))
        for pid in self.PIDS:
            d = os.path.join(self.out, pid + "_PET")
            for f in ("image.nii.gz", "labels_synthseg.nii.gz", "labels_train18.nii.gz", "qc.json", "meta.json",
                      "pet_to_t1_0GenericAffine.mat"):
                self.assertTrue(os.path.isfile(os.path.join(d, f)), f)
            t1m = os.path.join(self.t1m, pid + "_T1w")
            for f in ("labels_synthseg.nii.gz", "labels_train18.nii.gz"):
                with open(os.path.join(d, f), "rb") as a, open(os.path.join(t1m, f), "rb") as b:
                    self.assertEqual(a.read(), b.read())
            y, img = load_data(os.path.join(d, "image.nii.gz"), np.float32)
            _, ref = load_data(os.path.join(t1m, "image.nii.gz"), np.float32)
            self.assertTrue(np.allclose(img.affine, ref.affine))
            lab, _ = load_data(os.path.join(d, "labels_synthseg.nii.gz"), np.int32)
            self.assertEqual(float(y[lab == 0].max()), 0.0)
            self.assertLessEqual(float(y.max()), 1.0)
            meta = _json(os.path.join(d, "meta.json"))
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(meta["row"]["dataset"], "adni_tau_pet_mni")
            self.assertEqual(meta["row"]["subject"], pid)
            s = self.s[pid]
            want = np.linalg.inv(s["C_pet"]) @ s["R"] @ s["A_T1"]
            self.assertTrue(np.allclose(meta["matrices"]["M"], want, atol=1e-6))
            # the image is exactly one resampling of the native PET with M, normalised in the label mask
            native, nimg = load_data(s["native_path"], np.float32)
            res, _, _ = M.resample_native(native, nimg.affine, want, y.shape, img.affine)
            y_want, _ = M.normalize_intensity(res, lab > 0, 99.5, None)
            self.assertTrue(np.array_equal(y, y_want))
            qc = _json(os.path.join(d, "qc.json"))
            self.assertEqual((qc["qc_version"], qc["mode"]), (M.QC_VERSION, "pet"))
            self.assertNotIn("ants_vs_ours_ncc", qc)
            self.assertGreaterEqual(qc["ants_e2e_ncc"], M.FLAG_E2E_NCC)
            self.assertEqual(qc["ants_e2e_voxels"], int((lab > 0).sum()))
            self.assertEqual((qc["residual_mean_mm"], qc["residual_max_mm"], qc["residual_rotation_deg"]),
                             (0.0, 0.0, 0.0))
            self.assertTrue(np.allclose(qc["residual_matrix"], np.eye(4)))
            self.assertIsNone(qc["image_recompute_max_abs"])
            self.assertAlmostEqual(qc["rotation_deg"], 4.0, places=4)
            self.assertEqual(qc["fov_lost_frac"], 0.0)
            self.assertGreater(qc["frac_inside"], 0.0)
            self.assertLessEqual(qc["frac_inside"], 1.0)
            steps = {st["step"]: st for st in meta["steps"]}
            self.assertEqual(steps["ants_check"]["ants_e2e_ncc"], qc["ants_e2e_ncc"])
            self.assertEqual(steps["ants_check"]["qc_version"], M.QC_VERSION)

    def test_rerun_skipped_and_overwrite(self):
        self.pet()
        self.calls[:] = []
        rc, out, _ = self.pet()
        self.assertEqual((rc, self.calls), (0, []))
        self.assertIn("2 already completed", out)
        rc, out, _ = self.pet("--overwrite", "--patients", self.PIDS[0])
        self.assertEqual((rc, self.calls), (0, [self.PIDS[0]]))
        self.calls[:] = []
        self.pet("--overwrite", "--start", "1", "--end", "2")
        self.assertEqual(self.calls, [self.PIDS[1]])

    def test_failure_counted(self):
        bad = self.PIDS[0]
        p = os.path.join(self.petp, bad + "_bl_PET", "meta.json")
        m = _json(p)
        m["registration"]["perturbation"] = {"params": {}}
        with open(p, "w") as f:
            json.dump(m, f)
        rc, out, _ = self.pet()
        self.assertEqual(rc, 1)
        self.assertIn("1 failed (%s)" % bad, out)
        self.assertEqual(_json(os.path.join(self.out, bad + "_PET", "meta.json"))["status"], "failed")
        self.assertEqual(_json(os.path.join(self.out, self.PIDS[1] + "_PET", "meta.json"))["status"], "completed")
        # the failed patient is redone on the next run without --overwrite
        self.calls[:] = []
        self.pet()
        self.assertEqual(self.calls, [bad])

    def test_no_ants_check(self):
        rc, _, _ = self.pet("--no-ants-check")
        self.assertEqual(rc, 0)
        qc = self.qc_of(self.PIDS[0])
        for k in ("ants_e2e_ncc", "ants_e2e_voxels", "residual_mean_mm", "residual_max_mm", "residual_matrix"):
            self.assertIsNone(qc[k], k)
        self.assertEqual(qc["qc_version"], M.QC_VERSION)

    def test_e2e_inputs_and_transform_list(self):
        """apply gets a copy of the native PET (same array + affine) and -t A_T1, R, inv(C_pet) in that order."""
        seen = []

        def apply(inp, ref, transforms, out, threads, ants_bin):
            seen.append((inp, ref, list(transforms), M.compose_transforms(transforms),
                         M.C.read_itk_affine(transforms[0])))
            d, img = load_data(inp, np.float32)
            nat, nimg = load_data(self.s[self.PIDS[0]]["native_path"], np.float32)
            self.assertTrue(np.array_equal(d, nat))
            self.assertTrue(np.allclose(img.affine, nimg.affine))
            M.fake_apply(inp, ref, transforms, out, threads, ants_bin)

        M.ants_apply = apply
        rc, out, err = self.pet("--patients", self.PIDS[0])
        self.assertEqual(rc, 0, out + err)
        (inp, ref, ts, T, first), = seen
        s = self.s[self.PIDS[0]]
        self.assertEqual(ref, os.path.join(self.t1m, self.PIDS[0] + "_T1w", "image.nii.gz"))
        self.assertEqual([os.path.basename(t) for t in ts],
                         ["affine_to_template.mat", "pet_to_t1_0GenericAffine.mat", "cinv.mat"])
        self.assertEqual(ts[0], os.path.join(self.t1m, self.PIDS[0] + "_T1w", "affine_to_template.mat"))
        self.assertEqual(ts[1], os.path.join(self.out, self.PIDS[0] + "_PET", "pet_to_t1_0GenericAffine.mat"))
        self.assertTrue(np.allclose(first, s["A_T1"]))
        self.assertTrue(np.allclose(T, M.pull_map(s["C_pet"], s["R"], s["A_T1"]), atol=1e-9))

    def test_e2e_detects_wrong_convention(self):
        """An apply that reads every .mat with the opposite direction (moving -> fixed) is flagged."""
        pid = self.PIDS[0]
        self.structured_native(pid)

        def wrong(inp, ref, transforms, out, threads, ants_bin):
            T = np.eye(4)
            for t in transforms:
                T = np.linalg.inv(M.C.read_itk_affine(t)) @ T
            d, img = load_data(inp, np.float32)
            _, rimg = load_data(ref, np.float32)
            save_like(M.resample_world(d, np.linalg.inv(T) @ img.affine, rimg.shape[:3], rimg.affine, 1),
                      rimg.affine, out, np.float32)

        rc, _, _ = self.pet("--patients", pid)
        self.assertEqual(rc, 0)
        good = self.qc_of(pid)["ants_e2e_ncc"]
        self.assertGreaterEqual(good, M.FLAG_E2E_NCC)
        M.ants_apply = wrong
        self.pet("--patients", pid, "--overwrite")
        bad = self.qc_of(pid)
        self.assertLess(bad["ants_e2e_ncc"], M.FLAG_E2E_NCC)
        rows = [dict(bad, patient=pid)]
        M.qc_flags(rows)
        self.assertIn("ants_e2e_ncc", rows[0]["flags"])

    def test_e2e_restricted_to_native_fov(self):
        """Voxels whose native coordinate is outside the native FOV (ANTs and scipy treat the edge differently)
        are excluded: junk there does not lower the check."""
        pid = "001_S_0003"
        s = M.build_synthetic(self.tmp, pid, native_shape=(20, 20, 5))
        self.s[pid] = s
        self.finish()
        self.structured_native(pid)

        def edgy(inp, ref, transforms, out, threads, ants_bin):
            M.fake_apply(inp, ref, transforms, out, threads, ants_bin)
            o, oimg = load_data(out, np.float32)
            d, img = load_data(inp, np.float32)
            idx = np.argwhere(np.ones(o.shape, bool))
            bad = M._outside_native_fov(idx, oimg.affine, M.compose_transforms(transforms), img.affine, d.shape)
            o[tuple(idx[bad].T)] = 1000.0
            save_like(o, oimg.affine, out, np.float32)

        M.ants_apply = edgy
        rc, out, err = self.pet("--patients", pid)
        self.assertEqual(rc, 0, out + err)
        qc = self.qc_of(pid)
        lab, _ = load_data(os.path.join(self.t1m, pid + "_T1w", "labels_synthseg.nii.gz"), np.int32)
        n = int((lab > 0).sum())
        self.assertGreater(qc["fov_lost_frac"], 0.05)
        self.assertEqual(qc["ants_e2e_voxels"], n - int(round(qc["fov_lost_frac"] * n)))
        self.assertGreaterEqual(qc["ants_e2e_ncc"], M.FLAG_E2E_NCC)

    def test_e2e_uses_antialiased_input(self):
        """If `pet` anti-aliases the native PET, ANTs gets the same smoothed array (like for like)."""
        from scipy import ndimage
        pid = self.PIDS[0]
        self.structured_native(pid)
        orig = M.antialias_smooth

        def smooth(data, spacing, target=1.0, ratio=0.95):
            sig = np.full(3, 0.8)
            return ndimage.gaussian_filter(np.asarray(data, np.float32), sig, mode="nearest"), sig, True

        seen = []

        def apply(inp, ref, transforms, out, threads, ants_bin):
            seen.append(load_data(inp, np.float32)[0])
            M.fake_apply(inp, ref, transforms, out, threads, ants_bin)

        M.antialias_smooth, M.ants_apply = smooth, apply
        try:
            rc, out, err = self.pet("--patients", pid)
        finally:
            M.antialias_smooth = orig
        self.assertEqual(rc, 0, out + err)
        nat, _ = load_data(self.s[pid]["native_path"], np.float32)
        self.assertTrue(np.array_equal(seen[0], smooth(nat, None)[0]))
        self.assertFalse(np.array_equal(seen[0], nat))
        qc = self.qc_of(pid)
        self.assertGreaterEqual(qc["ants_e2e_ncc"], M.FLAG_E2E_NCC)
        self.assertEqual(qc["antialias_sigma_vox"], [0.8, 0.8, 0.8])

    def test_residual_inputs_and_flag(self):
        """The residual registration gets the T1-MNI image (fixed), the UNMASKED composed PET (moving) and the
        dilated label mask; a 3 mm residual is reported and flagged, 1 mm is not."""
        from scipy import ndimage
        pid = self.PIDS[0]
        seen = []

        def residual(shift):
            def run(fixed, moving, mask, prefix, threads, ants_bin):
                seen.append((fixed, load_data(moving, np.float32)[0], load_data(mask, np.int32)[0]))
                return M.fake_residual(M._trans(shift))(fixed, moving, mask, prefix, threads, ants_bin)
            return run

        M.register_residual = residual([3.0, 0.0, 0.0])
        rc, _, _ = self.pet("--patients", pid)
        self.assertEqual(rc, 0)
        fixed, moving, mask = seen[0]
        lab, _ = load_data(os.path.join(self.t1m, pid + "_T1w", "labels_synthseg.nii.gz"), np.int32)
        self.assertEqual(fixed, os.path.join(self.t1m, pid + "_T1w", "image.nii.gz"))
        self.assertTrue(np.array_equal(mask > 0, ndimage.binary_dilation(lab > 0, iterations=M.DILATION_VOX)))
        self.assertGreater(float(np.abs(moving[lab == 0]).max()), 0.0)          # not masked
        qc = self.qc_of(pid)
        y, _ = load_data(os.path.join(self.out, pid + "_PET", "image.nii.gz"), np.float32)
        self.assertTrue(np.allclose(np.clip(moving / qc["p_hi"], 0, 1)[lab > 0], y[lab > 0], atol=1e-6))  # unnormalised
        self.assertAlmostEqual(qc["residual_mean_mm"], 3.0, places=6)
        self.assertAlmostEqual(qc["residual_max_mm"], 3.0, places=6)
        M.qc_flags([qc])
        self.assertIn("residual_mean_mm", qc["flags"])
        M.register_residual = residual([0.0, 1.0, 0.0])
        self.pet("--patients", pid, "--overwrite")
        qc = self.qc_of(pid)
        self.assertAlmostEqual(qc["residual_mean_mm"], 1.0, places=6)
        M.qc_flags([qc])
        self.assertNotIn("residual_mean_mm", qc["flags"])

    def qc(self, *extra):
        return quiet(M.main, ["qc", "--pet-mni", self.out, "--t1-mni", self.t1m] + list(extra))

    def test_qc_flags(self):
        self.pet()
        q = os.path.join(self.out, self.PIDS[1] + "_PET", "qc.json")
        rec = _json(q)
        rec.update(rotation_deg=25.0, ants_e2e_ncc=0.5, residual_mean_mm=3.0)
        with open(q, "w") as f:
            json.dump(rec, f)
        rc, out, _ = self.qc("--no-png")
        self.assertEqual(rc, 0)
        s = _json(os.path.join(self.out, "_qc", "summary.json"))
        self.assertEqual(s["n_patients"], 2)
        self.assertEqual(s["flagged"], {self.PIDS[1]: ["ants_e2e_ncc", "residual_mean_mm"]})   # rotation: info only
        self.assertEqual(s["thresholds"]["ants_e2e_ncc_min"], M.FLAG_E2E_NCC)
        self.assertEqual(s["thresholds"]["residual_mean_mm_max"], M.FLAG_RESIDUAL_MM)
        self.assertEqual(s["rotation_deg"]["max"], 25.0)
        self.assertEqual(s["residual_mean_mm"]["max"], 3.0)
        self.assertIn("FLAG %s" % self.PIDS[1], out)
        with open(os.path.join(self.out, "_qc", "qc_summary.csv")) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0].split(",")[:2], ["patient", "flags"])
        self.assertEqual(len(lines), 3)
        self.assertGreater(s["mat_check_ncc"]["min"], 0.999)
        self.assertFalse(any(f.endswith(".nii.gz") for f in os.listdir(os.path.join(self.out, "_qc"))))

    def test_qc_flag_rules(self):
        rows = [{"patient": "p%d" % i, "qc_version": M.QC_VERSION, "frac_inside": 0.9 + 0.001 * i,
                 "rotation_deg": 1.0, "translation_mm": 1.0, "fov_lost_frac": 0.0, "ants_e2e_ncc": 0.9995,
                 "residual_mean_mm": 0.5, "image_recompute_max_abs": None, "mat_check_ncc": 0.99} for i in range(16)]
        rows[0]["frac_inside"] = 0.5
        rows[1]["translation_mm"] = 16.0
        rows[2]["fov_lost_frac"] = 0.02
        rows[3]["mat_check_ncc"] = 0.9
        rows[5]["ants_e2e_ncc"] = 0.998
        rows[6]["ants_e2e_ncc"] = float("nan")
        rows[7]["residual_mean_mm"] = 2.01
        rows[8]["residual_mean_mm"] = 2.0
        rows[9]["rotation_deg"] = 30.0
        rows[10]["image_recompute_max_abs"] = 1e-3
        rows[11]["image_recompute_max_abs"] = 0.0
        rows[12].pop("qc_version")
        rows[12]["ants_vs_ours_ncc"] = 0.2
        rows[13].update(ants_e2e_ncc=None, residual_mean_mm=None)          # --no-ants-check
        M.qc_flags(rows)
        self.assertEqual([r["flags"] for r in rows[:14]],
                         [["frac_inside"], ["translation_mm"], ["fov_lost_frac"], ["mat_check_ncc"], [],
                          ["ants_e2e_ncc"], ["ants_e2e_ncc"], ["residual_mean_mm"], [], [], ["image_recompute"], [],
                          ["qc_version"], []])

    @unittest.skipIf(not HAVE_MPL, "matplotlib not available")
    def test_qc_png(self):
        self.pet()
        rc, _, _ = self.qc("--n-worst", "1", "--n-random", "0", "--patients", self.PIDS[1])
        self.assertEqual(rc, 0)
        files = set(os.listdir(os.path.join(self.out, "_qc")))
        self.assertTrue({"%s.png" % p for p in self.PIDS} | {"montage_axial.png"} <= files, files)

    # ---------------------------------------------------------------- pet --check-only
    def snapshot(self):
        """{relative path: (bytes, mtime_ns)} of every file under the output folder except qc.json."""
        snap = {}
        for root, _, files in os.walk(self.out):
            for f in files:
                p = os.path.join(root, f)
                if f != "qc.json":
                    with open(p, "rb") as fh:
                        snap[os.path.relpath(p, self.out)] = (fh.read(), os.stat(p).st_mtime_ns)
        return snap

    def make_legacy_qc(self, pid):
        q = os.path.join(self.out, pid + "_PET", "qc.json")
        rec = _json(q)
        for k in list(rec):
            if k.startswith(("ants_e2e", "residual_")) or k in ("qc_version", "mode", "image_recompute_max_abs"):
                rec.pop(k)
        rec["ants_vs_ours_ncc"] = 0.167
        with open(q, "w") as f:
            json.dump(rec, f)

    def check(self, *extra):
        return self.pet("--check-only", *extra)

    def test_check_only_rewrites_qc_json_only(self):
        self.pet()
        for pid in self.PIDS:
            self.make_legacy_qc(pid)
        rc, out, _ = self.qc("--no-png")
        self.assertEqual(_json(os.path.join(self.out, "_qc", "summary.json"))["flagged"],
                         {pid: ["qc_version"] for pid in self.PIDS})
        before = self.snapshot()
        self.calls[:] = []
        rc, out, err = self.check()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.calls, [])                       # no new PET -> T1 registration
        self.assertIn("2 rechecked", out)
        self.assertEqual(self.snapshot(), before)              # image, labels, meta, .mat, logs untouched
        for pid in self.PIDS:
            qc = self.qc_of(pid)
            self.assertEqual((qc["qc_version"], qc["mode"]), (M.QC_VERSION, "check-only"))
            self.assertNotIn("ants_vs_ours_ncc", qc)
            self.assertEqual(qc["image_recompute_max_abs"], 0.0)
            self.assertGreaterEqual(qc["ants_e2e_ncc"], M.FLAG_E2E_NCC)
            self.assertEqual(qc["residual_mean_mm"], 0.0)
            self.assertAlmostEqual(qc["rotation_deg"], 4.0, places=4)
        rc, out, _ = self.qc("--no-png")
        s = _json(os.path.join(self.out, "_qc", "summary.json"))
        self.assertEqual((s["n_patients"], s["n_flagged"]), (2, 0))
        # same values as the pet step itself (except mode / created / image_recompute)
        self.pet("--overwrite", "--patients", self.PIDS[0])
        fresh = self.qc_of(self.PIDS[0])
        self.check("--overwrite", "--patients", self.PIDS[0])
        again = self.qc_of(self.PIDS[0])
        for k in fresh:
            if k not in ("mode", "created", "image_recompute_max_abs"):
                self.assertEqual(fresh[k], again[k], k)

    def test_check_only_resume_overwrite_and_chunks(self):
        self.pet()
        for pid in self.PIDS:
            self.make_legacy_qc(pid)
        rc, out, _ = self.check("--start", "1", "--end", "2")
        self.assertEqual(rc, 0)
        self.assertIn("1 patients selected, 1 rechecked", out)
        self.assertNotIn("qc_version", self.qc_of(self.PIDS[0]))
        self.assertEqual(self.qc_of(self.PIDS[1])["qc_version"], M.QC_VERSION)
        rc, out, _ = self.check()
        self.assertIn("1 rechecked, 1 already qc_version %d kept" % M.QC_VERSION, out)
        rc, out, _ = self.check("--overwrite")
        self.assertIn("2 rechecked, 0 already", out)

    def test_check_only_detects_changed_image(self):
        self.pet()
        pid = self.PIDS[1]
        p = os.path.join(self.out, pid + "_PET", "image.nii.gz")
        y, img = load_data(p, np.float32)
        y[y > 0] *= 0.99
        save_like(y, img.affine, p, np.float32)
        rc, out, _ = self.check("--overwrite")
        self.assertEqual(rc, 0)
        self.assertGreater(self.qc_of(pid)["image_recompute_max_abs"], 1e-3)
        self.assertEqual(self.qc_of(self.PIDS[0])["image_recompute_max_abs"], 0.0)
        self.qc("--no-png")
        self.assertEqual(_json(os.path.join(self.out, "_qc", "summary.json"))["flagged"], {pid: ["image_recompute"]})

    def test_check_only_failures(self):
        self.pet()
        for pid in self.PIDS:
            self.make_legacy_qc(pid)
        # matrices in meta.json no longer match the .mat file -> failed, qc.json unchanged
        bad = self.PIDS[0]
        mp = os.path.join(self.out, bad + "_PET", "meta.json")
        meta = _json(mp)
        meta["matrices"]["R"][0][3] += 0.5
        with open(mp, "w") as f:
            json.dump(meta, f)
        legacy = self.qc_of(bad)
        rc, out, err = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("1 failed (%s)" % bad, out)
        self.assertIn("R differs from meta.json", err)
        self.assertEqual(self.qc_of(bad), legacy)
        self.assertEqual(self.qc_of(self.PIDS[1])["qc_version"], M.QC_VERSION)
        # incomplete pet output -> skipped and counted, not failed
        with open(mp, "w") as f:
            json.dump({"status": "failed"}, f)
        rc, out, _ = self.check()
        self.assertEqual(rc, 0)
        self.assertIn("%s: no completed pet output, skipped" % bad, out)
        self.assertIn("1 without completed output", out)
        # the ANTs QC is the point of the mode
        rc, _, err = self.check("--no-ants-check")
        self.assertEqual(rc, 2)
        self.assertIn("--check-only needs the ANTs QC", err)

    def test_check_only_failure_prints_ants_logs(self):
        self.pet()
        pid = self.PIDS[0]

        def failing(fixed, moving, mask, prefix, threads, ants_bin):
            with open(prefix + "ants.log", "w") as f:
                f.write("antsRegistration exploded\n")
            raise RuntimeError("command failed (rc 1)")

        M.register_residual = failing
        rc, out, err = self.check("--overwrite", "--patients", pid)
        self.assertEqual(rc, 1)
        self.assertIn("antsRegistration exploded", err)
        self.assertFalse(os.path.isdir(os.path.join(self.out, pid + "_PET", "logs")))


class TestConfig(unittest.TestCase):

    def test_yaml(self):
        from preprocessing.config import load_config
        cfg = load_config(CONFIG)
        ref = load_config(CONFIG_LUMIR)
        self.assertEqual(cfg["registration"], ref["registration"])
        self.assertEqual(cfg["outputs"], ref["outputs"])
        self.assertEqual(cfg["target_dir"], ref["target_dir"])
        self.assertEqual(cfg["registration"]["ants"]["image_interp"], "LanczosWindowedSinc")
        with open(CONFIG, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        self.assertTrue(all(b < 128 for b in raw))


class TestSlurm(unittest.TestCase):

    def text(self):
        with open(SLURM, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        self.assertTrue(all(b < 128 for b in raw))
        return raw.decode()

    def test_header(self):
        t = self.text()
        for line in ("#SBATCH --job-name=bgr-adni-mni", "#SBATCH -A qtim", "#SBATCH -p basic", "#SBATCH -N 1",
                     "#SBATCH --ntasks-per-node=1", "#SBATCH --cpus-per-task=4", "#SBATCH --mem=32G",
                     "#SBATCH --time=06:00:00", "#SBATCH --output=%s/%%x-%%j.out" % LOGS,
                     "#SBATCH --error=%s/%%x-%%j.err" % LOGS):
            self.assertIn(line + "\n", t)
        self.assertNotIn("--gpus", t)
        self.assertNotIn("entre", t.lower())
        self.assertIn("DO NOT submit without Jay's approval", t)
        self.assertNotRegex(t, r"(?m)^\s*sbatch ")
        self.assertIn("tf10_nv.sif", t)
        for ln in t.splitlines():
            if ln.startswith("singularity exec"):
                self.assertIn("</dev/null", ln)
        for p in ("P0", "P1", "P2", "P3", "P4", "P4c", "P5"):
            self.assertIn("#   %s " % p, t)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        r = subprocess.run([BASH, "-n", SLURM], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def run_dry(self, **env):
        e = {k: v for k, v in os.environ.items()
             if k not in ("STEP", "CHUNK", "PATIENTS", "OVERWRITE", "THREADS", "ANTS_BIN", "SLURM_ARRAY_TASK_ID",
                          "SLURM_CPUS_PER_TASK", "PROCESSED", "MANIFESTS", "REPO", "PROJ", "SIF")}
        e.update(BGR_DRY_RUN="1", PROJ="/p")
        e.update(env)
        return subprocess.run([BASH, SLURM], env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, stdin=subprocess.DEVNULL)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_dry_run_steps(self):
        D = "/p/data/processed"
        want = {
            "t1-manifest": "RUN t1-manifest: python scripts/adni_tau_mni.py t1-manifest --t1-processed %s/adni_tau_t1 "
                           "--out /p/data/manifests/adni_tau_t1_mni.csv" % D,
            "t1-qc": "RUN t1-qc: python -m preprocessing qc-summary --out-root %s --dataset adni_tau_t1_mni --config "
                     "/p/brain-group-rad/preprocessing/config_adni_tau_t1_mni.yaml --png flagged" % D,
            "t1-finish": "RUN t1-finish: python scripts/adni_tau_mni.py t1-finish --t1-processed %s/adni_tau_t1 "
                         "--t1-mni %s/adni_tau_t1_mni" % (D, D),
            "pet": "RUN pet: python scripts/adni_tau_mni.py pet --pet-processed %s/adni_tau_pet --t1-processed "
                   "%s/adni_tau_t1 --t1-mni %s/adni_tau_t1_mni --out-dir %s/adni_tau_pet_mni --threads 4"
                   % (D, D, D, D),
            "pet-check": "RUN pet-check: python scripts/adni_tau_mni.py pet --pet-processed %s/adni_tau_pet "
                         "--t1-processed %s/adni_tau_t1 --t1-mni %s/adni_tau_t1_mni --out-dir %s/adni_tau_pet_mni "
                         "--threads 4 --check-only" % (D, D, D, D),
            "qc": "RUN qc: python scripts/adni_tau_mni.py qc --pet-mni %s/adni_tau_pet_mni --t1-mni %s/adni_tau_t1_mni"
                  % (D, D),
        }
        for step, line in want.items():
            with self.subTest(step):
                r = self.run_dry(STEP=step)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stdout.strip(), line)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_dry_run_array_and_options(self):
        r = self.run_dry(STEP="pet", SLURM_ARRAY_TASK_ID="1")
        self.assertTrue(r.stdout.strip().endswith("--threads 4 --start 51 --end 102"), r.stdout)
        r = self.run_dry(STEP="pet", SLURM_ARRAY_TASK_ID="0", CHUNK="10", SLURM_CPUS_PER_TASK="6", ANTS_BIN="/a",
                         OVERWRITE="1", PATIENTS="001_S_0001 001_S_0002")
        self.assertTrue(r.stdout.strip().endswith("--threads 6 --ants-bin /a --start 0 --end 10 "
                                                  "--patients 001_S_0001 001_S_0002 --overwrite"), r.stdout)
        r = self.run_dry(STEP="pet-check", SLURM_ARRAY_TASK_ID="3", SLURM_CPUS_PER_TASK="8", ANTS_BIN="/a",
                         OVERWRITE="1")
        self.assertTrue(r.stdout.strip().endswith("--threads 8 --check-only --ants-bin /a --start 153 --end 204 "
                                                  "--overwrite"), r.stdout)
        r = self.run_dry(STEP="t1-finish", SLURM_ARRAY_TASK_ID="2")
        self.assertTrue(r.stdout.strip().endswith("--start 102 --end 153"), r.stdout)
        r = self.run_dry(STEP="t1-manifest", SLURM_ARRAY_TASK_ID="2", OVERWRITE="1")
        self.assertNotIn("--start", r.stdout)
        self.assertNotIn("--overwrite", r.stdout)
        r = self.run_dry(STEP="qc", PATIENTS="001_S_0001", OVERWRITE="1")
        self.assertTrue(r.stdout.strip().endswith("--patients 001_S_0001"), r.stdout)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_missing_or_bad_step(self):
        for env in ({}, {"STEP": "nope"}, {"STEP": "pet", "CHUNK": "x"}):
            with self.subTest(env):
                r = self.run_dry(**env)
                self.assertEqual(r.returncode, 2, r.stdout)
                self.assertEqual(r.stdout, "")


if __name__ == "__main__":
    unittest.main()
