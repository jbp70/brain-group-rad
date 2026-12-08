"""TF-free tests of the ADNI tau MNI-affine preprocessing (scripts/adni_tau_mni.py,
preprocessing/config_adni_tau_t1_mni.yaml, slurm/adni_tau_mni.sh). No ANTs: the register / apply
functions are replaced by exact numpy stand-ins (fake_register / fake_apply of the script).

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
        self.assertEqual(out.count("PASS"), 4)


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
        R = {pid: s["R"] for pid, s in self.s.items()}

        def register(fixed, moving, prefix, threads, ants_bin):
            pid = os.path.basename(os.path.dirname(fixed))[:-len("_T1w")]
            self.calls.append(pid)
            return M.fake_register(R[pid])(fixed, moving, prefix, threads, ants_bin)

        self._orig = (M.register_rigid, M.ants_apply)
        M.register_rigid, M.ants_apply = register, M.fake_apply

    def tearDown(self):
        M.register_rigid, M.ants_apply = self._orig
        super().tearDown()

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
            qc = _json(os.path.join(d, "qc.json"))
            self.assertGreater(qc["ants_vs_ours_ncc"], 0.99)
            self.assertAlmostEqual(qc["rotation_deg"], 4.0, places=4)
            self.assertEqual(qc["fov_lost_frac"], 0.0)
            self.assertGreater(qc["frac_inside"], 0.0)
            self.assertLessEqual(qc["frac_inside"], 1.0)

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
        qc = _json(os.path.join(self.out, self.PIDS[0] + "_PET", "qc.json"))
        self.assertIsNone(qc["ants_vs_ours_ncc"])

    def qc(self, *extra):
        return quiet(M.main, ["qc", "--pet-mni", self.out, "--t1-mni", self.t1m] + list(extra))

    def test_qc_flags(self):
        self.pet()
        q = os.path.join(self.out, self.PIDS[1] + "_PET", "qc.json")
        rec = _json(q)
        rec.update(rotation_deg=25.0, ants_vs_ours_ncc=0.5)
        with open(q, "w") as f:
            json.dump(rec, f)
        rc, out, _ = self.qc("--no-png")
        self.assertEqual(rc, 0)
        s = _json(os.path.join(self.out, "_qc", "summary.json"))
        self.assertEqual(s["n_patients"], 2)
        self.assertEqual(s["flagged"], {self.PIDS[1]: ["ants_vs_ours_ncc", "rotation_deg"]})
        self.assertIn("FLAG %s" % self.PIDS[1], out)
        with open(os.path.join(self.out, "_qc", "qc_summary.csv")) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0].split(",")[:2], ["patient", "flags"])
        self.assertEqual(len(lines), 3)
        self.assertGreater(s["mat_check_ncc"]["min"], 0.999)
        self.assertFalse(any(f.endswith(".nii.gz") for f in os.listdir(os.path.join(self.out, "_qc"))))

    def test_qc_flag_rules(self):
        rows = [{"patient": "p%d" % i, "frac_inside": 0.9 + 0.001 * i, "rotation_deg": 1.0, "translation_mm": 1.0,
                 "fov_lost_frac": 0.0, "ants_vs_ours_ncc": 0.99, "mat_check_ncc": 0.99} for i in range(10)]
        rows[0]["frac_inside"] = 0.5
        rows[1]["translation_mm"] = 16.0
        rows[2]["fov_lost_frac"] = 0.02
        rows[3]["mat_check_ncc"] = 0.9
        M.qc_flags(rows)
        self.assertEqual([r["flags"] for r in rows[:5]],
                         [["frac_inside"], ["translation_mm"], ["fov_lost_frac"], ["mat_check_ncc"], []])

    @unittest.skipIf(not HAVE_MPL, "matplotlib not available")
    def test_qc_png(self):
        self.pet()
        rc, _, _ = self.qc("--n-worst", "1", "--n-random", "0", "--patients", self.PIDS[1])
        self.assertEqual(rc, 0)
        files = set(os.listdir(os.path.join(self.out, "_qc")))
        self.assertTrue({"%s.png" % p for p in self.PIDS} | {"montage_axial.png"} <= files, files)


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
        for p in ("P0", "P1", "P2", "P3", "P4", "P5"):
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
