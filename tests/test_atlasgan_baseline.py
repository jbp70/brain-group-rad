"""Atlas-GAN learned-template baseline (baselines/atlasgan): numpy field conversion, per-iteration draws
and training data helpers (TF-free), static checks and dry runs of the slurm scripts, and the synthetic
self-test groups (skipped without TensorFlow; the upstream group also needs env ATLASGAN_DIR = clone of
neel-dey/Atlas-GAN at 4f30012).

Run alone: python -m unittest tests.test_atlasgan_baseline -v
"""
import importlib.util
import os

HAS_TF = importlib.util.find_spec("tensorflow") is not None
if HAS_TF:
    import tests.tf_setup  # noqa: F401  (TF32 off, GPU memory limit; before any other TF import)

import contextlib  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

import numpy as np  # noqa: E402

from baselines.atlasgan import convert as C  # noqa: E402
from baselines.atlasgan import data as D  # noqa: E402

ATLASGAN_DIR = os.environ.get("ATLASGAN_DIR", "")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
BASH = shutil.which("bash")
SHAPE = (32, 48, 32)
# (script, job name, partition, GPU job, time limit)
SLURM_SCRIPTS = (("atlasgan_memory.sh", "bgr-atlasgan-mem", "rtx8000", True, "04:00:00"),
                 ("atlasgan_train.sh", "bgr-atlasgan", "rtx8000", True, "120:00:00"),
                 ("atlasgan_mindboggle.sh", "bgr-atlasgan-mb", "rtx6000", True, "03:00:00"),
                 ("atlasgan_eval.sh", "bgr-atlasgan-eval", "basic", False, "16:00:00"))
OURS = "r1_v3_gB_lt_v2_tta_flip8_rc2"


def _read(path):
    with open(path, "r", newline="") as f:
        return f.read()


def _dry_run(script, env_keys, proj, **extra):
    """BGR_DRY_RUN=1 PROJ=<proj> REPO=<repo> bash slurm/<script> with ``env_keys`` scrubbed from the env."""
    env = {k: v for k, v in os.environ.items() if k not in env_keys}
    env.update(BGR_DRY_RUN="1", PROJ=proj, REPO=REPO)
    env.update(extra)
    r = subprocess.run([BASH, os.path.join(REPO, "slurm", script)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, env=env)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]


class TestConvert(unittest.TestCase):

    def test_mm_and_roles(self):
        rng = np.random.RandomState(0)
        inv = rng.normal(size=(4, 5, 6, 3)).astype(np.float32)
        fwd = rng.normal(size=(4, 5, 6, 3)).astype(np.float32)
        out = C.vxm_to_canonical(inv, fwd[None], (1.0, 2.0, 3.0))
        np.testing.assert_array_equal(out["inv_vox"], inv)
        np.testing.assert_array_equal(out["fwd_vox"], fwd)
        np.testing.assert_allclose(out["fwd_mm"], fwd * np.array([1, 2, 3], np.float32), rtol=1e-6)
        np.testing.assert_allclose(out["inv_mm"], inv * np.array([1, 2, 3], np.float32), rtol=1e-6)
        for v in out.values():
            self.assertEqual((v.dtype, v.shape), (np.float32, (4, 5, 6, 3)))

    def test_spacing_and_flags(self):
        aff = np.diag([1.0, 2.0, 3.0, 1.0])
        aff[:3, 3] = [-5, 7, 1]
        np.testing.assert_allclose(C.spacing_of(aff), [1, 2, 3])
        np.testing.assert_allclose(C.vox_to_mm(np.ones((2, 3, 4, 3), np.float32), (1, 2, 3))[1, 1, 1], [1, 2, 3])
        self.assertEqual(C.CONVENTION_FLAGS, "--components xyz --signs +++ --units mm")

    def test_bad_shapes(self):
        ok = np.zeros((4, 5, 6, 3), np.float32)
        for inv, fwd in ((np.zeros((4, 5, 6, 2)), ok), (ok, np.zeros((4, 5, 7, 3))), (np.zeros((2, 4, 5, 6, 3)), ok),
                         (np.zeros((5, 6, 3)), ok)):
            with self.assertRaises(ValueError):
                C.vxm_to_canonical(inv, fwd, (1, 1, 1))
        with self.assertRaises(ValueError):
            C.spacing_of(np.eye(3))


class TestDraws(unittest.TestCase):

    def test_translation_bounds(self):
        self.assertEqual(D.translation_bounds((160, 224, 192)), (8, 11, 10))
        self.assertEqual(D.translation_bounds((32, 48, 32)), (2, 2, 2))
        self.assertEqual(D.translation_bounds((160, 192, 160)), (8, 10, 8))
        self.assertEqual(D.AUG_RATIO, 0.05)

    def test_deterministic_and_ranges(self):
        shape = (160, 224, 192)
        a = D.iteration_draws(33, 5, 20, shape, batch_size=3)
        b = D.iteration_draws(33, 5, 20, shape, batch_size=3)
        c = D.iteration_draws(33, 6, 20, shape, batch_size=3)
        self.assertEqual(sorted(a), sorted(["d_target", "d_real", "g_target", "real_choice", "fake_choice", "lr_u",
                                            "shifts"]))
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertTrue(any(not np.array_equal(a[k], c[k]) for k in a))
        self.assertEqual(a["shifts"].shape, (3, 3))
        self.assertEqual((a["real_choice"].dtype, a["lr_u"].dtype, a["shifts"].dtype),
                         (np.dtype(np.int32), np.dtype(np.float32), np.dtype(np.int32)))
        bounds = np.array(D.translation_bounds(shape))
        for t in range(200):
            d = D.iteration_draws(33, t, 20, shape, batch_size=2)
            for k in ("d_target", "d_real", "g_target"):
                self.assertTrue(np.all((d[k] >= 0) & (d[k] < 20)), k)
            self.assertTrue(0 <= int(d["real_choice"][0]) <= 3 and 0 <= int(d["fake_choice"][0]) <= 3)
            self.assertTrue(0.0 <= float(d["lr_u"][0]) < 1.0)
            self.assertTrue(np.all(np.abs(d["shifts"]) <= bounds))

    def test_first_draw_order(self):
        # the documented draw order: indices, choices, lr_u, then the shifts column by column
        rs = np.random.RandomState([7, 3])
        want = [rs.randint(0, 10, 1) for _ in range(3)] + [rs.randint(0, 4, 1), rs.randint(0, 4, 1),
                                                          rs.uniform(size=1)]
        want_shifts = [rs.randint(-s, s + 1, 1) for s in D.translation_bounds((32, 48, 32))]
        got = D.iteration_draws(7, 3, 10, (32, 48, 32))
        for k, w in zip(("d_target", "d_real", "g_target", "real_choice", "fake_choice"), want[:5]):
            np.testing.assert_array_equal(got[k], w, k)
        np.testing.assert_array_equal(got["lr_u"], want[5].astype(np.float32))
        np.testing.assert_array_equal(got["shifts"][0], np.concatenate(want_shifts))

    def test_refusals(self):
        for args in ((-1, 0, 5), (0, -1, 5), (0, 0, 0)):
            with self.assertRaises(ValueError):
                D.iteration_draws(args[0], args[1], args[2], (32, 48, 32))


class TestData(unittest.TestCase):
    """Manifest rows, linear average, prefetching and the validation set on a fake npy export (numpy only)."""

    @classmethod
    def setUpClass(cls):
        from baselines.aladdin.selftest import make_fake_export
        cls.tmp = tempfile.mkdtemp(prefix="atlasgan_data_")
        cls.export = make_fake_export(os.path.join(cls.tmp, "export"), shape=SHAPE, n_train=5, n_val=2)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_read_rows(self):
        tr = D.read_rows(self.export, "train", shape=SHAPE)
        va = D.read_rows(self.export, "val", shape=SHAPE, need_labels=True)
        self.assertEqual((len(tr), len(va)), (5, 2))
        self.assertEqual([r["subject_dir"] for r in va], ["case005", "case006"])
        base = os.path.join(self.export, "lumir_ants", "case000")
        self.assertEqual((tr[0]["image"], tr[0]["labels"], tr[0]["shape"], tr[0]["dataset"]),
                         (os.path.join(base, "image.npy"), os.path.join(base, D.LABEL_FILE), SHAPE, "lumir_ants"))
        self.assertTrue(all(os.path.isfile(r["image"]) and os.path.isfile(r["labels"]) for r in tr + va))
        np.testing.assert_allclose(tr[0]["affine"][:3, 3], -(np.array(SHAPE) - 1) / 2.0)
        np.testing.assert_allclose(tr[0]["affine"][:3, :3], np.eye(3))
        self.assertEqual((D.MANIFEST, D.FULL_SHAPE, D.LABEL_FILE),
                         ("export_manifest.csv", (160, 224, 192), "labels_train18.npy"))
        self.assertEqual(D.parse_shape("160x224x192"), (160, 224, 192))

    def test_read_rows_errors(self):
        for kw in ({"split": "train", "shape": (32, 48, 48)}, {"split": "test", "shape": SHAPE},
                   {"split": "train", "shape": SHAPE, "contrast": "T2w"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                D.read_rows(self.export, **kw)
        # need_labels with a row without labels_train18.npy (manifest copy in another root)
        other = os.path.join(self.tmp, "nolabels")
        os.makedirs(other, exist_ok=True)
        with open(os.path.join(self.export, D.MANIFEST), newline="") as f:
            rows = list(csv.DictReader(f))
        rows[-1]["labels_l1"] = "labels_synthfine.npy"
        with open(os.path.join(other, D.MANIFEST), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.assertIsNone(D.read_rows(other, "val", shape=SHAPE)[-1]["labels"])
        with self.assertRaises(ValueError):
            D.read_rows(other, "val", shape=SHAPE, need_labels=True)
        with self.assertRaises(ValueError):
            D.load_image(D.read_rows(self.export, "train", shape=SHAPE)[0]["image"], (32, 48, 33))

    def test_linear_average(self):
        tr = D.read_rows(self.export, "train", shape=SHAPE)
        a, ia = D.linear_average(tr, n=3, seed=33)
        b, ib = D.linear_average(tr, n=3, seed=33)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ia, ib)
        idx = sorted(int(i) for i in np.random.RandomState(33).choice(5, 3, replace=False))
        self.assertEqual((ia["indices"], ia["n"], ia["seed"]), (idx, 3, 33))
        self.assertEqual(ia["subject_dirs"], [tr[i]["subject_dir"] for i in idx])
        want = np.mean([np.load(tr[i]["image"]).astype(np.float64) for i in idx], 0)
        self.assertEqual((a.dtype, a.shape), (np.dtype(np.float32), SHAPE))
        np.testing.assert_allclose(a, want, atol=1e-6)
        self.assertEqual(ia["sha256"], hashlib.sha256(a.tobytes()).hexdigest())
        c, ic = D.linear_average(tr, n=3, seed=34)
        self.assertNotEqual(ic["sha256"], ia["sha256"])
        full, info_all = D.linear_average(tr, n=0)
        big, info_big = D.linear_average(tr, n=100)  # more than the rows: all of them
        self.assertEqual((info_all["indices"], info_big["indices"]), (list(range(5)), list(range(5))))
        np.testing.assert_array_equal(full, big)

    def test_prefetcher(self):
        tr = D.read_rows(self.export, "train", shape=SHAPE)
        for workers in (0, 2):
            pf = D.Prefetcher(tr, 33, 3, 9, SHAPE, batch_size=2, workers=workers, lookahead=3)
            try:
                got = list(pf)
            finally:
                pf.close()
            self.assertEqual([g[0] for g in got], list(range(3, 9)), workers)
            for t, draws, d_target, d_real, g_target in got:
                want = D.iteration_draws(33, t, len(tr), SHAPE, batch_size=2)
                for k in want:
                    np.testing.assert_array_equal(draws[k], want[k])
                for arr, key in ((d_target, "d_target"), (d_real, "d_real"), (g_target, "g_target")):
                    self.assertEqual((arr.dtype, arr.shape), (np.dtype(np.float32), (2,) + SHAPE + (1,)))
                    direct = np.stack([D.load_image(tr[i]["image"]) for i in want[key]])[..., None]
                    np.testing.assert_array_equal(arr, direct)

    def test_load_val(self):
        va = D.read_rows(self.export, "val", shape=SHAPE, need_labels=True)
        out = D.load_val(va)
        self.assertEqual(len(out), 2)
        img, lab, sd = out[0]
        self.assertEqual((img.dtype, img.shape, lab.dtype, lab.shape, sd),
                         (np.dtype(np.float32), SHAPE, np.dtype(np.uint8), SHAPE, "case005"))
        np.testing.assert_array_equal(lab, np.load(va[0]["labels"]))
        self.assertEqual([o[2] for o in D.load_val(va, max_n=1)], ["case005"])


class TestSlurmStatic(unittest.TestCase):

    def test_headers(self):
        for name, job, part, gpu, limit in SLURM_SCRIPTS:
            text = _read(os.path.join(REPO, "slurm", name))
            with self.subTest(name):
                self.assertNotIn("\r", text)
                self.assertTrue(all(ord(c) < 128 for c in text))
                self.assertNotIn("entre", text.lower())
                for line in ("#!/bin/bash", "#SBATCH --job-name=%s" % job, "#SBATCH -A qtim", "#SBATCH -p %s" % part,
                             "#SBATCH -N 1", "#SBATCH --ntasks-per-node=1", "#SBATCH --time=%s" % limit,
                             "#SBATCH --output=%s/%%x-%%j.out" % LOGS, "#SBATCH --error=%s/%%x-%%j.err" % LOGS,
                             "set -uo pipefail"):
                    self.assertIn(line + "\n", text)
                self.assertEqual("#SBATCH --gpus=1\n" in text, gpu)
                if gpu:
                    self.assertIn("#SBATCH --cpus-per-task=3\n", text)
                    self.assertIn("SINGULARITYENV_TMPDIR", text)
                    self.assertIn("singularity exec --nv ", text)
                else:
                    self.assertNotIn("--gpus", text)
                    self.assertIn("#SBATCH --cpus-per-task=8\n", text)
                mem = re.search(r"(?m)^#SBATCH --mem=(\d+)G$", text)
                self.assertIsNotNone(mem)
                self.assertLessEqual(int(mem.group(1)), 128)
                self.assertRegex(text, r"(?m)^#SBATCH --time=\d{2,3}:\d\d:\d\d$")
                self.assertIn("DO NOT submit without Jay's approval", text)
                self.assertNotRegex(text, r"(?m)^\s*sbatch ")
                self.assertIn("tf10_nv.sif", text)
                self.assertNotIn("pt_nv.sif", text)
                self.assertIn("BGR_DRY_RUN", text)

    def test_eval_wrapper(self):
        text = _read(os.path.join(REPO, "slurm", "atlasgan_eval.sh"))
        self.assertIn('exec bash "$EVAL"', text)
        self.assertIn('EVAL="$REPO/slurm/aladdin_eval.sh"', text)
        self.assertNotIn("singularity exec", text)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        for name in (s[0] for s in SLURM_SCRIPTS):
            r = subprocess.run([BASH, "-n", os.path.join(REPO, "slurm", name)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True)
            self.assertEqual(r.returncode, 0, name + ": " + r.stderr)


@unittest.skipIf(BASH is None, "bash not available")
class TestTrainDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasgan_train.sh prints the training command, writes nothing."""

    ENV_KEYS = ("RUN_NAME", "RUN_DIR", "DATA", "EXTRA", "MAX_HOURS", "SIF", "SCRATCH_ROOT", "SLURM_JOB_ID",
                "BGR_REPO_SHA")

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasgan_train_dry_")
        try:
            r, runs = _dry_run("atlasgan_train.sh", self.ENV_KEYS, tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(runs, ["RUN train: python baselines/atlasgan/train_atlasgan.py --export-root %s/data/npy_v3 "
                                    "--run-dir %s/results/atlasgan/atlasgan_lumir --max-hours 119" % (tmp, tmp)])
            r, runs = _dry_run("atlasgan_train.sh", self.ENV_KEYS, tmp, RUN_NAME="atlasgan_lumir_got", MAX_HOURS="5.5",
                               EXTRA="--gen-outside-tape --val-max 8", DATA="/d/npy")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(runs, ["RUN train: python baselines/atlasgan/train_atlasgan.py --export-root /d/npy "
                                    "--run-dir %s/results/atlasgan/atlasgan_lumir_got --max-hours 5.5 "
                                    "--gen-outside-tape --val-max 8" % tmp])
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipIf(BASH is None, "bash not available")
class TestMemoryDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasgan_memory.sh prints the planned steps, writes nothing."""

    ENV_KEYS = ("DATA", "SIF", "ATLASGAN_DIR", "CONFIGS", "SKIP_SELFTEST", "SMOKE_EXTRA", "SCRATCH_ROOT",
                "SLURM_JOB_ID", "BGR_REPO_SHA")

    @staticmethod
    def _steps(runs):
        return [ln[4:].split(": python ", 1)[0] for ln in runs]

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasgan_mem_dry_")
        clone = tempfile.mkdtemp(prefix="atlasgan_clone_")
        try:
            r, runs = _dry_run("atlasgan_memory.sh", self.ENV_KEYS, tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self._steps(runs), ["environment", "tensorflow_addons", "py_compile", "self-test",
                                                 "probe fp32", "probe gen_outside_tape", "probe table", "smoke part 1",
                                                 "smoke part 2", "smoke metrics"])
            by = dict(zip(self._steps(runs), runs))
            data, out = tmp + "/data/npy_v3", tmp + "/scratch/atlasgan_mem/manual"
            smoke = tmp + "/results/atlasgan/smoke_manual"
            train = "python baselines/atlasgan/train_atlasgan.py "
            self.assertTrue(by["self-test"].endswith(": python baselines/atlasgan/selftest.py"), by["self-test"])
            self.assertIn(": python -m py_compile ", by["py_compile"])
            self.assertIn("baselines/atlasgan/train_atlasgan.py", by["py_compile"])
            self.assertIn("baselines/atlasgan/third_party/tfa/spectral_normalization.py", by["py_compile"])
            probe = (train + "--export-root %s --run-dir %s/run_%%s --probe-iters 10 --probe-json %s/probe_%%s.json "
                     "--avg-n 8" % (data, out, out))
            self.assertTrue(by["probe fp32"].endswith(probe % ("fp32", "fp32")), by["probe fp32"])
            self.assertTrue(by["probe gen_outside_tape"].endswith(
                probe % ("gen_outside_tape", "gen_outside_tape") + " --gen-outside-tape"), by["probe gen_outside_tape"])
            self.assertTrue(by["probe table"].endswith("python -c <inline> %s fp32 gen_outside_tape" % out))
            sargs = ("--export-root %s --run-dir %s --epochs 4 --steps-per-epoch 50 --ckpt-every 50 --val-every 100 "
                     "--val-max 4 --avg-n 16 --log-every 10" % (data, smoke))
            self.assertTrue(by["smoke part 1"].endswith(train + sargs + " --max-iters 100"), by["smoke part 1"])
            self.assertTrue(by["smoke part 2"].endswith(train + sargs), by["smoke part 2"])
            self.assertTrue(by["smoke metrics"].endswith("python -c <inline> %s/metrics.jsonl" % smoke))
            # with a clone: upstream-equivalence groups; probe / smoke options
            os.makedirs(os.path.join(clone, "src"))
            open(os.path.join(clone, "src", "networks.py"), "w").close()
            r, runs = _dry_run("atlasgan_memory.sh", self.ENV_KEYS, tmp, ATLASGAN_DIR=clone, CONFIGS="gen_outside_tape",
                               SMOKE_EXTRA="--gen-outside-tape", SLURM_JOB_ID="77")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self._steps(runs), ["environment", "tensorflow_addons", "py_compile", "self-test",
                                                 "self-test upstream 160x192x160", "probe gen_outside_tape",
                                                 "probe table", "smoke part 1", "smoke part 2", "smoke metrics"])
            by = dict(zip(self._steps(runs), runs))
            self.assertTrue(by["self-test"].endswith("selftest.py --atlasgan-dir %s" % clone), by["self-test"])
            self.assertTrue(by["self-test upstream 160x192x160"].endswith(
                "selftest.py --groups upstream --atlasgan-dir %s --upstream-grid 160x192x160" % clone))
            self.assertIn("--probe-json %s/scratch/atlasgan_mem/77/probe_gen_outside_tape.json" % tmp,
                          by["probe gen_outside_tape"])
            self.assertTrue(by["smoke part 1"].endswith("--run-dir %s/results/atlasgan/smoke_77 --epochs 4 --steps-per-epoch "
                                                        "50 --ckpt-every 50 --val-every 100 --val-max 4 --avg-n 16 "
                                                        "--log-every 10 --gen-outside-tape --max-iters 100" % tmp))
            self.assertTrue(by["smoke part 2"].endswith("--log-every 10 --gen-outside-tape"))
            r, runs = _dry_run("atlasgan_memory.sh", self.ENV_KEYS, tmp, SKIP_SELFTEST="1")
            self.assertNotIn("self-test", self._steps(runs))
            self.assertEqual(len(runs), 9, r.stdout)
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(clone, ignore_errors=True)


@unittest.skipIf(BASH is None, "bash not available")
class TestMindboggleDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasgan_mindboggle.sh prints self-test, predict, check-convention and
    gate, writes nothing."""

    ENV_KEYS = ("RUN_NAME", "RUN_DIR", "CKPT", "NAME", "OUT", "PROCESSED", "MAX_SUBJECTS", "SUBJECTS_FILE",
                "SKIP_SELFTEST", "EXTRA", "SIF", "SCRATCH_ROOT", "SLURM_JOB_ID", "BGR_REPO_SHA")

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasgan_mb_dry_")
        try:
            r, runs = _dry_run("atlasgan_mindboggle.sh", self.ENV_KEYS, tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            out = tmp + "/baselines/atlasgan/mindboggle_results/atlasgan"
            proc = tmp + "/data/processed/mindboggle"
            self.assertEqual(runs, [
                "RUN self-test: python baselines/atlasgan/selftest.py --groups convention,predict",
                "RUN predict: python baselines/atlasgan/predict_atlasgan.py --run-dir %s/results/atlasgan/atlasgan_lumir "
                "--processed-dir %s --out %s" % (tmp, proc, out),
                "RUN check-convention: python -m evaluation check-convention --processed-dir %s --n-subjects 4 "
                "--fwd %s/{subject_dir}_fwd.nii.gz --inv %s/{subject_dir}_inv.nii.gz --moved %s/{subject_dir}_moved.nii.gz "
                "--out %s/check_convention.json" % (proc, out, out, out, out),
                "RUN gate: python -c <inline> %s/check_convention.json" % out])
            r, runs = _dry_run("atlasgan_mindboggle.sh", self.ENV_KEYS, tmp, MAX_SUBJECTS="2", NAME="atlasgan_smoke2",
                               CKPT="/c/ckpt_keep/ckpt-0050000", SUBJECTS_FILE="/s.txt", SKIP_SELFTEST="1",
                               EXTRA="--device gpu")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            out = tmp + "/baselines/atlasgan/mindboggle_results/atlasgan_smoke2"
            self.assertEqual(len(runs), 3, r.stdout)
            self.assertEqual(runs[0], "RUN predict: python baselines/atlasgan/predict_atlasgan.py --run-dir "
                                      "%s/results/atlasgan/atlasgan_lumir --processed-dir %s --out %s --ckpt "
                                      "/c/ckpt_keep/ckpt-0050000 --max-subjects 2 --subjects-file /s.txt --device gpu"
                             % (tmp, proc, out))
            self.assertIn("--n-subjects 2 ", runs[1])
            self.assertTrue(runs[1].endswith("--out %s/check_convention.json --subjects-file /s.txt" % out), runs[1])
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_gate_uses_gate_accepts(self):
        text = _read(os.path.join(REPO, "slurm", "atlasgan_mindboggle.sh"))
        self.assertIn("from scripts.pet_template_eval import gate_accepts", text)
        self.assertIn('{"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False}', text)


@unittest.skipIf(BASH is None, "bash not available")
class TestEvalDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasgan_eval.sh -> slurm/aladdin_eval.sh with the Atlas-GAN names: the
    8 planned parts, nothing written; the shared decomposition / detail folders are refused."""

    ENV_KEYS = ("NAME", "PRED", "OURS", "DETAIL", "DECOMP", "STATS", "WORKERS", "SIF", "PROCESSED",
                "SLURM_CPUS_PER_TASK")

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasgan_eval_dry_")
        try:
            r, runs = _dry_run("atlasgan_eval.sh", self.ENV_KEYS, tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            pred = tmp + "/baselines/atlasgan/mindboggle_results/atlasgan"
            res = tmp + "/results"

            def one(*parts):
                hit = [ln for ln in runs if all(p in ln for p in parts)]
                self.assertEqual(len(hit), 1, "%s in:\n%s" % (parts, "\n".join(runs)))
                return hit[0]

            one("-m evaluation run", "--method atlasgan ", "--atlas %s/atlas.nii.gz" % pred,
                "--atlas-seg %s/atlas_seg.nii.gz" % pred, "--components xyz --signs +++ --units mm",
                "--pairs all --forward-metrics", "--workers 8", "--out %s/eval_mindboggle/atlasgan" % res)
            one("-m evaluation run", "--method atlasgan_mean", "--atlas %s/atlas_mean.nii.gz" % pred,
                "--pairs none --forward-metrics", "--out %s/eval_mindboggle/atlasgan_mean" % res)
            one("scripts/template_detail.py", "--atlas learned=%s/atlas.nii.gz" % pred,
                "--atlas mean=%s/atlas_mean.nii.gz" % pred, "--out %s/template_detail/atlasgan/atlasgan" % res)
            one("scripts/atlas_sharpness_decomp.py run", "--name atlasgan",
                "--eval-summary %s/eval_mindboggle/atlasgan/summary.json" % res,
                "--out %s/atlas_sharpness/decomp_atlasgan" % res)
            one("scripts/atlas_sharpness_decomp.py report", "--out %s/atlas_sharpness/decomp_atlasgan" % res,
                "--order %s,r1_v3_gB_tta_flip8_rc2,multimorph_baseline,ants_syn,atlasgan" % OURS)
            one("scripts/moved_detail.py", "--out %s/template_detail/atlasgan/moved_detail/atlasgan+%s" % (res, OURS),
                "--method atlasgan=%s/{subject_dir}_moved.nii.gz,%s/{subject_dir}_fwd.nii.gz" % (pred, pred),
                "--method %s=%s/predict_mindboggle/%s/fields/{subject_dir}_moved.nii.gz" % (OURS, res, OURS))
            fc = tmp + "/scratch/agent/final_comparison"
            one("paired_stats.py", "--method %s/eval_mindboggle/%s " % (res, OURS),
                "--refs %s/eval_mindboggle/atlasgan " % res, "--out %s/%s_vs_atlasgan" % (fc, OURS))
            one("paired_stats.py", "--method %s/eval_mindboggle/%s_mean" % (res, OURS),
                "--refs %s/eval_mindboggle/atlasgan_mean" % res, "--out %s/%s_vs_atlasgan_mean" % (fc, OURS))
            self.assertEqual(len(runs), 8, "\n".join(runs))
            for ln in runs:
                self.assertNotIn("aladdin", ln)
            self.assertEqual(os.listdir(tmp), [])
            # NAME override follows into PRED and every output
            r, runs = _dry_run("atlasgan_eval.sh", self.ENV_KEYS, tmp, NAME="atlasgan_k50")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(len(runs), 8)
            self.assertIn("--atlas %s/baselines/atlasgan/mindboggle_results/atlasgan_k50/atlas.nii.gz" % tmp, runs[0])
            self.assertIn("--out %s/template_detail/atlasgan/atlasgan_k50" % res, runs[2])
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_refusals(self):
        tmp = tempfile.mkdtemp(prefix="atlasgan_eval_dry_")
        empty = tempfile.mkdtemp(prefix="atlasgan_eval_norepo_")
        try:
            for k, v in (("DECOMP", tmp + "/results/atlas_sharpness/decomp_lt"),
                         ("DECOMP", tmp + "/results/atlas_sharpness/decomp_mindboggle/"),
                         ("DETAIL", tmp + "/results/template_detail/lt")):
                r, _ = _dry_run("atlasgan_eval.sh", self.ENV_KEYS, tmp, **{k: v})
                self.assertEqual(r.returncode, 2, "%s=%s: %s" % (k, v, r.stdout + r.stderr))
            r, runs = _dry_run("atlasgan_eval.sh", self.ENV_KEYS, tmp, REPO=empty)
            self.assertEqual((r.returncode, runs), (2, []), r.stdout + r.stderr)
            self.assertIn("missing %s/slurm/aladdin_eval.sh" % empty, r.stderr)
            self.assertEqual((os.listdir(tmp), os.listdir(empty)), ([], []))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(empty, ignore_errors=True)


@unittest.skipUnless(HAS_TF, "TensorFlow not installed")
class TestSelftest(unittest.TestCase):

    def _run(self, *groups, **kw):
        from baselines.atlasgan import selftest
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = selftest.run_groups(groups, **kw)
        out = buf.getvalue()
        self.assertTrue(ok, out)
        self.assertNotIn(" FAIL ", out)
        return out

    def test_convention(self):
        self._run("convention")

    def test_ops(self):
        self._run("ops")

    def test_augment(self):
        self._run("augment")

    @unittest.skipUnless(ATLASGAN_DIR, "env ATLASGAN_DIR (clone of neel-dey/Atlas-GAN at 4f30012) not set")
    def test_upstream(self):
        out = self._run("upstream", atlasgan_dir=ATLASGAN_DIR)
        for k in ("U0", "U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8", "U9"):
            self.assertIn(k + " ", out)

    def test_train(self):
        out = self._run("train")
        for k in ("resumed == uninterrupted", "MeanStream count == 24", "(--lr-g 2e-4) refused (exit 2)",
                  "--conditional refused (exit 2)", "probe mode", "gen_outside_tape D step == default D step"):
            self.assertIn(k, out)

    def test_predict(self):
        out = self._run("predict")
        for k in ("check-convention exit 0, best xyz +++ mm unswapped, unambiguous", "forward_lncc",
                  "> 0.95", "predict main (tiny run", "iteration 12", "refused (exit 2)"):
            self.assertIn(k, out)

    def test_predict_defaults(self):
        from baselines.atlasgan import predict_atlasgan as P
        a = P.build_parser().parse_args(["--run-dir", "r", "--processed-dir", "p", "--out", "o"])
        self.assertEqual((a.run_dir, a.ckpt, a.processed_dir, a.out, a.label_name, a.subjects_file, a.max_subjects,
                          a.device, a.write_moved), ("r", None, "p", "o", "dkt31aseg", None, 0, "auto", True))
        self.assertFalse(P.build_parser().parse_args(["--run-dir", "r", "--processed-dir", "p", "--out", "o",
                                                      "--no-moved"]).write_moved)
        tmp = tempfile.mkdtemp(prefix="atlasgan_predict_args_")
        try:
            proc = os.path.join(tmp, "proc")
            for d in ("B_T1w", "A_T1w", "C"):
                os.makedirs(os.path.join(proc, d))
                if d != "C":
                    open(os.path.join(proc, d, "image.nii.gz"), "w").close()
            open(os.path.join(proc, "A_T1w", "labels_dkt31aseg.nii.gz"), "w").close()
            subs = P.find_subjects(proc, "dkt31aseg")
            self.assertEqual([(s["dir"], s["labels"] is not None) for s in subs], [("A_T1w", True), ("B_T1w", False)])
            lst = os.path.join(tmp, "subjects.txt")
            with open(lst, "w") as f:
                f.write("B\nA_T1w\n")
            self.assertEqual([s["dir"] for s in P.find_subjects(proc, "dkt31aseg", lst)], ["B_T1w", "A_T1w"])
            with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn), contextlib.redirect_stdout(dn):
                self.assertEqual(P.main(["--run-dir", os.path.join(tmp, "norun"), "--processed-dir", proc,
                                         "--out", os.path.join(tmp, "o")]), 2)
                self.assertEqual(P.main(["--run-dir", tmp, "--processed-dir", os.path.join(tmp, "nope"),
                                         "--out", os.path.join(tmp, "o")]), 2)
            self.assertFalse(os.path.exists(os.path.join(tmp, "o")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_train_defaults(self):
        from baselines.atlasgan import train_atlasgan as T
        a = T.build_parser().parse_args(["--export-root", "e", "--run-dir", "r"])
        got = (a.epochs, a.steps_per_epoch, a.batch_size, a.lr_g, a.lr_d, a.beta1_g, a.beta2_g, a.beta1_d, a.beta2_d,
               a.reg_loss, a.losswt_reg, a.losswt_gan, a.losswt_tv, a.losswt_gp, a.gen_config, a.g_ch, a.d_ch, a.init,
               a.clip, a.d_snout, a.start_step, a.lazy_reg, a.rng_seed, a.avg_n, a.conditional, a.gen_outside_tape)
        # plan D4: paper configuration of the unconditional method "Ours"
        self.assertEqual(got, (200, 1000, 1, 1e-4, 1e-4, 0.5, 0.999, 0.5, 0.999, "NCC", 1.0, 0.1, 0.0, 5e-4, "ours",
                               32, 64, "default", True, False, 0, 1, 33, 100, False, False))
        got = (a.val_every, a.val_max, a.val_dice, a.ckpt_every, a.keep_every, a.log_every, a.max_iters, a.max_hours,
               a.max_nonfinite, a.probe_iters, a.probe_json, a.workers, a.device, a.force_resume, a.shape)
        self.assertEqual(got, (10000, 0, True, 1000, 50000, 50, 0, 0.0, 20, 0, None, 2, "auto", False, None))
        self.assertEqual(T.RESUME_IGNORE, ("export_root", "run_dir", "max_iters", "max_hours", "workers",
                                           "force_resume", "probe_iters", "probe_json", "device", "log_every",
                                           "val_max"))
        self.assertEqual(T.arch_of(a), {"gen_config": "ours", "g_ch": 32, "d_ch": 64, "clip": True, "norm_reg": False,
                                        "d_snout": False, "init": "default", "int_steps": 5, "zoom": 2.0})
        with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
            self.assertEqual(T.main(["--export-root", "e", "--run-dir", "r", "--conditional"]), 2)
            self.assertEqual(T.main(["--export-root", "e", "--run-dir", "r", "--probe-iters", "2"]), 2)
            self.assertEqual(T.main(["--export-root", "e", "--run-dir", "r", "--ckpt-every", "0"]), 2)
            self.assertEqual(T.main(["--export-root", "e", "--run-dir", "r", "--shape", "32x48x30"]), 2)

    def test_unknown_group(self):
        from baselines.atlasgan import selftest
        with self.assertRaises(ValueError):
            selftest.run_groups(["nope"])
        with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
            with self.assertRaises(SystemExit) as cm:
                selftest.main(["--groups", "convention,nope"])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
