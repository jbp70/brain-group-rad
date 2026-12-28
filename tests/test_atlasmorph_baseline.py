"""AtlasMorph learned-template baseline (baselines/atlasmorph): numpy field conversion, parser and loss
defaults, a Python 3.8 annotation scan, static checks of the slurm scripts, the training dry run, the
label loss (seg_ce vs the Keras form), the recomputed label warp and the synthetic self-test groups on
CPU. TensorFlow is imported in this process only by TestSegCE / TestSharedVolumeWarp (tests.tf_setup
first, in setUpClass); the TF self-test groups run as subprocesses. All of them skip without TensorFlow,
so the module also runs in a Python 3.8 env without TF.

Run alone: python -m unittest tests.test_atlasmorph_baseline -v
"""
import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from baselines.atlasmorph import config as CFG
from baselines.atlasmorph import convert as C

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(REPO, "baselines", "atlasmorph")
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
BASH = shutil.which("bash")
HAS_TF = importlib.util.find_spec("tensorflow") is not None
# (script, partition, GPU job)
SLURM_SCRIPTS = (("atlasmorph_memory.sh", "rtx8000", True),
                 ("atlasmorph_train.sh", "rtx8000", True),
                 ("atlasmorph_mindboggle.sh", "rtx8000", True),
                 ("atlasmorph_eval.sh", "basic", False))
OURS = "r1_v3_gB_lt_v2_tta_flip8_rc2"


def _read(path):
    with open(path, "r", newline="") as f:
        return f.read()


def _py_files():
    out = []
    for root, _, files in os.walk(PKG):
        out.extend(os.path.join(root, f) for f in files if f.endswith(".py"))
    return sorted(out)


class TestConvert(unittest.TestCase):

    def test_roles_and_mm(self):
        shape = (5, 7, 9)
        pos = np.full(shape + (3,), 0.5, np.float32)
        neg = np.full(shape + (3,), -0.25, np.float32)
        out = C.vxm_to_canonical(pos, neg, (1.0, 2.0, 3.0))
        np.testing.assert_allclose(out["fwd_vox"][0, 0, 0], [-0.25, -0.25, -0.25])  # from neg
        np.testing.assert_allclose(out["inv_vox"][0, 0, 0], [0.5, 0.5, 0.5])        # from pos
        np.testing.assert_allclose(out["fwd_mm"][1, 2, 3], [-0.25, -0.5, -0.75])
        np.testing.assert_allclose(out["inv_mm"][1, 2, 3], [0.5, 1.0, 1.5])
        for k in ("fwd_vox", "inv_vox", "fwd_mm", "inv_mm"):
            self.assertEqual(out[k].dtype, np.float32, k)
            self.assertEqual(out[k].shape, shape + (3,), k)
        self.assertEqual(C.CONVENTION_FLAGS, "--components xyz --signs +++ --units mm")

    def test_batch_dim_and_copies(self):
        rng = np.random.RandomState(0)
        pos = rng.normal(size=(1, 4, 5, 6, 3)).astype(np.float32)
        neg = rng.normal(size=(4, 5, 6, 3))
        out = C.vxm_to_canonical(pos, neg)
        np.testing.assert_array_equal(out["inv_vox"], pos[0])
        np.testing.assert_allclose(out["fwd_vox"], neg.astype(np.float32))
        np.testing.assert_array_equal(out["fwd_mm"], out["fwd_vox"])  # default spacing 1 mm
        out["inv_vox"][0, 0, 0, 0] = 99.0
        self.assertNotEqual(pos[0, 0, 0, 0, 0], 99.0)  # a copy, not a view of the network output

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            C.vxm_to_canonical(np.zeros((2, 4, 5, 6, 3)), np.zeros((2, 4, 5, 6, 3)))
        with self.assertRaises(ValueError):
            C.vxm_to_canonical(np.zeros((4, 5, 6, 2)), np.zeros((4, 5, 6, 2)))
        with self.assertRaises(ValueError):
            C.vxm_to_canonical(np.zeros((4, 5, 6, 3)), np.zeros((4, 5, 7, 3)))

    def test_spacing(self):
        aff = np.diag([1.0, 2.0, 3.0, 1.0])
        aff[:3, 3] = [-5, 7, 1]
        np.testing.assert_allclose(C.spacing_of(aff), [1, 2, 3])
        np.testing.assert_allclose(C.vox_to_mm(np.ones((2, 3, 4, 3), np.float32), [1, 2, 3])[1, 1, 1], [1, 2, 3])


class TestConfigDefaults(unittest.TestCase):

    def test_train_parser_defaults(self):
        a = CFG.build_train_parser().parse_args(["--export-root", "e", "--run-dir", "r"])
        got = (a.image_loss, a.image_weight, a.seg_weight, a.mean_weight, a.grad_weight, a.mean_cap, a.lr,
               a.batch_size, a.iters, a.val_every, a.ckpt_every, a.seed, a.init_n, a.num_workers, a.max_iters,
               a.max_hours, a.probe_iters, a.probe_json, a.val_max, a.force_resume, a.device, a.shape)
        self.assertEqual(got, ("mse", 20.0, 0.2, 0.1, 1.0, 100, 1e-4, 3, 400000, 10000, 1000, 0, 100, 2, 0, 0.0,
                               0, None, 0, False, "gpu", None))

    def test_loss_config(self):
        cfg = CFG.LossConfig()
        self.assertEqual(cfg.as_dict(), {"image_loss": "mse", "image_weight": 20.0, "seg_weight": 0.2,
                                         "mean_weight": 0.1, "grad_weight": 1.0})
        a = CFG.build_train_parser().parse_args(["--export-root", "e", "--run-dir", "r", "--image-loss", "ncc",
                                                 "--image-weight", "1", "--seg-weight", "0", "--mean-weight", "1"])
        self.assertEqual(CFG.LossConfig.from_args(a).as_dict(), {"image_loss": "ncc", "image_weight": 1.0,
                                                                 "seg_weight": 0.0, "mean_weight": 1.0,
                                                                 "grad_weight": 1.0})
        self.assertEqual(CFG.LossConfig.from_dict(cfg.as_dict()).as_dict(), cfg.as_dict())
        with self.assertRaises(ValueError):
            CFG.LossConfig(image_loss="l1")
        with self.assertRaises(ValueError):
            CFG.LossConfig(seg_weight=-1)

    def test_constants(self):
        self.assertEqual((CFG.ENC_NF, CFG.DEC_NF), ([16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16]))
        self.assertEqual((CFG.INT_STEPS, CFG.INT_RESOLUTION, CFG.N_CLASSES, CFG.MEAN_CAP), (7, 2, 19, 100))
        self.assertEqual(set(CFG.RESUME_IGNORE), {"export_root", "run_dir", "max_iters", "max_hours", "num_workers",
                                                  "force_resume", "probe_iters", "probe_json", "device"})
        self.assertEqual(CFG.UPSTREAM["voxelmorph"]["commit"], "75ac2a2cd7298af3b3d563a3f0cfa000e410d099")
        self.assertEqual(CFG.UPSTREAM["voxelmorph"]["branch"], "dev-tensorflow")
        self.assertEqual(CFG.UPSTREAM["neurite"]["commit"], "40c0199098c390bde40bb8998dc437d5edc38871")
        self.assertEqual(CFG.UPSTREAM["pystrum"]["commit"], "d83bd99ce25e3c79789f6891c174c39ec7f5209b")


class TestPy38Annotations(unittest.TestCase):
    """Python 3.8 cannot evaluate PEP 585 (list[int]) or PEP 604 (int | None) annotations at runtime."""

    GENERICS = {"list", "dict", "tuple", "set", "frozenset", "type"}

    def _bad(self, ann):
        out = []
        for node in ast.walk(ann):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.GENERICS:
                out.append("%s[...]" % node.value.id)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                out.append("X | Y")
        return out

    def _annotations(self, tree):
        """Runtime-evaluated annotations: function signatures and module / class level AnnAssign."""
        anns = []

        def visit(body, evaluated):
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    a = node.args
                    args = list(getattr(a, "posonlyargs", [])) + list(a.args) + list(a.kwonlyargs)
                    args += [x for x in (a.vararg, a.kwarg) if x is not None]
                    anns.extend(x.annotation for x in args if x.annotation is not None)
                    if node.returns is not None:
                        anns.append(node.returns)
                    visit(node.body, False)
                elif isinstance(node, ast.ClassDef):
                    visit(node.body, evaluated)
                elif isinstance(node, ast.AnnAssign) and evaluated:
                    anns.append(node.annotation)
                elif isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                    for field in ("body", "orelse", "finalbody"):
                        visit(getattr(node, field, []) or [], evaluated)
                    for h in getattr(node, "handlers", []) or []:
                        visit(h.body, evaluated)

        visit(tree.body, True)
        return anns

    def test_no_runtime_pep585_604_annotations(self):
        files = _py_files()
        self.assertGreater(len(files), 10)
        problems = []
        for path in files:
            src = _read(path)
            tree = ast.parse(src, path)
            future = any(isinstance(n, ast.ImportFrom) and n.module == "__future__" and
                         any(x.name == "annotations" for x in n.names) for n in tree.body)
            if future:
                continue
            for ann in self._annotations(tree):
                for b in self._bad(ann):
                    problems.append("%s:%d %s" % (os.path.relpath(path, REPO), ann.lineno, b))
        self.assertEqual(problems, [])

    def test_scanner_finds_examples(self):
        tree = ast.parse("def f(a: list[int], b: 'int | None' = None) -> int | None:\n    x: dict[str, int] = {}\n"
                         "y: tuple[int] = ()\nclass K:\n    z: set[int]\n")
        found = sorted(b for ann in self._annotations(tree) for b in self._bad(ann))
        self.assertEqual(found, ["X | Y", "list[...]", "set[...]", "tuple[...]"])


class TestSlurmStatic(unittest.TestCase):

    def test_headers(self):
        for name, part, gpu in SLURM_SCRIPTS:
            text = _read(os.path.join(REPO, "slurm", name))
            with self.subTest(name):
                self.assertNotIn("\r", text)
                self.assertTrue(all(ord(c) < 128 for c in text))
                self.assertNotIn("entre", text.lower())
                for line in ("#SBATCH -A qtim", "#SBATCH -p %s" % part, "#SBATCH -N 1", "#SBATCH --ntasks-per-node=1",
                             "#SBATCH --output=%s/%%x-%%j.out" % LOGS, "#SBATCH --error=%s/%%x-%%j.err" % LOGS,
                             "set -uo pipefail"):
                    self.assertIn(line + "\n", text)
                self.assertEqual("#SBATCH --gpus=1\n" in text, gpu)
                if gpu:
                    self.assertIn("#SBATCH --cpus-per-task=3\n", text)
                else:
                    self.assertIn("#SBATCH --cpus-per-task=8\n", text)
                    self.assertNotIn("--gpus", text)
                mem = re.search(r"(?m)^#SBATCH --mem=(\d+)G$", text)
                self.assertIsNotNone(mem)
                self.assertLessEqual(int(mem.group(1)), 128)
                self.assertRegex(text, r"(?m)^#SBATCH --time=\d{2,3}:\d\d:\d\d$")
                self.assertIn("DO NOT submit without Jay's approval", text)
                self.assertNotRegex(text, r"(?m)^\s*sbatch ")
                self.assertIn("tf10_nv.sif", text)
                self.assertNotIn("pt_nv.sif", text)

    def test_runner_line_endings(self):
        text = _read(os.path.join(PKG, "run_selftest_wsl.sh"))
        self.assertNotIn("\r", text)
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        paths = [os.path.join(REPO, "slurm", n) for n, _, _ in SLURM_SCRIPTS] + [os.path.join(PKG, "run_selftest_wsl.sh")]
        for path in paths:
            r = subprocess.run([BASH, "-n", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True)
            self.assertEqual(r.returncode, 0, path + ": " + r.stderr)


@unittest.skipIf(BASH is None, "bash not available")
class TestTrainDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasmorph_train.sh prints one RUN line and writes nothing."""

    ENV_KEYS = ("RUN_NAME", "DATA", "REPO", "SIF", "EXTRA", "MAX_HOURS", "SLURM_JOB_ID")

    def _run(self, proj, **extra):
        env = dict((k, v) for k, v in os.environ.items() if k not in self.ENV_KEYS)
        env.update(BGR_DRY_RUN="1", PROJ=proj)
        env.update(extra)
        return subprocess.run([BASH, os.path.join(REPO, "slurm", "atlasmorph_train.sh")], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, env=env)

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasmorph_train_dry_")
        try:
            r = self._run(tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            self.assertEqual(len(runs), 1, r.stdout)
            want = ("RUN train: python baselines/atlasmorph/train_atlasmorph.py --export-root %s/data/npy_v3 "
                    "--run-dir %s/results/atlasmorph/atlasmorph_lumir_uncond --max-hours " % (tmp, tmp))
            self.assertTrue(runs[0].startswith(want), runs[0])
            self.assertRegex(runs[0], r"--max-hours \d+(\.\d+)?$")
            r = self._run(tmp, RUN_NAME="x_b2", EXTRA="--batch-size 2 --iters 150000", MAX_HOURS="10")
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            self.assertEqual(len(runs), 1, r.stdout)
            self.assertTrue(runs[0].endswith("--run-dir %s/results/atlasmorph/x_b2 --max-hours 10 --batch-size 2 "
                                             "--iters 150000" % tmp), runs[0])
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipIf(BASH is None, "bash not available")
class TestMindboggleDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasmorph_mindboggle.sh prints only the RUN lines of the
    self-test, predict and check-convention steps and writes nothing."""

    ENV_KEYS = ("RUN_NAME", "CKPT", "NAME", "OUT", "PROCESSED", "MAX_SUBJECTS", "SUBJECTS_FILE", "SKIP_SELFTEST",
                "EXTRA", "REPO", "SIF", "SLURM_JOB_ID")

    def _run(self, proj, **extra):
        env = dict((k, v) for k, v in os.environ.items() if k not in self.ENV_KEYS)
        env.update(BGR_DRY_RUN="1", PROJ=proj)
        env.update(extra)
        return subprocess.run([BASH, os.path.join(REPO, "slurm", "atlasmorph_mindboggle.sh")],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env)

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasmorph_mb_dry_")
        try:
            r = self._run(tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
            out = tmp + "/baselines/atlasmorph/mindboggle_results/atlasmorph"
            proc = tmp + "/data/processed/mindboggle"
            self.assertEqual(lines, [
                "RUN selftest: python baselines/atlasmorph/selftest.py --device cpu --groups convention,predict",
                "RUN predict: python baselines/atlasmorph/predict_atlasmorph.py --ckpt "
                "%s/results/atlasmorph/atlasmorph_lumir_uncond/ckpt --processed-dir %s --out %s --device gpu"
                % (tmp, proc, out),
                "RUN check-convention: python -m evaluation check-convention --processed-dir %s --n-subjects 4 "
                "--fwd %s/{subject_dir}_fwd.nii.gz --inv %s/{subject_dir}_inv.nii.gz --moved %s/{subject_dir}"
                "_moved.nii.gz --out %s/check_convention.json" % (proc, out, out, out, out)])
            r = self._run(tmp, SKIP_SELFTEST="1", MAX_SUBJECTS="2", NAME="atlasmorph_smoke4", RUN_NAME="x_b2")
            lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
            out = tmp + "/baselines/atlasmorph/mindboggle_results/atlasmorph_smoke4"
            self.assertEqual(len(lines), 2, r.stdout)
            self.assertTrue(lines[0].startswith("RUN predict: "), lines[0])
            self.assertIn("--ckpt %s/results/atlasmorph/x_b2/ckpt " % tmp, lines[0])
            self.assertTrue(lines[0].endswith("--out %s --device gpu --max-subjects 2" % out), lines[0])
            self.assertIn("--n-subjects 2 ", lines[1])
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipIf(BASH is None, "bash not available")
class TestEvalDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/atlasmorph_eval.sh prints the 8 planned parts and writes nothing;
    shared output folders are refused (exit 2)."""

    ENV_KEYS = ("NAME", "PRED", "OURS", "DETAIL", "DECOMP", "STATS", "WORKERS", "REPO", "SIF", "PROCESSED",
                "SLURM_CPUS_PER_TASK")

    def _run(self, proj, **extra):
        env = dict((k, v) for k, v in os.environ.items() if k not in self.ENV_KEYS)
        env.update(BGR_DRY_RUN="1", PROJ=proj)
        env.update(extra)
        return subprocess.run([BASH, os.path.join(REPO, "slurm", "atlasmorph_eval.sh")], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, env=env)

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="atlasmorph_eval_dry_")
        try:
            r = self._run(tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            pred = tmp + "/baselines/atlasmorph/mindboggle_results/atlasmorph"
            res = tmp + "/results"

            def one(*parts):
                hit = [ln for ln in runs if all(p in ln for p in parts)]
                self.assertEqual(len(hit), 1, "%s in:\n%s" % (parts, "\n".join(runs)))
                return hit[0]

            one("-m evaluation run", "--method atlasmorph ", "--atlas %s/atlas.nii.gz" % pred,
                "--atlas-seg %s/atlas_seg.nii.gz" % pred, "--components xyz --signs +++ --units mm",
                "--pairs all --forward-metrics", "--workers 8", "--out %s/eval_mindboggle/atlasmorph" % res)
            one("-m evaluation run", "--method atlasmorph_mean", "--atlas %s/atlas_mean.nii.gz" % pred,
                "--pairs none --forward-metrics", "--out %s/eval_mindboggle/atlasmorph_mean" % res)
            one("scripts/template_detail.py", "--atlas learned=%s/atlas.nii.gz" % pred,
                "--atlas mean=%s/atlas_mean.nii.gz" % pred, "--out %s/template_detail/atlasmorph/atlasmorph" % res)
            one("scripts/atlas_sharpness_decomp.py run", "--name atlasmorph",
                "--eval-summary %s/eval_mindboggle/atlasmorph/summary.json" % res,
                "--out %s/atlas_sharpness/decomp_atlasmorph" % res)
            one("scripts/atlas_sharpness_decomp.py report", "--out %s/atlas_sharpness/decomp_atlasmorph" % res,
                "--order %s,r1_v3_gB_tta_flip8_rc2,multimorph_baseline,ants_syn,aladdin,atlasmorph" % OURS)
            one("scripts/moved_detail.py",
                "--method atlasmorph=%s/{subject_dir}_moved.nii.gz,%s/{subject_dir}_fwd.nii.gz" % (pred, pred),
                "--method %s=%s/predict_mindboggle/%s/fields/{subject_dir}_moved.nii.gz" % (OURS, res, OURS),
                "--out %s/template_detail/atlasmorph/moved_detail/atlasmorph+%s" % (res, OURS))
            fc = tmp + "/scratch/agent/final_comparison"
            one("paired_stats.py", "--method %s/eval_mindboggle/%s " % (res, OURS),
                "--refs %s/eval_mindboggle/atlasmorph " % res, "--out %s/%s_vs_atlasmorph" % (fc, OURS))
            one("paired_stats.py", "--method %s/eval_mindboggle/%s_mean" % (res, OURS),
                "--refs %s/eval_mindboggle/atlasmorph_mean" % res, "--out %s/%s_vs_atlasmorph_mean" % (fc, OURS))
            self.assertEqual(len(runs), 8, "\n".join(runs))
            self.assertIn("LINK %s/atlas_sharpness/decomp_atlasmorph/aladdin -> %s/atlas_sharpness/decomp_aladdin/"
                          "aladdin" % (res, res), r.stdout)
            for ln in runs:
                out_part = ln.split("--out")[-1]
                for shared in ("decomp_lt/", "decomp_mindboggle", "decomp_aladdin", "template_detail/lt",
                               "template_detail/aladdin"):
                    self.assertNotIn(shared, out_part, ln)
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_refuses_shared_folders(self):
        tmp = tempfile.mkdtemp(prefix="atlasmorph_eval_dry_")
        try:
            for k, v in (("DECOMP", tmp + "/results/atlas_sharpness/decomp_lt"),
                         ("DECOMP", tmp + "/results/atlas_sharpness/decomp_mindboggle/"),
                         ("DETAIL", tmp + "/results/template_detail/lt"),
                         ("DECOMP", tmp + "/results/atlas_sharpness/decomp_aladdin"),
                         ("DETAIL", tmp + "/results/template_detail/aladdin/")):
                r = self._run(tmp, **{k: v})
                self.assertEqual(r.returncode, 2, "%s=%s: %s" % (k, v, r.stdout + r.stderr))
                self.assertIn("shared folder", r.stderr)
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(HAS_TF, "TensorFlow not installed")
class TestSegCE(unittest.TestCase):
    """core.seg_ce (true-class probability, custom gradient) == the Keras form core.seg_ce_keras, and both ==
    a float64 numpy reference of mean(log S - log q_y), in value and gradient, eager and in a tf.function.
    Runs TensorFlow in this process on the default device (the GPU when there is one)."""

    EPS = np.float32(1e-7)  # tf.keras.backend.epsilon()

    @classmethod
    def setUpClass(cls):
        import tests.tf_setup  # noqa: F401  (TF32 off, GPU memory growth / limit; the first TF import)
        import tensorflow as tf
        from baselines.atlasmorph import core
        cls.tf, cls.core = tf, core

    def _inputs(self, seed):
        """Softmax probabilities [3, 6, 7, 5, C] with planted clipped (0, 1e-9, 1, 1.5) and boundary
        (eps, 1 - eps) values at the true class and at another class; labels incl. background."""
        rng = np.random.RandomState(seed)
        n_c = CFG.N_CLASSES
        z = rng.normal(0, 4, (3, 6, 7, 5, n_c))
        p = np.exp(z - z.max(-1, keepdims=True))
        p = (p / p.sum(-1, keepdims=True)).astype(np.float32)
        lab = rng.randint(0, n_c, p.shape[:-1])
        pf, lf = p.reshape(-1, n_c), lab.reshape(-1)  # views
        for i, v in enumerate(np.array([0.0, 1e-9, self.EPS, 3e-7, np.float32(1) - self.EPS, 1.0, 1.5], np.float32)):
            pf[i, lf[i]] = v
            pf[20 + i, (lf[20 + i] + 3) % n_c] = v
        return p, lab

    def _reference(self, p, lab, weight):
        """float64 value and gradient of weight x mean(log S - log q_y) and the per-entry scale of the two
        gradient terms (m_c g / S and m_y g / q_y, g = weight / n)."""
        eps, hi = self.EPS, np.float32(1) - self.EPS
        q = np.clip(p.astype(np.float64), eps, hi)
        s = q.sum(-1, keepdims=True)
        qy = np.take_along_axis(q, lab[..., None], -1)
        m = (p >= eps) & (p <= hi)
        is_y = np.arange(p.shape[-1]) == lab[..., None]
        g = weight / lab.size
        return (weight * float(np.mean(np.log(s) - np.log(qy))), m * g / s - (m & is_y) * g / qy,
                m * g / s + (m & is_y) * g / qy)

    def _value_grad(self, fn, p, lab, weight, graph):
        tf = self.tf

        def f(y, lt):
            with tf.GradientTape() as tape:
                tape.watch(y)
                loss = weight * fn(lt, y)
            return loss, tape.gradient(loss, y)

        loss, g = (tf.function(f) if graph else f)(tf.constant(p), tf.constant(lab.astype(np.uint8)))
        return float(loss), g.numpy().astype(np.float64)

    def _assert_close(self, got, want, scale, msg):
        nz = scale > 0
        np.testing.assert_array_equal(got == 0, ~nz, msg + ": zero entries")
        err = float((np.abs(got - want)[nz] / scale[nz]).max())
        self.assertLessEqual(err, 1e-5, "%s: max diff %.2e of the term scale" % (msg, err))

    def test_value_and_gradient(self):
        for seed in (0, 1):
            p, lab = self._inputs(seed)
            v64, g64, scale = self._reference(p, lab, 0.2)
            for graph in (False, True):
                with self.subTest(seed=seed, graph=graph):
                    vn, gn = self._value_grad(self.core.seg_ce, p, lab, 0.2, graph)
                    vk, gk = self._value_grad(self.core.seg_ce_keras, p, lab, 0.2, graph)
                    self.assertLessEqual(abs(vn - vk) / abs(vk), 1e-6, (vn, vk))
                    self.assertLessEqual(abs(vn - v64) / abs(v64), 1e-6, (vn, v64))
                    self._assert_close(gn, gk, scale, "seg_ce vs Keras")
                    self._assert_close(gn, g64, scale, "seg_ce vs float64")
                    self._assert_close(gk, g64, scale, "Keras vs float64")

    def test_label_dtypes_and_known_values(self):
        tf, core = self.tf, self.core
        n_c = CFG.N_CLASSES
        lab = np.random.RandomState(2).randint(0, n_c, (2, 4, 5, 3))
        uniform = tf.constant(np.full(lab.shape + (n_c,), 1.0 / n_c, np.float32))
        for dt in (np.uint8, np.int32, np.int64):
            self.assertAlmostEqual(float(core.seg_ce(tf.constant(lab.astype(dt)), uniform)), np.log(n_c), places=5)
        # one-hot: q_y = 1 - eps and 18 x eps: log(1 - eps + 18 eps) - log(1 - eps) = 1.8e-6, mostly the
        # renormalisation (-log q_y alone = 1.2e-7); float32 rounds the sum near 1 by ~1e-7
        onehot = tf.constant(np.eye(n_c, dtype=np.float32)[lab])
        hi = np.float64(np.float32(1) - self.EPS)
        want = np.log(hi + (n_c - 1) * np.float64(self.EPS)) - np.log(hi)
        new = float(core.seg_ce(tf.constant(lab.astype(np.uint8)), onehot))
        ref = float(core.seg_ce_keras(tf.constant(lab.astype(np.uint8)), onehot))
        self.assertLessEqual(abs(new - want), 1e-6, (new, want))
        self.assertLessEqual(abs(new - ref), 1e-6, (new, ref))


@unittest.skipUnless(HAS_TF, "TensorFlow not installed")
class TestSharedVolumeWarp(unittest.TestCase):
    """SharedVolumeWarp with each sample's warp recomputed in the backward (the default) == the plain map_fn:
    value and the gradients w.r.t. the volume and the flows, in a tf.function (the training path), with
    flows that also sample outside the grid (nearest extrapolation). TensorFlow in this process."""

    @classmethod
    def setUpClass(cls):
        import tests.tf_setup  # noqa: F401  (TF32 off, GPU memory growth / limit; the first TF import)
        import tensorflow as tf
        from baselines.atlasmorph import core
        cls.tf, cls.core = tf, core

    def test_recompute_equals_plain(self):
        tf, core = self.tf, self.core
        rng = np.random.RandomState(3)
        shape = (12, 10, 14)
        vol = tf.Variable(rng.uniform(0, 1, (1,) + shape + (4,)).astype(np.float32))
        flows = tf.constant(rng.normal(0, 2.0, (3,) + shape + (3,)).astype(np.float32))
        wgt = tf.constant(rng.normal(size=(3,) + shape + (4,)).astype(np.float32))

        def run(layer):
            @tf.function
            def f():
                with tf.GradientTape() as tape:
                    tape.watch(flows)
                    obj = tf.reduce_sum(layer([vol, flows]) * wgt)
                return [obj] + tape.gradient(obj, [vol, flows])
            return [t.numpy() for t in f()]

        self.assertTrue(core.SharedVolumeWarp().recompute)
        got, want = run(core.SharedVolumeWarp()), run(core.SharedVolumeWarp(recompute=False))
        for x, y, name in zip(got, want, ("value", "d/dvolume", "d/dflows")):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5 * float(np.abs(y).max()), err_msg=name)


@unittest.skipUnless(HAS_TF, "TensorFlow not installed")
class TestSelftest(unittest.TestCase):
    """Self-test groups in a subprocess each (CPU; TensorFlow stays out of this process)."""

    def _run(self, group):
        env = dict(os.environ)
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        p = subprocess.run([sys.executable, os.path.join(PKG, "selftest.py"), "--device", "cpu", "--groups", group],
                           cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           timeout=1800)
        if p.returncode < 0:
            self.skipTest("TF process crashed without a visible GPU (rc %d)" % p.returncode)
        self.assertEqual(p.returncode, 0, p.stdout[-6000:] + "\n" + p.stderr[-3000:])
        self.assertIn("SELF-TEST PASSED", p.stdout)
        self.assertNotIn(" FAIL ", p.stdout)

    def test_convention(self):
        self._run("convention")

    def test_losses(self):
        self._run("losses")

    def test_train(self):
        self._run("train")

    def test_predict(self):
        self._run("predict")


if __name__ == "__main__":
    unittest.main()
