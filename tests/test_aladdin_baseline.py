"""Aladdin learned-template baseline (baselines/aladdin): numpy field conversion, static checks of
the slurm scripts, and the synthetic self-test groups on CPU (skipped without PyTorch). No
TensorFlow import.

Run alone: python -m unittest tests.test_aladdin_baseline -v
"""
import contextlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from baselines.aladdin import convert as C

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
BASH = shutil.which("bash")
HAS_TORCH = importlib.util.find_spec("torch") is not None
# (script, partition, GPU job)
SLURM_SCRIPTS = (("aladdin_memory.sh", "rtx8000", True),
                 ("aladdin_train.sh", "rtx8000", True),
                 ("aladdin_mindboggle.sh", "rtx8000", True),
                 ("aladdin_finetune.sh", "rtx8000", True),
                 ("aladdin_eval.sh", "basic", False))


def _read(path):
    with open(path, "r", newline="") as f:
        return f.read()


class TestConvert(unittest.TestCase):

    def test_round_trip(self):
        rng = np.random.RandomState(0)
        flow = rng.normal(0, 0.1, (3, 5, 7, 9)).astype(np.float32)
        vox = C.flow_to_vox(flow, (5, 7, 9))
        self.assertEqual(vox.shape, (5, 7, 9, 3))
        self.assertEqual(vox.dtype, np.float32)
        np.testing.assert_allclose(C.vox_to_flow(vox), flow, atol=1e-6)
        np.testing.assert_allclose(C.flow_to_vox(flow[None]), vox)  # leading batch of 1

    def test_known_values(self):
        flow = np.ones((3, 5, 7, 9), np.float32) * np.array([0.5, -1.0, 0.25], np.float32)[:, None, None, None]
        vox = C.flow_to_vox(flow, (5, 7, 9))
        # (n - 1) / 2 = 2, 3, 4 voxels per normalised unit along array axes 0, 1, 2
        np.testing.assert_allclose(vox[2, 3, 4], [1.0, -3.0, 1.0])
        m = C.norm_to_vox_matrix((5, 7, 9))
        np.testing.assert_allclose(m @ [-1, -1, -1, 1], [0, 0, 0, 1])
        np.testing.assert_allclose(m @ [1, 1, 1, 1], [4, 6, 8, 1])
        np.testing.assert_allclose(m @ [0, 0, 0, 1], [2, 3, 4, 1])

    def test_mm_and_spacing(self):
        aff = np.diag([1.0, 2.0, 3.0, 1.0])
        aff[:3, 3] = [-5, 7, 1]
        sp = C.spacing_of(aff)
        np.testing.assert_allclose(sp, [1, 2, 3])
        vox = np.ones((2, 3, 4, 3), np.float32)
        np.testing.assert_allclose(C.vox_to_mm(vox, sp)[1, 1, 1], [1, 2, 3])

    def test_roles(self):
        shape = (5, 7, 9)
        pos = np.full((1, 3) + shape, 0.5, np.float32)
        neg = np.full((1, 3) + shape, -0.25, np.float32)
        out = C.aladdin_to_canonical(pos, neg, shape, (1.0, 2.0, 3.0))
        np.testing.assert_allclose(out["fwd_vox"][0, 0, 0], [-0.5, -0.75, -1.0])  # from neg
        np.testing.assert_allclose(out["inv_vox"][0, 0, 0], [1.0, 1.5, 2.0])      # from pos
        np.testing.assert_allclose(out["fwd_mm"][0, 0, 0], [-0.5, -1.5, -3.0])
        np.testing.assert_allclose(out["inv_mm"][0, 0, 0], [1.0, 3.0, 6.0])
        self.assertEqual(C.CONVENTION_FLAGS, "--components xyz --signs +++ --units mm")

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            C.flow_to_vox(np.zeros((3, 5, 7, 9)), (5, 7, 8))
        with self.assertRaises(ValueError):
            C.flow_to_vox(np.zeros((2, 3, 5, 7, 9)))
        with self.assertRaises(ValueError):
            C.vox_to_flow(np.zeros((5, 7, 9, 2)))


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
                mem = re.search(r"(?m)^#SBATCH --mem=(\d+)G$", text)
                self.assertIsNotNone(mem)
                self.assertLessEqual(int(mem.group(1)), 128)
                self.assertRegex(text, r"(?m)^#SBATCH --time=\d{2,3}:\d\d:\d\d$")
                self.assertIn("DO NOT submit without Jay's approval", text)
                self.assertNotRegex(text, r"(?m)^\s*sbatch ")
                self.assertIn("pt_nv.sif" if gpu else "tf10_nv.sif", text)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        for name, _, _ in SLURM_SCRIPTS:
            path = os.path.join(REPO, "slurm", name)
            r = subprocess.run([BASH, "-n", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True)
            self.assertEqual(r.returncode, 0, name + ": " + r.stderr)


@unittest.skipIf(BASH is None, "bash not available")
class TestEvalDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/aladdin_eval.sh prints the planned parts, writes nothing."""

    ENV_KEYS = ("NAME", "PRED", "OURS", "DETAIL", "DECOMP", "STATS", "WORKERS", "REPO", "SIF", "PROCESSED",
                "SLURM_CPUS_PER_TASK")

    def _run(self, proj, **extra):
        env = {k: v for k, v in os.environ.items() if k not in self.ENV_KEYS}
        env.update(BGR_DRY_RUN="1", PROJ=proj)
        env.update(extra)
        return subprocess.run([BASH, os.path.join(REPO, "slurm", "aladdin_eval.sh")], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, env=env)

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="aladdin_eval_dry_")
        try:
            r = self._run(tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            pred = tmp + "/baselines/aladdin/mindboggle_results/aladdin"
            res = tmp + "/results"
            ours = "r1_v3_gB_lt_v2_tta_flip8_rc2"

            def one(*parts):
                hit = [ln for ln in runs if all(p in ln for p in parts)]
                self.assertEqual(len(hit), 1, "%s in:\n%s" % (parts, "\n".join(runs)))
                return hit[0]

            one("-m evaluation run", "--method aladdin ", "--atlas %s/atlas.nii.gz" % pred,
                "--atlas-seg %s/atlas_seg.nii.gz" % pred, "--components xyz --signs +++ --units mm",
                "--pairs all --forward-metrics", "--workers 8", "--out %s/eval_mindboggle/aladdin" % res)
            one("-m evaluation run", "--method aladdin_mean", "--atlas %s/atlas_mean.nii.gz" % pred,
                "--pairs none --forward-metrics", "--out %s/eval_mindboggle/aladdin_mean" % res)
            one("scripts/template_detail.py", "--atlas learned=%s/atlas.nii.gz" % pred,
                "--atlas mean=%s/atlas_mean.nii.gz" % pred, "--out %s/template_detail/aladdin/aladdin" % res)
            one("scripts/atlas_sharpness_decomp.py run", "--name aladdin",
                "--eval-summary %s/eval_mindboggle/aladdin/summary.json" % res,
                "--out %s/atlas_sharpness/decomp_aladdin" % res)
            one("scripts/atlas_sharpness_decomp.py report", "--out %s/atlas_sharpness/decomp_aladdin" % res,
                "--order %s,r1_v3_gB_tta_flip8_rc2,multimorph_baseline,ants_syn,aladdin" % ours)
            one("scripts/moved_detail.py", "--method aladdin=%s/{subject_dir}_moved.nii.gz,%s/{subject_dir}_fwd.nii.gz"
                % (pred, pred), "--method %s=%s/predict_mindboggle/%s/fields/{subject_dir}_moved.nii.gz" % (ours, res, ours))
            fc = tmp + "/scratch/agent/final_comparison"
            one("paired_stats.py", "--method %s/eval_mindboggle/%s " % (res, ours),
                "--refs %s/eval_mindboggle/aladdin " % res, "--out %s/%s_vs_aladdin" % (fc, ours))
            one("paired_stats.py", "--method %s/eval_mindboggle/%s_mean" % (res, ours),
                "--refs %s/eval_mindboggle/aladdin_mean" % res, "--out %s/%s_vs_aladdin_mean" % (fc, ours))
            self.assertEqual(len(runs), 8, "\n".join(runs))
            for ln in runs:
                self.assertNotIn("decomp_lt/", ln.split("--out")[-1])
                self.assertNotIn("template_detail/lt", ln)
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_refuses_shared_folders(self):
        tmp = tempfile.mkdtemp(prefix="aladdin_eval_dry_")
        try:
            for k, v in (("DECOMP", tmp + "/results/atlas_sharpness/decomp_lt"),
                         ("DECOMP", tmp + "/results/atlas_sharpness/decomp_mindboggle/"),
                         ("DETAIL", tmp + "/results/template_detail/lt")):
                r = self._run(tmp, **{k: v})
                self.assertEqual(r.returncode, 2, "%s=%s: %s" % (k, v, r.stdout + r.stderr))
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipIf(BASH is None, "bash not available")
class TestFinetuneDryRun(unittest.TestCase):
    """BGR_DRY_RUN=1 PROJ=<tmp> bash slurm/aladdin_finetune.sh prints the planned runs, writes nothing,
    and refuses an existing output folder."""

    ENV_KEYS = ("SRC_RUN", "SRC_CKPT", "RUN_NAME", "OUT", "PROCESSED", "SUBJECTS_FILE", "MAX_SUBJECTS", "ITERS", "K",
                "SKIP_SELFTEST", "EXTRA", "REPO", "SIF")

    def _run(self, proj, **extra):
        env = {k: v for k, v in os.environ.items() if k not in self.ENV_KEYS}
        env.update(BGR_DRY_RUN="1", PROJ=proj)
        env.update(extra)
        return subprocess.run([BASH, os.path.join(REPO, "slurm", "aladdin_finetune.sh")], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, env=env)

    def test_dry_run(self):
        tmp = tempfile.mkdtemp(prefix="aladdin_ft_dry_")
        try:
            r = self._run(tmp)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            self.assertEqual(len(runs), 2, r.stdout)
            self.assertIn("selftest.py --device cpu --groups finetune", runs[0])
            want = ("baselines/aladdin/finetune_aladdin.py --ckpt %s/results/aladdin/aladdin_lumir_ncc/ckpt/last.pt "
                    "--processed-dir %s/data/processed/mindboggle --out %s/results/aladdin/aladdin_lumir_ncc_ft_mindboggle "
                    "--iters 1500 --iters-per-atlas-update 25 --device cuda" % (tmp, tmp, tmp))
            self.assertTrue(runs[1].endswith(want), runs[1])
            r = self._run(tmp, SKIP_SELFTEST="1", ITERS="50", MAX_SUBJECTS="8", EXTRA="--adam-state fresh",
                          RUN_NAME="x_smoke")
            runs = [ln for ln in r.stdout.splitlines() if ln.startswith("RUN ")]
            self.assertEqual(len(runs), 1, r.stdout)
            self.assertIn("--out %s/results/aladdin/x_smoke --iters 50 " % tmp, runs[0])
            self.assertTrue(runs[0].endswith("--max-subjects 8 --adam-state fresh"), runs[0])
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_refuses_existing_output(self):
        tmp = tempfile.mkdtemp(prefix="aladdin_ft_dry_")
        try:
            out = os.path.join(tmp, "results", "aladdin", "aladdin_lumir_ncc_ft_mindboggle")
            os.makedirs(out)
            r = self._run(tmp)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("refusing to overwrite", r.stderr)
            self.assertEqual(os.listdir(out), [])
            for k, v in (("ITERS", "abc"), ("K", "0")):
                self.assertEqual(self._run(tmp, RUN_NAME="new", **{k: v}).returncode, 2, k)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestSelftest(unittest.TestCase):

    def _run(self, *groups):
        from baselines.aladdin import selftest
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = selftest.run_groups(groups, device="cpu")
        out = buf.getvalue()
        self.assertTrue(ok, out)
        self.assertNotIn(" FAIL ", out)

    def test_convention(self):
        self._run("convention")

    def test_losses(self):
        self._run("losses")

    def test_train(self):
        self._run("train")

    def test_predict(self):
        self._run("predict")

    def test_finetune(self):
        self._run("finetune")

    def test_finetune_defaults(self):
        from baselines.aladdin import finetune_aladdin
        a = finetune_aladdin.build_parser().parse_args(["--ckpt", "c", "--processed-dir", "p", "--out", "o"])
        self.assertEqual((a.iters, a.iters_per_atlas_update, a.adam_state, a.seed, a.monitor_every_updates,
                          a.monitor_max), (1500, 25, "reuse", 2021, 10, 16))
        # None = taken from the source checkpoint's run
        for k in ("lr", "atlas_lr", "atlas_smooth", "sim_loss", "sim_factor", "reg_factor", "image_pair_sim_factor",
                  "atlas_pair_sim_factor", "batch_size", "deterministic", "amp", "grad_ckpt"):
            self.assertIsNone(getattr(a, k), k)

    def test_train_defaults(self):
        from baselines.aladdin import train_aladdin
        a = train_aladdin.build_parser().parse_args(["--export-root", "e", "--run-dir", "r"])
        got = (a.sim_loss, a.sim_factor, a.reg_factor, a.image_pair_sim_factor, a.atlas_pair_sim_factor, a.lr,
               a.atlas_lr, a.atlas_smooth, a.batch_size, a.iters_per_atlas_update, a.atlas_updates,
               a.val_every_updates, a.ckpt_every_updates, a.seed, a.deterministic, a.amp, a.grad_ckpt)
        self.assertEqual(got, ("NCC", 0.3, 1000.0, 0.15, 0.0, 1e-4, 1e4, 0.1, 2, 177, 500, 10, 10, 2021, True,
                               False, False))


if __name__ == "__main__":
    unittest.main()
