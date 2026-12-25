"""FreeSurfer mri_robust_template baseline: baselines/robust_template/run_robust_template.py (LTA
parsing, the transform convention, the patient-level mode, the self-test) and
slurm/robust_template_miriad.sh. FreeSurfer is not installed locally: the binary is replaced by a
numpy stand-in (tests/robust_template_mock.py) that writes FreeSurfer's file formats with its
documented conventions and can inject convention errors. Stdlib + numpy / scipy / nibabel only (no
TF); the bash parts are skipped when bash is missing.

Run alone: python -m unittest tests.test_robust_template_baseline -v
"""
import ast
import contextlib
import io
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import unittest

import nibabel as nib
import numpy as np

from baselines.robust_template import run_robust_template as RT
from evaluation import fields as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOCK = os.path.join(REPO, "tests", "robust_template_mock.py")
SCRIPT = os.path.join(REPO, "slurm", "robust_template_miriad.sh")
WRAPPER = os.path.join(REPO, "baselines", "robust_template", "run_robust_template.py")
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
SIF = "/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif"
BASH = shutil.which("bash")
SH = shutil.which("sh")

# An LTA as FreeSurfer writes it (LTAwriteEx layout): conformed LIA 256^3 volumes, small rigid map.
FS_LTA = """# transform file /data/tp1_to_template.lta
# created by someone on Tue Mar 12 10:00:00 2026

type      = 1 # LINEAR_RAS_TO_RAS
nxforms   = 1
mean      = 0.0000 0.0000 0.0000
sigma     = 1.0000
1 4 4
9.999573230743408e-01 -8.738604374229908e-03 2.891016472131014e-03 1.004934310913086e+00
8.737426437437534e-03 9.999614953994751e-01 4.204292083159089e-04 -2.102798461914062e+00
-2.894556708633900e-03 -3.951638063881546e-04 9.999957680702209e-01 5.213317871093750e-01
0.000000000000000e+00 0.000000000000000e+00 0.000000000000000e+00 1.000000000000000e+00
src volume info
valid = 1  # volume info valid
filename = /data/tp1.mgz
volume = 256 256 256
voxelsize = 1.000000000000000e+00 1.000000000000000e+00 1.000000000000000e+00
xras   = -1.000000000000000e+00 0.000000000000000e+00 0.000000000000000e+00
yras   = 0.000000000000000e+00 0.000000000000000e+00 -1.000000000000000e+00
zras   = 0.000000000000000e+00 1.000000000000000e+00 0.000000000000000e+00
cras   = 5.373077392578125e+00 1.851837158203125e+01 3.009475708007812e+01
dst volume info
valid = 1  # volume info valid
filename = /data/template.mgz
volume = 256 256 256
voxelsize = 1.000000000000000e+00 1.000000000000000e+00 1.000000000000000e+00
xras   = -1.000000000000000e+00 0.000000000000000e+00 0.000000000000000e+00
yras   = 0.000000000000000e+00 0.000000000000000e+00 -1.000000000000000e+00
zras   = 0.000000000000000e+00 1.000000000000000e+00 0.000000000000000e+00
cras   = 4.871887207031250e+00 1.908447265625000e+01 3.066632080078125e+01
subject subject-unknown
fscale 0.100000
"""


def _rotation(rng, deg):
    return RT._rotation(np.deg2rad(rng.uniform(-deg, deg, 3)))


def _affine(rng, shape, oblique=True):
    """A voxel -> world affine: rotation (oblique), anisotropic voxels, offset."""
    a = np.eye(4)
    a[:3, :3] = (_rotation(rng, 30) if oblique else np.eye(3)) @ np.diag(rng.uniform(0.8, 1.6, 3))
    a[:3, 3] = rng.uniform(-90, 90, 3)
    return a


def make_fs_home(root):
    """A FreeSurfer home whose bin/mri_robust_template runs the numpy stand-in."""
    b = os.path.join(root, "bin")
    os.makedirs(b)
    p = os.path.join(b, "mri_robust_template")
    with open(p, "w") as f:
        f.write("#!/bin/sh\nexec %s %s \"$@\"\n" % (shlex.quote(sys.executable), shlex.quote(MOCK)))
    os.chmod(p, 0o755)
    return root


@contextlib.contextmanager
def env_vars(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class TestLTA(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rt_lta_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_parse_freesurfer_lta(self):
        p = os.path.join(self.tmp, "fs.lta")
        with open(p, "w") as f:
            f.write(FS_LTA)
        lta = RT.read_lta(p)
        self.assertEqual(lta["type"], RT.LTA_RAS2RAS)
        self.assertAlmostEqual(lta["matrix"][0, 3], 1.004934310913086)
        self.assertAlmostEqual(lta["matrix"][2, 1], -3.951638063881546e-04)
        np.testing.assert_array_equal(lta["matrix"][3], [0, 0, 0, 1])
        self.assertEqual(lta["src"]["filename"], "/data/tp1.mgz")
        self.assertEqual(lta["dst"]["volume"], [256, 256, 256])
        np.testing.assert_array_equal(RT.lta_ras2ras(lta), lta["matrix"])
        # FreeSurfer's conformed (LIA) vox2ras: [-1 0 0 128; 0 0 1 -128; 0 -1 0 128] + c_ras
        c = lta["src"]["cras"]
        want = np.array([[-1, 0, 0, 128 + c[0]], [0, 0, 1, -128 + c[1]], [0, -1, 0, 128 + c[2]], [0, 0, 0, 1]])
        np.testing.assert_allclose(RT.geom_vox2ras(lta["src"]), want, atol=1e-12)

    def test_geometry_round_trip_matches_nibabel_mgh(self):
        rng = np.random.RandomState(0)
        for shape, oblique in (((160, 224, 192), False), ((7, 10, 5), True), ((9, 4, 11), True)):
            aff = _affine(rng, shape, oblique)
            g = RT.geom_from_affine(shape, aff)
            np.testing.assert_allclose(RT.geom_vox2ras(g), aff, atol=1e-9)
            # nibabel's MGH header (FreeSurfer's own format) stores the same centre: RAS of voxel dims / 2
            img = nib.MGHImage(np.zeros(shape, np.float32), aff)
            np.testing.assert_allclose(np.asarray(img.header["Pxyz_c"], float), g["cras"], atol=1e-3)
            np.testing.assert_allclose(img.affine, aff, atol=1e-3)

    def test_write_read_round_trip_and_vox2vox(self):
        rng = np.random.RandomState(1)
        src_shape, dst_shape = (12, 14, 10), (13, 14, 9)
        vs, vd = _affine(rng, src_shape), _affine(rng, dst_shape)
        m = np.eye(4)
        m[:3, :3] = _rotation(rng, 10) @ np.diag(rng.uniform(0.9, 1.1, 3))
        m[:3, 3] = rng.uniform(-5, 5, 3)
        gs, gd = RT.geom_from_affine(src_shape, vs), RT.geom_from_affine(dst_shape, vd)
        p = os.path.join(self.tmp, "ras.lta")
        RT.write_lta(p, m, gs, gd, RT.LTA_RAS2RAS, "a.nii.gz", "t.mgh")
        lta = RT.read_lta(p)
        np.testing.assert_allclose(RT.lta_ras2ras(lta), m, atol=1e-12)
        np.testing.assert_allclose(RT.geom_vox2ras(lta["src"]), vs, atol=1e-9)
        p0 = os.path.join(self.tmp, "vox.lta")
        RT.write_lta(p0, np.linalg.inv(vd) @ m @ vs, gs, gd, RT.LTA_VOX2VOX)
        self.assertEqual(RT.read_lta(p0)["type"], RT.LTA_VOX2VOX)
        np.testing.assert_allclose(RT.lta_ras2ras(RT.read_lta(p0)), m, atol=1e-9)

    def test_bad_ltas(self):
        p = os.path.join(self.tmp, "bad.lta")
        with open(p, "w") as f:
            f.write(FS_LTA.replace("1 4 4\n", "1 3 3\n"))
        with self.assertRaises(ValueError):
            RT.read_lta(p)
        with open(p, "w") as f:
            f.write(FS_LTA.replace("nxforms   = 1", "nxforms   = 2"))
        with self.assertRaises(ValueError):
            RT.read_lta(p)
        with open(p, "w") as f:
            f.write(FS_LTA.replace("type      = 1 #", "type      = 21 #"))
        with self.assertRaises(ValueError):
            RT.lta_ras2ras(RT.read_lta(p))
        with open(p, "w") as f:
            f.write(FS_LTA.replace("type      = 1 #", "type      = 0 #").replace("valid = 1", "valid = 0"))
        with self.assertRaises(ValueError):       # VOX2VOX needs the geometries
            RT.lta_ras2ras(RT.read_lta(p))

    def test_fwd_vox_moves_scans_like_world_resampling(self):
        """fwd_vox = V^-1 M^-1 V (evaluation/fields convention: x_scan = fwd_vox x_atlas) pulls a scan
        into the template space exactly like resampling it through M^-1 in world coordinates."""
        rng = np.random.RandomState(2)
        shape = (20, 24, 18)
        v = _affine(rng, shape)
        base, _ = RT.synthetic_base(rng, shape)
        m = np.eye(4)
        m[:3, :3] = _rotation(rng, 8) @ np.diag(rng.uniform(0.94, 1.06, 3))
        c = v @ np.r_[(np.asarray(shape) - 1) / 2.0, 1.0]
        m[:3, 3] = c[:3] - m[:3, :3] @ c[:3] + rng.uniform(-2, 2, 3)
        fwd_vox = RT.fwd_vox_from_ras2ras(m, v)
        moved = F.warp(base, F.matrix_field(fwd_vox, shape), order=1)
        ref = RT.resample(base, v, shape, v, world_map=np.linalg.inv(m), order=1)
        np.testing.assert_allclose(moved, ref, atol=1e-4)
        x = np.array([3.0, 4.0, 5.0, 1.0])
        np.testing.assert_allclose(v @ fwd_vox @ x, np.linalg.inv(m) @ v @ x, atol=1e-9)
        self.assertGreater(RT.ncc(moved, base), -1.0)


class TestHelpers(unittest.TestCase):

    def test_parse_tool_log(self):
        text = ("$ OMP_NUM_THREADS=1 /fs/bin/mri_robust_template --mov a b c\n"
                "freesurfer-linux-centos7_x86_64-dev-20260312\n\n--mov: Using a as movable/source volume.\n"
                "Will use TP 2 as random initial target (seed 3141 ).\n"
                "Working on global iteration : 1\nMaxchange: 0.5\nWorking on global iteration : 2\n"
                "   *** WARNING: TP 3 to template did not converge ***\nMaxchange: 0.02\n"
                "registration took 3 minutes and 7 seconds.\n")
        t = RT.parse_tool_log(text)
        self.assertEqual(t["version_line"], "freesurfer-linux-centos7_x86_64-dev-20260312")
        self.assertEqual((t["init_tp"], t["seed"]), (2, 3141))
        self.assertEqual(t["global_iterations"], 2)
        self.assertEqual(t["maxchange_mm"], [0.5, 0.02])
        self.assertTrue(t["converged"])
        self.assertEqual(t["not_converged_warnings"], 1)
        self.assertEqual(t["tool_reported_s"], 187)
        self.assertFalse(RT.parse_tool_log(text, ["--epsit", "0.01"])["converged"])
        t2 = RT.parse_tool_log("--inittp: Using TP 1 as target for initialization\n")
        self.assertEqual(t2["init_tp"], 1)
        self.assertIsNone(t2["converged"])

    def test_ncc_and_resample(self):
        rng = np.random.RandomState(3)
        a = rng.rand(6, 7, 5)
        self.assertAlmostEqual(RT.ncc(a, 2 * a + 1), 1.0, places=9)
        self.assertTrue(np.isnan(RT.ncc(np.ones((3, 3, 3)), np.ones((3, 3, 3)))))
        diag = np.diag([2.0, 1.0, 0.5, 1.0])
        diag[:3, 3] = (3.0, -4.0, 5.0)
        np.testing.assert_allclose(RT.resample(a, diag, a.shape, diag, order=1), a, atol=1e-6)
        # oblique grid: identity up to rounding, which can push border voxels just outside -> compare inside
        aff = _affine(rng, a.shape)
        for order, chunk in ((1, 16), (3, 2)):
            got = RT.resample(a, aff, a.shape, aff, order=order, chunk=chunk)
            np.testing.assert_allclose(got[1:-1, 1:-1, 1:-1], a[1:-1, 1:-1, 1:-1], atol=1e-5)
        # a known world map: shift by one voxel along the first grid axis
        w = np.eye(4)
        w[:3, 3] = aff[:3, 0]
        got = RT.resample(a, aff, a.shape, aff, world_map=w, order=1)
        np.testing.assert_allclose(got[1:-2, 1:-1, 1:-1], a[2:-1, 1:-1, 1:-1], atol=1e-5)

    def test_tool_command(self):
        subs = [{"dir": "S%d_T1w" % i, "image": "/p/S%d_T1w/image.nii.gz" % i} for i in range(3)]
        args, paths = RT.tool_command(subs, "/s", "affine", ["--maxit", "8"])
        self.assertEqual(args[:4], ["--mov"] + [s["image"] for s in subs])
        for flag in ("--template", "--lta", "--mapmov", "--mapmovhdr", "--iscaleout", "--affine"):
            self.assertIn(flag, args)
        self.assertEqual(args[-8:], ["--average", "1", "--sat", "4.685", "--iscale", "--affine", "--maxit", "8"])
        self.assertEqual(paths["lta"][1], "/s/S1_T1w.lta")
        self.assertEqual(len(paths["iscale"]), 3)
        args_r, _ = RT.tool_command(subs, "/s", "rigid")
        self.assertNotIn("--affine", args_r)
        self.assertNotIn("--inittp", args_r)
        self.assertNotIn("--fixtp", args_r)

    def test_python38_syntax(self):
        for path in (WRAPPER, MOCK, os.path.abspath(__file__)):
            with open(path) as f:
                ast.parse(f.read(), path, feature_version=(3, 8))


@unittest.skipIf(SH is None, "sh not available (stand-in binary)")
class TestMockRuns(unittest.TestCase):
    """Patient-level mode and self-test against the numpy stand-in."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rt_mock_")
        self.fs = make_fs_home(os.path.join(self.tmp, "fs"))
        self.scratch = os.path.join(self.tmp, "scratch")
        os.makedirs(self.scratch)
        self._env = env_vars(TMPDIR=self.scratch, MOCK_RT_BUG=None, MOCK_RT_ARGV_LOG=None)
        self._env.__enter__()

    def tearDown(self):
        self._env.__exit__(None, None, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _processed(self, ttype="affine", n=5, shape=(36, 40, 32)):
        rng = np.random.RandomState(4)
        base, lab = RT.synthetic_base(rng, shape)
        aff = np.eye(4)
        aff[:3, 3] = (-17.0, -21.0, -15.0)
        proc = os.path.join(self.tmp, "proc_" + ttype)
        RT.synthetic_processed(proc, base, lab, aff, rng, n, ttype)
        return proc

    def _groups(self, spec):
        gdir = os.path.join(self.tmp, "groups")
        os.makedirs(gdir, exist_ok=True)
        for g, members in spec.items():
            with open(os.path.join(gdir, g + ".txt"), "w") as f:
                f.write("\n".join(members) + "\n")
        return gdir

    def _args(self, proc, gdir, out, **kw):
        a = dict(groups_dir=gdir, groups=None, out=out, method_prefix=RT.METHOD_PREFIX, processed_dir=proc,
                 label_name="synthseg", parallel_groups=0, cpus=2, rt_args="", keep_work=False, timeout=600.0,
                 controls=False)
        a.update(kw)
        return types.SimpleNamespace(**a)

    def test_self_test_passes_with_the_stand_in(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = RT.self_test(RT.RobustTemplate(self.fs))
        self.assertTrue(ok, buf.getvalue()[-4000:])
        out = buf.getvalue()
        self.assertIn("SELF-TEST PASSED", out)
        self.assertNotIn(" FAIL ", out)
        self.assertEqual(os.listdir(self.scratch), [])          # self-test and tool scratch removed

    def test_self_test_rejects_convention_errors(self):
        for bug, expect in (("inverse", "== vox2ras of the tool's --mapmovhdr scans"),
                            ("vox2vox_as_ras", "== vox2ras of the tool's --mapmovhdr scans"),
                            ("geom", "src geometry == NIfTI affine"),
                            ("fixtp", "no fixed time point")):
            with self.subTest(bug=bug), env_vars(MOCK_RT_BUG=bug):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    ok = RT.self_test(RT.RobustTemplate(self.fs))
                self.assertFalse(ok)
                fails = [ln for ln in buf.getvalue().splitlines() if " FAIL " in ln]
                self.assertTrue(any(expect in ln for ln in fails), "\n".join(fails))
                self.assertIn("SELF-TEST FAILED", buf.getvalue())

    def test_groups_mode_layout_resume_and_failures(self):
        proc = self._processed("affine")
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"], "PB": ["S3", "S4"], "PC": ["S3_T1w", "S9_T1w"]})
        out = os.path.join(self.tmp, "out")
        a = self._args(proc, gdir, out)
        tool = RT.RobustTemplate(self.fs, threads=2)
        with quiet() as buf:
            rc = RT.run_groups(tool, a, "affine", {"processed_dir": proc})
        self.assertEqual(rc, 1, buf.getvalue())
        root = os.path.join(out, "robust_template_affine")
        work = os.path.join(out, "_robust_template_work", "affine")
        self.assertEqual(sorted(os.listdir(os.path.join(root, "groups"))), ["PA.txt", "PB.txt", "PC.txt"])
        for g, n in (("PA", 3), ("PB", 2)):
            self.assertEqual(sorted(os.listdir(os.path.join(root, g, "fields"))),
                             ["atlas.nii.gz", "atlas_seg.nii.gz", "matrices.npz"])
            ri = RT._load_json(os.path.join(work, g, "run_info.json"))
            self.assertTrue(ri["checks"]["pass"])
            self.assertEqual(ri["type"], "affine")
            self.assertEqual(ri["flags"], RT.PRESETS["affine"])
            self.assertEqual(ri["processed_dir"], proc)
            t = ri["timing"]
            self.assertGreater(t["robust_template_s"], 0)
            self.assertEqual((t["threads"], t["parallel_groups"], t["n_subjects"]), (2, 1, n))
            self.assertEqual(t["tool_reported_s"], 1)
            self.assertIsNotNone(ri["tool_log"]["init_tp"])
            self.assertEqual(ri["tool_log"]["global_iterations"], 1 if n > 2 else 0)
            self.assertIn("OMP_NUM_THREADS=2", _read(os.path.join(work, g, "robust_template.log")).splitlines()[0])
            mats = F.load_matrices(os.path.join(root, g, "fields", "matrices.npz"))
            self.assertEqual(len(mats), n)
            self.assertFalse([f for f in os.listdir(os.path.join(work, g)) if f.endswith((".mgh", ".mgz", ".nii.gz"))])
        self.assertFalse(os.path.isdir(os.path.join(root, "PC")))
        self.assertIn("S9_T1w", _read(os.path.join(work, "PC", "error.txt")))
        self.assertFalse(os.path.isfile(os.path.join(work, "PC", "run_info.json")))
        self.assertEqual(os.listdir(self.scratch), [])          # tool scratch folders removed
        # resume: finished patients are skipped, the failed one is retried
        mt = os.path.getmtime(os.path.join(work, "PA", "run_info.json"))
        with quiet() as buf:
            self.assertEqual(RT.run_groups(tool, a, "affine"), 1)
        self.assertIn("2 already done, 1 to run", buf.getvalue())
        self.assertEqual(os.path.getmtime(os.path.join(work, "PA", "run_info.json")), mt)
        self.gdir_fix = self._groups({"PC": ["S3_T1w", "S4_T1w"]})
        with quiet():
            self.assertEqual(RT.run_groups(tool, a, "affine"), 0)
        self.assertFalse(os.path.isfile(os.path.join(work, "PC", "error.txt")))

    def test_vox2vox_ltas_give_the_same_matrices(self):
        proc = self._processed("rigid", n=3)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"]})
        tool = RT.RobustTemplate(self.fs)
        res = {}
        for tag, extra in (("ras", ""), ("vox", "--vox2vox")):
            out = os.path.join(self.tmp, "out_" + tag)
            with quiet():
                self.assertEqual(RT.run_groups(tool, self._args(proc, gdir, out, rt_args=extra), "rigid"), 0)
            res[tag] = np.load(os.path.join(out, "robust_template_rigid", "PA", "fields", "matrices.npz"))
            ri = RT._load_json(os.path.join(out, "_robust_template_work", "rigid", "PA", "run_info.json"))
            self.assertEqual(ri["checks"]["lta_types"], [RT.LTA_VOX2VOX if extra else RT.LTA_RAS2RAS])
        np.testing.assert_allclose(res["vox"]["fwd_vox"], res["ras"]["fwd_vox"], atol=1e-6)
        # rigid: fwd_world = M^-1 is a rotation; inv_vox is the inverse of fwd_vox
        r = res["ras"]["fwd_world"][0][:3, :3]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.einsum("nij,njk->nik", res["ras"]["fwd_vox"], res["ras"]["inv_vox"]),
                                   np.broadcast_to(np.eye(4), (3, 4, 4)), atol=1e-9)

    def test_failing_checks_keep_outputs_aside(self):
        proc = self._processed("rigid", n=3)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"]})
        out = os.path.join(self.tmp, "out")
        with env_vars(MOCK_RT_BUG="inverse"), quiet() as buf:
            self.assertEqual(RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "rigid"), 1)
        self.assertIn("checks FAILED", buf.getvalue())
        g = os.path.join(out, "robust_template_rigid", "PA")
        self.assertEqual(sorted(os.listdir(g)), ["fields_failed"])
        work = os.path.join(out, "_robust_template_work", "rigid", "PA")
        chk = RT._load_json(os.path.join(work, "rt_check.json"))
        self.assertFalse(chk["pass"])
        self.assertIn("mapmovhdr", chk["failed"])
        self.assertIn("mapmov", chk["failed"])
        self.assertFalse(os.path.isfile(os.path.join(work, "run_info.json")))
        # a retry (here with one scan less) starts clean: no stale LTAs, fields_failed/ replaced by fields/
        self._groups({"PA": ["S0_T1w", "S1_T1w"]})
        with quiet():
            self.assertEqual(RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "rigid"), 0)
        self.assertEqual(sorted(os.listdir(g)), ["fields"])
        self.assertEqual(sorted(f for f in os.listdir(work) if f.endswith((".lta", "_iscale.txt"))),
                         ["S0_T1w.lta", "S0_T1w_iscale.txt", "S1_T1w.lta", "S1_T1w_iscale.txt"])

    def test_tool_failure(self):
        proc = self._processed("rigid", n=2)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w"]})
        out = os.path.join(self.tmp, "out")
        with env_vars(MOCK_RT_BUG="fail"), quiet() as buf:
            self.assertEqual(RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "rigid"), 1)
        self.assertIn("RuntimeError: mri_robust_template failed (rc 1", buf.getvalue())
        work = os.path.join(out, "_robust_template_work", "rigid", "PA")
        self.assertIn("ERROR: mock failure", _read(os.path.join(work, "robust_template.log")))
        self.assertTrue(os.path.isfile(os.path.join(work, "error.txt")))
        self.assertFalse(os.path.isdir(os.path.join(out, "robust_template_rigid", "PA")))
        self.assertEqual(os.listdir(self.scratch), [])

    def test_cli(self):
        proc = self._processed("rigid", n=2)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w"]})
        out = os.path.join(self.tmp, "out")
        argv_log = os.path.join(self.tmp, "argv.log")
        with env_vars(MOCK_RT_ARGV_LOG=argv_log), quiet():
            with self.assertRaises(SystemExit) as cm:
                RT.main(["--type", "rigid", "--processed-dir", proc, "--groups-dir", gdir, "--out", out,
                         "--fs-home", self.fs, "--threads", "3", "--rt-args=--maxit 8 --epsit 0.01"])
        self.assertEqual(cm.exception.code, 0)
        calls = _read(argv_log).splitlines()
        self.assertTrue(calls[-1].endswith("--average 1 --sat 4.685 --iscale --maxit 8 --epsit 0.01"), calls[-1])
        ri = RT._load_json(os.path.join(out, "_robust_template_work", "rigid", "PA", "run_info.json"))
        self.assertEqual(ri["timing"]["threads"], 3)
        self.assertEqual(ri["tool_log"]["epsit_mm"], 0.01)
        self.assertEqual(ri["groups_dir"], gdir)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            RT.main(["--type", "rigid", "--fs-home", self.fs])
        self.assertEqual(cm.exception.code, 2)
        with self.assertRaises(SystemExit) as cm:
            RT.main(["--self-test", "--fs-home", os.path.join(self.tmp, "nofs")])
        self.assertIn("not found", str(cm.exception.code))


def _read(path):
    with open(path) as f:
        return f.read()


class TestSlurmStatic(unittest.TestCase):

    def test_header(self):
        text = _read(SCRIPT)
        self.assertNotIn("\r", text)
        self.assertTrue(all(ord(c) < 128 for c in text))
        self.assertNotIn("entre", text.lower())
        for line in ("#SBATCH -A qtim", "#SBATCH -p basic", "#SBATCH -N 1", "#SBATCH --ntasks-per-node=1",
                     "#SBATCH --cpus-per-task=24", "#SBATCH --output=%s/%%x-%%j.out" % LOGS,
                     "#SBATCH --error=%s/%%x-%%j.err" % LOGS):
            self.assertIn(line + "\n", text)
        self.assertNotIn("--gpus", text.split("set -uo pipefail")[0].replace("# ", ""))
        self.assertRegex(text, r"(?m)^#SBATCH --time=\d{2,3}:\d\d:\d\d$")
        self.assertRegex(text, r"(?m)^#SBATCH --mem=\d+G$")
        self.assertIn(SIF, text)
        self.assertIn("-B /usr/local/freesurfer", text)
        self.assertIn("DO NOT submit without Jay's approval", text)
        self.assertNotRegex(text, r"(?m)^\s*sbatch ")
        self.assertNotRegex(text, r"(?m)^GROUPS=")
        for ln in text.splitlines():
            if '"${RUN[@]}"' in ln and not ln.lstrip().startswith("#"):
                self.assertIn("</dev/null", ln)

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        r = subprocess.run([BASH, "-n", SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stderr)


# Stub `singularity`: drop the container options and run the rest (bash -c '...' NAME REPO args) on
# the host. Stub `python`: evaluation.groups runs for real; the wrapper is only logged (STUB_FAIL =
# a substring of the call that makes it exit 1).
STUB_PY = r'''#!%(py)s
import os, subprocess, sys
a = sys.argv[1:]
if a and a[0] == "-u":
    a = a[1:]
with open(%(log)r, "a") as f:
    f.write(" ".join(a) + "\n")
if a[:2] == ["-m", "evaluation.groups"]:
    sys.exit(subprocess.call([%(py)r] + a))
fail = os.environ.get("STUB_FAIL", "")
sys.exit(1 if fail and fail in " ".join(a) else 0)
'''
STUB_SING = '''#!/bin/sh
while [ $# -gt 0 ] && [ "$1" != "bash" ]; do shift; done
exec "$@"
'''
SCANS = ["miriad_188_AD_M_01_MR_1", "miriad_188_AD_M_02_MR_1", "miriad_241_HC_M_01_MR_1", "miriad_241_HC_M_02_MR_1"]


@unittest.skipIf(BASH is None, "bash not available")
class TestSlurmStubRuns(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rt_slurm_")
        self.log = os.path.join(self.tmp, "calls.log")
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        for name, body in (("python", STUB_PY % {"py": sys.executable, "log": self.log}),
                           ("singularity", STUB_SING), ("git", "#!/bin/sh\nexit 1\n")):
            p = os.path.join(bindir, name)
            with open(p, "w") as f:
                f.write(body)
            os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.fs = os.path.join(self.tmp, "fs")
        os.makedirs(os.path.join(self.fs, "bin"))
        for name, body in (("mri_robust_template", "#!/bin/sh\nexit 0\n"), ("fspython", '#!/bin/sh\nexec python "$@"\n')):
            p = os.path.join(self.fs, "bin", name)
            with open(p, "w") as f:
                f.write(body)
            os.chmod(p, 0o755)
        self.processed = os.path.join(self.tmp, "processed")
        for s in SCANS:
            os.makedirs(os.path.join(self.processed, s + "_T1w"))
            open(os.path.join(self.processed, s + "_T1w", "image.nii.gz"), "w").close()
        keep = ("HOME", "LANG", "LC_ALL", "SYSTEMROOT", "USER")
        self.env = {k: v for k, v in os.environ.items() if k in keep}
        self.env.update(PATH=bindir + os.pathsep + os.environ.get("PATH", ""), PROJ=self.tmp, REPO=REPO,
                        SIF=os.path.join(self.tmp, "x.sif"), FREESURFER_HOME=self.fs, PROCESSED=self.processed,
                        PYTHONPATH=REPO, TMPDIR=os.path.join(self.tmp, "tmpdir"), SLURM_CPUS_PER_TASK="24")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, **extra):
        env = dict(self.env)
        env.update({k: v for k, v in extra.items() if v is not None})
        if os.path.exists(self.log):
            os.remove(self.log)
        r = subprocess.run([BASH, SCRIPT], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, stdin=subprocess.DEVNULL)
        calls = _read(self.log).splitlines() if os.path.exists(self.log) else []
        return r, calls

    def test_default_run(self):
        r, calls = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = os.path.join(self.tmp, "results", "predict_miriad")
        gd = os.path.join(out, "_robust_template_work", "groups")
        self.assertEqual(calls[0], "-m evaluation.groups write-groups --processed-dir %s --out-dir %s"
                         % (self.processed, gd))
        self.assertTrue(os.path.isfile(os.path.join(gd, "miriad_188_AD_M.txt")))
        self.assertEqual(calls[1], "baselines/robust_template/run_robust_template.py --self-test --fs-home %s" % self.fs)
        self.assertEqual(len(calls), 4)
        for c, t in zip(calls[2:], ("rigid", "affine")):
            self.assertTrue(c.startswith("baselines/robust_template/run_robust_template.py --type %s " % t), c)
            for k in ("--processed-dir %s" % self.processed, "--out %s" % out, "--groups-dir %s" % gd,
                      "--label-name synthseg", "--fs-home %s" % self.fs, "--threads 1", "--parallel-groups 24",
                      "--cpus 24"):
                self.assertIn(k, c)
            toks = c.split()
            self.assertNotIn("--groups", toks)
            self.assertNotIn("--keep-work", toks)
            self.assertFalse([x for x in toks if x.startswith("--rt-args")])
        ev = os.path.join(self.tmp, "results", "eval_miriad")
        self.assertIn("METHOD=robust_template_affine PROCESSED=%s PRED=%s/robust_template_affine OUT=%s/robust_template_affine "
                      "sbatch slurm/eval_miriad.sh" % (self.processed, out, ev), r.stdout)
        self.assertIn("(frozen copy)", r.stdout)

    def test_options(self):
        aff_out = os.path.join(self.tmp, "results", "predict_miriad_affpert")
        r, calls = self.run_script(TYPES="affine", SKIP_SELFTEST="1", PATIENTS="miriad_241_HC_M", THREADS="4",
                                   RT_ARGS="--maxit 8", KEEP_WORK="1", OUT=aff_out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("--self-test", " ".join(calls))
        c = calls[1]
        for k in ("--type affine", "--threads 4", "--parallel-groups 6", "--rt-args=--maxit 8",
                  "--groups miriad_241_HC_M", "--keep-work", "--out %s" % aff_out):
            self.assertIn(k, c)
        self.assertIn("OUT=%s/robust_template_affine" % os.path.join(self.tmp, "results", "eval_miriad_affpert"),
                      r.stdout)
        r, calls = self.run_script(TYPES="rigid", RUNNER="host", SKIP_SELFTEST="1", PARALLEL_GROUPS="3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--parallel-groups 3", calls[1])

    def test_failures(self):
        r, calls = self.run_script(TYPES="deformable")
        self.assertEqual(r.returncode, 2)
        self.assertEqual(calls, [])
        r, calls = self.run_script(RUNNER="docker")
        self.assertEqual(r.returncode, 2)
        self.assertEqual(calls, [])
        r, calls = self.run_script(FREESURFER_HOME=os.path.join(self.tmp, "nofs"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("missing", r.stderr)
        self.assertEqual(calls, [])
        r, calls = self.run_script(STUB_FAIL="--self-test")
        self.assertEqual(r.returncode, 3)
        self.assertIn("self-test FAILED", r.stdout)
        self.assertEqual(len(calls), 2)
        r, calls = self.run_script(STUB_FAIL="--type rigid", SKIP_SELFTEST="1")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(calls), 3)                      # affine still runs after rigid failed
        self.assertIn("exit status 1", r.stdout)


if __name__ == "__main__":
    unittest.main()
