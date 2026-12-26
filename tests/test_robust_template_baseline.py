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
from unittest import mock

import nibabel as nib
import numpy as np

from baselines.robust_template import run_robust_template as RT
from evaluation import fields as F
from tests import robust_template_mock as RTM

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
        # the tool's message for --inittp 0 (mri_robust_template.cpp parseCommandLine)
        t3 = RT.parse_tool_log("--inittp 0: No initialization, construct first mean from original TPs\n")
        self.assertEqual((t3["init_tp"], t3["seed"]), (0, None))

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
        self.assertEqual(args[-10:], ["--average", "1", "--sat", "4.685", "--iscale", "--affine", "--inittp", "0",
                                      "--maxit", "8"])
        self.assertNotIn("--fixtp", args)
        self.assertEqual(paths["lta"][1], "/s/S1_T1w.lta")
        self.assertEqual(len(paths["iscale"]), 3)
        args_r, _ = RT.tool_command(subs, "/s", "rigid")
        self.assertEqual(RT.PRESETS["rigid"], ["--average", "1", "--sat", "4.685", "--iscale"])   # unchanged
        self.assertNotIn("--affine", args_r)
        self.assertNotIn("--inittp", args_r)
        self.assertNotIn("--fixtp", args_r)

    def test_no_init_flag(self):
        self.assertTrue(RT.no_init(RT.PRESETS["affine"]))
        self.assertFalse(RT.no_init(RT.PRESETS["rigid"]))
        self.assertTrue(RT.no_init(RT.PRESETS["rigid"] + ["--inittp", "0"]))
        self.assertFalse(RT.no_init(RT.PRESETS["affine"] + ["--inittp", "2"]))      # later flags override
        self.assertEqual(RT.flag_value(["--inittp", "3", "--maxit", "8", "--inittp", "0"], "--inittp"), "0")
        self.assertIsNone(RT.flag_value(["--maxit", "8", "--inittp"], "--inittp"))

    def test_mock_pyramid_levels(self):
        """The stand-in's model of the tool's Gaussian pyramid (Registration::getGPLimits: halve the
        smallest axis while the half stays above 16): --inittp 0 starts at level 3, so it needs 4 levels,
        i.e. >= 136 voxels on every axis. The self-test's affine grid has them, with 8 voxels to spare."""
        self.assertIsNone(RTM.pyramid_levels((15, 64, 64)))           # getGPLimits exits
        self.assertEqual(RTM.pyramid_levels((16, 64, 64)), 1)
        self.assertEqual(RTM.pyramid_levels((56, 64, 48)), 2)         # the rigid phantoms: 48 -> 24
        self.assertEqual(RTM.pyramid_levels((160, 224, 192)), 4)      # MIRIAD: 160 -> 80 -> 40 -> 20
        self.assertEqual(RTM.pyramid_levels((272, 272, 272)), 5)
        need = RTM.INITTP0_STOPRES + 1
        self.assertEqual([s for s in range(16, 400) if RTM.pyramid_levels((s, 300, 300)) >= need][0], 136)
        self.assertEqual(RTM.pyramid_levels((300, 135, 300)), need - 1)      # any axis counts
        shape = RT.SELFTEST_GRIDS["affine"]["shape"]
        self.assertGreaterEqual(RTM.pyramid_levels(shape), need)
        self.assertGreaterEqual(min(shape) - 136, 8)
        self.assertLess(RTM.pyramid_levels(RT.SELFTEST_GRIDS["rigid"]["shape"]), need)   # rigid: no --inittp 0

    def test_python38_syntax(self):
        for path in (WRAPPER, MOCK, os.path.abspath(__file__)):
            with open(path) as f:
                ast.parse(f.read(), path, feature_version=(3, 8))


class TestFrame(unittest.TestCase):
    """The frame correction of --inittp 0 (common translation of a patient's maps) on plain matrices."""

    def test_common_translation(self):
        rng = np.random.RandomState(5)
        maps = []
        for _ in range(5):
            m = np.eye(4)
            m[:3, :3] = _rotation(rng, 8) @ np.diag(rng.uniform(0.93, 1.07, 3))
            m[0, 1] += rng.uniform(-0.04, 0.04)
            m[:3, 3] = rng.uniform(-4, 4, 3)
            maps.append(m)
        b = np.array([1.9, -20.5, 11.7])
        c = RT.common_translation(maps, b)
        fixed = [RT.translation(-c) @ m for m in maps]
        # the plain mean of the template -> scan maps fixes the brain centre
        fbar = np.mean([np.linalg.inv(m) for m in fixed], axis=0)
        np.testing.assert_allclose(fbar @ np.r_[b, 1.0], np.r_[b, 1.0], atol=1e-9)
        # a pure choice of the template frame: every scan-to-scan map is unchanged
        for i in range(5):
            for j in range(5):
                np.testing.assert_allclose(np.linalg.inv(fixed[j]) @ fixed[i], np.linalg.inv(maps[j]) @ maps[i],
                                           atol=1e-9)
        # equivariant: an offset of the tool's frame (the observed one on the MIRIAD grid, a random one) is
        # removed exactly, the corrected maps do not depend on it
        for t in (np.array([-78.0, -128.0, -92.0]), rng.uniform(-200, 200, 3)):
            moved = [RT.translation(t) @ m for m in maps]
            ct = RT.common_translation(moved, b)
            np.testing.assert_allclose(ct, c + t, atol=1e-9)
            np.testing.assert_allclose(np.stack([RT.translation(-ct) @ m for m in moved]), np.stack(fixed), atol=1e-9)
        # least squares: over points with centroid b no other translation gives a smaller mean squared
        # centrality |mean_i fwd_i(x) - x|^2
        pts = rng.uniform(-60, 60, (3, 2000))
        pts += b[:, None] - pts.mean(1, keepdims=True)

        def msq(cc):
            f = np.mean([np.linalg.inv(RT.translation(-cc) @ m) for m in maps], axis=0)
            return float((((f[:3, :3] @ pts + f[:3, 3:4]) - pts) ** 2).sum(0).mean())
        for d in np.vstack([np.eye(3), -np.eye(3)]) * 0.05:
            self.assertLess(msq(c), msq(c + d))

    def test_brain_centre_and_inside_fraction(self):
        shape = (20, 24, 18)
        aff = np.eye(4)
        aff[:3, :3] = np.diag([1.0, 1.2, 0.9])
        aff[:3, 3] = (-10.0, 5.0, 3.0)
        img = np.zeros(shape, np.float32)
        img[4:9, 6:15, 3:12] = 1.0             # box, centroid voxel (6, 10, 7)
        img[2, 2, 2] = -5.0                     # negative values do not count
        np.testing.assert_allclose(RT.brain_centre_ras(img, aff), (aff @ [6.0, 10.0, 7.0, 1.0])[:3], atol=1e-9)
        self.assertEqual(RT.brain_inside_fraction(img, np.eye(4), shape), 1.0)
        # 6 voxels along -x: slices x = 4..8 -> -2..2, 3 of 5 stay inside
        self.assertAlmostEqual(RT.brain_inside_fraction(img, RT.translation([-6.0, 0.0, 0.0]), shape), 0.6)
        self.assertIsNone(RT.brain_inside_fraction(np.zeros(shape), np.eye(4), shape))
        with self.assertRaises(ValueError):
            RT.brain_centre_ras(np.zeros(shape), aff)

    def test_centrality_from_matrices(self):
        shape = (10, 12, 8)
        mask = np.zeros(shape, bool)
        mask[2:5, 3:6, 1:4] = True
        fv = np.stack([RT.translation([1.0, 0.0, 0.0]), RT.translation([1.0, 2.0, 0.0])])
        mean, mx = RT.centrality_mm(fv, mask, [2.0, 1.0, 1.0])
        self.assertAlmostEqual(mean, np.sqrt(5.0))          # mean displacement (1, 1, 0) vox = (2, 1, 0) mm
        self.assertAlmostEqual(mx, np.sqrt(5.0))
        self.assertEqual(RT.centrality_mm(fv, np.zeros(shape, bool), [1.0, 1.0, 1.0]), (None, None))


def small_affine_selftest():
    """The self-test with its affine part on the rigid phantom grid (56 x 64 x 48), fast, for tests of the
    checks themselves; the real binary rejects --inittp 0 on this grid, so it needs MOCK_RT_ANY_SIZE."""
    grid = dict(RT.SELFTEST_GRIDS["rigid"], seed=RT.SELFTEST_GRIDS["affine"]["seed"])
    return mock.patch.dict(RT.SELFTEST_GRIDS, {"affine": grid})


@unittest.skipIf(SH is None, "sh not available (stand-in binary)")
class TestMockRuns(unittest.TestCase):
    """Patient-level mode and self-test against the numpy stand-in. The small grids of these tests are
    below the tool's minimum for --inittp 0, so the stand-in's size check is off (MOCK_RT_ANY_SIZE)
    except in the tests that are about it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rt_mock_")
        self.fs = make_fs_home(os.path.join(self.tmp, "fs"))
        self.scratch = os.path.join(self.tmp, "scratch")
        os.makedirs(self.scratch)
        self._env = env_vars(TMPDIR=self.scratch, MOCK_RT_BUG=None, MOCK_RT_ARGV_LOG=None, MOCK_RT_ANY_SIZE="1")
        self._env.__enter__()

    def tearDown(self):
        self._env.__exit__(None, None, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _processed(self, ttype="affine", n=5, shape=(36, 40, 32), aff=None, name=None):
        rng = np.random.RandomState(4)
        base, lab = RT.synthetic_base(rng, shape)
        if aff is None:                         # RAS-aligned 1 mm grid, voxel 0 at RAS (-17, -21, -15)
            aff = np.eye(4)
            aff[:3, 3] = (-17.0, -21.0, -15.0)
        proc = os.path.join(self.tmp, name or ("proc_" + ttype))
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
        """The production self-test fixture, with the stand-in's size check on (as the real binary): its
        affine phantoms are large enough for the tool's --inittp 0 path."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), env_vars(MOCK_RT_ANY_SIZE=None):
            ok = RT.self_test(RT.RobustTemplate(self.fs))
        self.assertTrue(ok, buf.getvalue()[-4000:])
        out = buf.getvalue()
        self.assertIn("SELF-TEST PASSED", out)
        self.assertNotIn(" FAIL ", out)
        self.assertEqual(os.listdir(self.scratch), [])          # self-test and tool scratch removed
        self.assertIn("affine phantoms: %d x %d x %d voxels, 1 mm" % RT.SELFTEST_GRIDS["affine"]["shape"], out)
        # affine: --inittp 0 path in the tool's log, the frame offset logged and removed
        c = np.add(RT.SELFTEST_GRIDS["affine"]["origin"], RTM.INITTP0_DRIFT_MM)
        for g in ("PA", "PB"):
            for name in ("the tool ran its no-initialisation path", "the common translation of the maps was removed",
                         "frame: with c removed", "no fixed time point; linear part"):
                self.assertTrue(any(ln.startswith("affine %s: " % g) and name in ln and " PASS " in ln
                                    for ln in out.splitlines()), (g, name))
            # = RAS of voxel 0 of the affine grid (-74, -86, -73) + the stand-in's drift (0.9, -1.2, 0.5)
            self.assertIn("affine %s: the tool's template frame is offset by c = (%.2f, %.2f, %.2f) mm"
                          % ((g,) + tuple(c)), out)

    def test_self_test_rejects_convention_errors(self):
        for bug, expect in (("inverse", "== vox2ras of the tool's --mapmovhdr scans"),
                            ("vox2vox_as_ras", "== vox2ras of the tool's --mapmovhdr scans"),
                            ("geom", "src geometry == NIfTI affine"),
                            ("fixtp", "no fixed time point")):
            with self.subTest(bug=bug), env_vars(MOCK_RT_BUG=bug), small_affine_selftest():
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    ok = RT.self_test(RT.RobustTemplate(self.fs))
                self.assertFalse(ok)
                fails = [ln for ln in buf.getvalue().splitlines() if " FAIL " in ln]
                self.assertTrue(any(expect in ln for ln in fails), "\n".join(fails))
                self.assertIn("SELF-TEST FAILED", buf.getvalue())

    def test_groups_mode_layout_resume_and_failures(self):
        proc = self._processed("affine")
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"], "PB": ["S3", "S4", "S1"], "PC": ["S3_T1w", "S9_T1w"]})
        out = os.path.join(self.tmp, "out")
        a = self._args(proc, gdir, out)
        tool = RT.RobustTemplate(self.fs, threads=2)
        with quiet() as buf:
            rc = RT.run_groups(tool, a, "affine", {"processed_dir": proc})
        self.assertEqual(rc, 1, buf.getvalue())
        root = os.path.join(out, "robust_template_affine")
        work = os.path.join(out, "_robust_template_work", "affine")
        self.assertEqual(sorted(os.listdir(os.path.join(root, "groups"))), ["PA.txt", "PB.txt", "PC.txt"])
        for g, n in (("PA", 3), ("PB", 3)):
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
            self.assertEqual(ri["tool_log"]["init_tp"], 0)                 # --inittp 0: no initial target
            self.assertEqual(ri["tool_log"]["global_iterations"], 4)       # the stand-in's --inittp 0 log
            self.assertTrue(ri["tool_log"]["converged"])
            self.assertIn("frame", ri["checks"])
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
        self.gdir_fix = self._groups({"PC": ["S3_T1w", "S4_T1w", "S2_T1w"]})
        with quiet():
            self.assertEqual(RT.run_groups(tool, a, "affine"), 0)
        self.assertFalse(os.path.isfile(os.path.join(work, "PC", "error.txt")))

    def test_mock_reproduces_the_inittp0_frame_offset(self):
        """The stand-in's --inittp 0 frame, as observed with the real tool (job 10842729) and as
        MultiRegistration::initialAverageSet builds it: RAS2RAS LTAs, src = the scan, dst = the scan's dims,
        voxel size and cosines with c_ras = ncenter = V cbar (cbar = mean 1-based RAS centroid), every map
        offset by D = ncenter - cbar (on an identity-cosine 1 mm grid the RAS of voxel 0) plus the drift,
        scan-to-scan maps exact."""
        rng = np.random.RandomState(7)
        oblique = np.eye(4)
        oblique[:3, :3] = _rotation(rng, 20) @ np.diag([1.1, 0.9, 1.2])
        oblique[:3, 3] = (-25.0, 12.0, -30.0)
        for tag, aff in (("ras", None), ("oblique", oblique)):
            with self.subTest(grid=tag):
                proc = self._processed("affine", n=4, aff=aff, name="proc_" + tag)
                subs = [{"dir": "S%d_T1w" % i, "image": os.path.join(proc, "S%d_T1w" % i, "image.nii.gz")}
                        for i in range(4)]
                sdir = os.path.join(self.tmp, "tool_" + tag)
                os.makedirs(sdir)
                args, paths = RT.tool_command(subs, sdir, "affine")
                RT.RobustTemplate(self.fs).run(args, os.path.join(sdir, "log.txt"), 600, cwd=sdir)
                tl = RT.parse_tool_log(_read(os.path.join(sdir, "log.txt")))
                self.assertEqual((tl["init_tp"], tl["global_iterations"], tl["converged"]), (0, 4, True))
                imgs = [nib.load(s["image"]) for s in subs]
                v, shape = np.asarray(imgs[0].affine, np.float64), imgs[0].shape
                data = [np.asarray(im.dataobj, np.float64) for im in imgs]
                cents = []
                for x in data:                  # CostFunctions::centroid: 1-based voxel indices, then RAS
                    idx = np.indices(x.shape).reshape(3, -1) + 1.0
                    cents.append((v @ np.r_[(idx * x.reshape(-1)).sum(1) / x.sum(), 1.0])[:3])
                cbar = np.mean(cents, axis=0)
                ncenter = (v @ np.r_[cbar, 1.0])[:3]
                offset = ncenter - cbar
                if aff is None:
                    np.testing.assert_allclose(offset, v[:3, 3], atol=1e-9)
                ltas = [RT.read_lta(p) for p in paths["lta"]]
                ms = [RT.lta_ras2ras(lt) for lt in ltas]
                for lt, m in zip(ltas, ms):
                    self.assertEqual(lt["type"], RT.LTA_RAS2RAS)
                    np.testing.assert_allclose(RT.geom_vox2ras(lt["src"]), v, atol=1e-6)
                    self.assertEqual(lt["dst"]["volume"], list(shape))
                    for k in ("voxelsize", "xras", "yras", "zras"):
                        np.testing.assert_allclose(lt["dst"][k], lt["src"][k], atol=1e-9)
                    np.testing.assert_allclose(lt["dst"]["cras"], ncenter, atol=1e-6)
                    if aff is None:             # observed: (-78, -128, -92) + < 2 mm on the MIRIAD grid
                        self.assertLess(np.linalg.norm(m[:3, 3] - v[:3, 3]), 8.0)
                vt = RT.read_mgh(paths["template"], data=False)[1]
                np.testing.assert_allclose(RT.geom_from_affine(shape, vt)["cras"], ncenter, atol=1e-3)
                truth = [np.loadtxt(os.path.join(proc, s["dir"], RT.TRUTH_FILE)) for s in subs]
                for i in range(4):
                    for j in range(4):
                        np.testing.assert_allclose(np.linalg.inv(ms[j]) @ ms[i], np.linalg.inv(truth[j]) @ truth[i],
                                                   atol=1e-6)
                b = np.mean([RT.brain_centre_ras(x, v) for x in data], axis=0)
                np.testing.assert_allclose(RT.common_translation(ms, b), offset + RTM.INITTP0_DRIFT_MM, atol=1e-6)

    def test_affine_frame_shift_removed(self):
        """Affine preset: the saved maps are the stand-in's central maps (its --inittp 0 offset and drift
        removed exactly), every production check passes in the shifted frame, the frame is recorded."""
        proc = self._processed("affine", n=4)
        members = ["S0_T1w", "S1_T1w", "S2_T1w", "S3_T1w"]
        gdir = self._groups({"PA": members})
        out = os.path.join(self.tmp, "out")
        with quiet() as buf:
            rc = RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "affine")
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("frame shift", buf.getvalue())
        ri = RT._load_json(os.path.join(out, "_robust_template_work", "affine", "PA", "run_info.json"))
        chk, fr = ri["checks"], ri["checks"]["frame"]
        self.assertTrue(chk["pass"], chk["failed"])
        self.assertIn("T(-c)", ri["convention"])
        v = nib.load(os.path.join(proc, "S0_T1w", "image.nii.gz")).affine
        np.testing.assert_allclose(fr["grid_voxel0_ras_mm"], v[:3, 3])
        np.testing.assert_allclose(fr["common_translation_mm"], v[:3, 3] + RTM.INITTP0_DRIFT_MM, atol=1e-6)
        np.testing.assert_allclose(fr["template_cras_mm"],
                                   np.subtract(fr["tool_template_cras_mm"], fr["common_translation_mm"]), atol=1e-9)
        self.assertGreaterEqual(chk["min_brain_inside_frac"], 0.999)
        self.assertLess(fr["uncorrected_min_brain_inside_frac"], 0.5)     # the check has power on this offset
        self.assertLess(fr["centrality_mean_mm"], 1e-6)
        self.assertLess(fr["centrality_at_brain_centre_mm"], 1e-9)
        self.assertEqual(chk["thresholds"]["brain_inside_frac"], RT.FRAME_THRESHOLDS["brain_inside_frac"])
        # inv_world = T(-c) M_i = the stand-in's central maps g truth_i, g = mean_j truth_j^-1
        truth = [np.loadtxt(os.path.join(proc, s, RT.TRUTH_FILE)) for s in members]
        g = np.mean([np.linalg.inv(t) for t in truth], axis=0)
        z = np.load(os.path.join(out, "robust_template_affine", "PA", "fields", "matrices.npz"))
        self.assertEqual([str(s) for s in z["subjects"]], members)
        np.testing.assert_allclose(z["inv_world"], np.stack([g @ t for t in truth]), atol=1e-5)
        self.assertIn("shifted by -c", str(z["note"]))

    def test_affine_checks_fail_without_the_shift(self):
        """Patched wrapper: shift not removed (c = 0), removed with the wrong sign (-c), or applied to our
        maps but not to the tool's outputs: the production checks reject the patient."""
        proc = self._processed("affine", n=4)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w", "S3_T1w"]})
        real = RT.common_translation
        cases = (("not removed", mock.patch.object(RT, "common_translation", lambda maps, b: np.zeros(3)), {"frame"}),
                 ("wrong sign", mock.patch.object(RT, "common_translation", lambda maps, b: -real(maps, b)), {"frame"}),
                 ("tool outputs not shifted", mock.patch.object(RT, "tool_frame_to_atlas", lambda shift, a: a),
                  {"mapmovhdr", "mapmov", "template"}))
        for k, (name, patch, expect) in enumerate(cases):
            with self.subTest(name), patch:
                out = os.path.join(self.tmp, "out%d" % k)
                with quiet() as buf:
                    rc = RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "affine")
                self.assertEqual(rc, 1, buf.getvalue())
                self.assertIn("checks FAILED", buf.getvalue())
                chk = RT._load_json(os.path.join(out, "_robust_template_work", "affine", "PA", "rt_check.json"))
                self.assertTrue(expect <= set(chk["failed"]), chk["failed"])
                self.assertEqual(sorted(os.listdir(os.path.join(out, "robust_template_affine", "PA"))), ["fields_failed"])

    def test_self_test_fails_without_the_shift(self):
        with mock.patch.object(RT, "common_translation", lambda maps, b: np.zeros(3)), small_affine_selftest():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ok = RT.self_test(RT.RobustTemplate(self.fs))
        self.assertFalse(ok)
        fails = [ln for ln in buf.getvalue().splitlines() if " FAIL " in ln]
        self.assertTrue(fails and all(ln.startswith("affine") for ln in fails), "\n".join(fails))
        for expect in ("frame: with c removed", "centrality", "all production checks pass"):
            self.assertTrue(any(expect in ln for ln in fails), "%s\n%s" % (expect, "\n".join(fails)))

    def test_affine_two_scan_group_fails_before_the_tool(self):
        """With --inittp 0 the tool's 2-scan path registers nothing: the wrapper refuses the group before
        calling the tool; the other patients run."""
        proc = self._processed("affine", n=5)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"], "PB": ["S3_T1w", "S4_T1w"]})
        out = os.path.join(self.tmp, "out")
        argv_log = os.path.join(self.tmp, "argv.log")
        with env_vars(MOCK_RT_ARGV_LOG=argv_log), quiet() as buf:
            self.assertEqual(RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "affine"), 1)
        self.assertIn("PB FAILED: ValueError: group PB has 2 scans: with --inittp 0", buf.getvalue())
        calls = [c for c in _read(argv_log).splitlines() if c != "--version"]
        self.assertEqual(len(calls), 1)
        self.assertIn("S0_T1w", calls[0])
        self.assertNotIn("S4_T1w", calls[0])
        work = os.path.join(out, "_robust_template_work", "affine")
        self.assertTrue(os.path.isfile(os.path.join(work, "PA", "run_info.json")))
        self.assertIn("needs >= 3", _read(os.path.join(work, "PB", "error.txt")))

    def test_too_small_affine_phantoms_fail_like_the_tool(self):
        """The previous fixture (affine phantoms 56 x 64 x 48) with the stand-in's size check on fails as
        the real binary did in job 10843719: the rigid part passes on that grid (default path, registered
        down to pyramid level 0 only), both affine patients stop in the tool at the first registration of
        the --inittp 0 path (rc 251, "insufficient resoltuion")."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), env_vars(MOCK_RT_ANY_SIZE=None), small_affine_selftest():
            ok = RT.self_test(RT.RobustTemplate(self.fs))
        self.assertFalse(ok)
        out = buf.getvalue()
        fails = [ln for ln in out.splitlines() if " FAIL " in ln]
        self.assertTrue(fails and all(ln.startswith("affine") for ln in fails), "\n".join(fails))
        for g in ("PA", "PB"):
            self.assertTrue(any(ln.startswith("affine %s: tool ran and the outputs were converted" % g)
                                for ln in fails), g)
            self.assertIn("%s FAILED: RuntimeError: mri_robust_template failed (rc 251" % g, out)
        for msg in ("running multi-resolutional registration on TP 1",
                    "error: Input images have insufficient resoltuion."):
            self.assertIn(msg, out)
        self.assertIn("SELF-TEST FAILED", out)

    def test_affine_without_inittp0_fails_like_the_tool(self):
        """The stand-in fails the affine initialisation to a time point like the real tool (rc 1 MatrixLog
        with >= 3 scans, rc 252 LTAgetV2V with 2): the reason for --inittp 0 in the preset."""
        proc = self._processed("affine", n=5)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"], "PB": ["S3_T1w", "S4_T1w"]})
        out = os.path.join(self.tmp, "out")
        old = ["--average", "1", "--sat", "4.685", "--iscale", "--affine"]
        with mock.patch.dict(RT.PRESETS, {"affine": old}), quiet():
            self.assertEqual(RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out), "affine"), 1)
        work = os.path.join(out, "_robust_template_work", "affine")
        self.assertIn("MatrixLog Error", _read(os.path.join(work, "PA", "robust_template.log")))
        self.assertIn("rc 1,", _read(os.path.join(work, "PA", "error.txt")))
        self.assertIn("LTAgetV2V", _read(os.path.join(work, "PB", "robust_template.log")))
        self.assertIn("rc 252,", _read(os.path.join(work, "PB", "error.txt")))

    def test_frame_correction_follows_the_flags(self):
        """Rigid preset: no frame correction (no frame record, the thresholds as before). Rigid given
        --rt-args='--inittp 0' hits the same frame offset and gets the same correction."""
        proc = self._processed("rigid", n=3)
        gdir = self._groups({"PA": ["S0_T1w", "S1_T1w", "S2_T1w"]})
        for tag, extra, gauge in (("preset", "", False), ("inittp0", "--inittp 0", True)):
            with self.subTest(tag):
                out = os.path.join(self.tmp, "out_" + tag)
                with quiet() as buf:
                    rc = RT.run_groups(RT.RobustTemplate(self.fs), self._args(proc, gdir, out, rt_args=extra), "rigid")
                self.assertEqual(rc, 0, buf.getvalue())
                chk = RT._load_json(os.path.join(out, "_robust_template_work", "rigid", "PA", "rt_check.json"))
                self.assertTrue(chk["pass"], chk["failed"])
                self.assertEqual("frame" in chk, gauge)
                self.assertEqual("brain_inside_frac" in chk["thresholds"], gauge)
                self.assertEqual(chk["thresholds"] == RT.THRESHOLDS, not gauge)
                if gauge:
                    self.assertGreater(chk["frame"]["common_translation_norm_mm"], 20.0)
                    self.assertLess(chk["frame"]["centrality_mean_mm"], 0.5)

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

    def test_selftest_only(self):
        r, calls = self.run_script(SELFTEST_ONLY="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls, ["baselines/robust_template/run_robust_template.py --self-test --fs-home %s" % self.fs])
        self.assertIn("== self-test only", r.stdout)
        self.assertIn("JOB TIMING", r.stdout)
        self.assertNotIn("sbatch slurm/eval_miriad.sh", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "results")))       # no groups, nothing in OUT
        r, calls = self.run_script(SELFTEST_ONLY="1", STUB_FAIL="--self-test")
        self.assertEqual(r.returncode, 3)
        self.assertIn("self-test FAILED", r.stdout)
        self.assertEqual(len(calls), 1)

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
