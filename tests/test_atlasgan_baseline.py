"""Atlas-GAN learned-template baseline (baselines/atlasgan): numpy field conversion and per-iteration
draws (TF-free), and the synthetic self-test groups (skipped without TensorFlow; the upstream group
also needs env ATLASGAN_DIR = clone of neel-dey/Atlas-GAN at 4f30012).

Run alone: python -m unittest tests.test_atlasgan_baseline -v
"""
import importlib.util
import os

HAS_TF = importlib.util.find_spec("tensorflow") is not None
if HAS_TF:
    import tests.tf_setup  # noqa: F401  (TF32 off, GPU memory limit; before any other TF import)

import contextlib  # noqa: E402
import io  # noqa: E402
import unittest  # noqa: E402

import numpy as np  # noqa: E402

from baselines.atlasgan import convert as C  # noqa: E402
from baselines.atlasgan import data as D  # noqa: E402

ATLASGAN_DIR = os.environ.get("ATLASGAN_DIR", "")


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
