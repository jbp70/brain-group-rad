"""PET template experiment FEAT-002 (plan D5-D8): resumable ANTs template iterations
(baselines/ants/run_ants_groupwise.py --resume-iterations), the MultiMorph group wrapper
(baselines/multimorph/run_multimorph_group.py, numpy parts only: no torch, no MultiMorph clone) and
the job scripts slurm/ants_groupwise.sh / slurm/multimorph_group.sh (headers, bash -n, stub runs).
TF-free; ANTs is replaced by executable stubs.

Run alone: python -m unittest tests.test_pet_baselines -v
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

from evaluation import fields as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANTS_PY = os.path.join(REPO, "baselines", "ants", "run_ants_groupwise.py")
MM_PY = os.path.join(REPO, "baselines", "multimorph", "run_multimorph_group.py")
ANTS_SH = os.path.join(REPO, "slurm", "ants_groupwise.sh")
MM_SH = os.path.join(REPO, "slurm", "multimorph_group.sh")
LOGS = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/logs"
PT_SIF = "/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif"
BASH = shutil.which("bash")
SCRIPT_ENV = ("TYPE", "PROCESSED", "OUT", "LABEL_NAME", "ITERATIONS", "ANTS_ARGS", "NO_LINEAR", "MAX_SUBJECTS",
              "SUBJECTS_FILE", "SKIP_TEMPLATE", "SKIP_SELFTEST", "ANTSPATH", "RESUMABLE", "PROJ", "REPO", "SIF",
              "MM", "MODEL", "THREADS", "FORCE", "BGR_DRY_RUN", "SCRATCH_ROOT", "SLURM_JOB_ID",
              "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "TMPDIR", "STUB_FAIL_SELFTEST")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(path):
    with open(path) as f:
        return f.read()


def _json(path):
    with open(path) as f:
        return json.load(f)


def _exe(path, body):
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


AG = _load(ANTS_PY, "run_ants_groupwise_under_test")
MMG = _load(MM_PY, "run_multimorph_group_under_test")

# Fake antsMultivariateTemplateConstruction2.sh: log the argv, count the calls, fail on call
# $FAKE_FAIL_ITER, else "build" the template by copying the last input into T_template0.nii.gz.
FAKE_TC = r'''#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_LOG"
n=$(( $(cat "$FAKE_COUNTER" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_COUNTER"
if [ -n "${FAKE_FAIL_ITER:-}" ] && [ "$FAKE_FAIL_ITER" = "$n" ]; then exit 1; fi
for last; do :; done
cp "$last" T_template0.nii.gz
'''


def _processed(root, n=3, suffix="_T1w", meta=False, shape=(4, 5, 6)):
    for i in range(n):
        pid = "P%03d" % i
        d = os.path.join(root, pid + suffix)
        os.makedirs(d)
        nib.save(nib.Nifti1Image(np.full(shape, float(i + 1), np.float32), np.eye(4)), os.path.join(d, "image.nii.gz"))
        nib.save(nib.Nifti1Image(np.ones(shape, np.int16), np.eye(4)), os.path.join(d, "labels_synthseg.nii.gz"))
        if meta:
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump({"row": {"subject": pid}, "status": "completed"}, f)
    return root


class TestAntsResumable(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pet_ants_")
        self.bin = os.path.join(self.tmp, "ants_bin")
        os.makedirs(self.bin)
        for b in ("antsRegistration", "antsApplyTransforms", "ANTSpexec.sh"):
            _exe(os.path.join(self.bin, b), "#!/bin/sh\nexit 0\n")
        _exe(os.path.join(self.bin, "antsMultivariateTemplateConstruction2.sh"), FAKE_TC)
        self.flog = os.path.join(self.tmp, "fake.log")
        self.ants = AG.Ants(self.bin)
        self.ants.env.update(FAKE_LOG=self.flog, FAKE_COUNTER=os.path.join(self.tmp, "counter"))
        self.ants.env.pop("FAKE_FAIL_ITER", None)
        self.subs = AG.find_subjects(_processed(os.path.join(self.tmp, "proc")), "synthseg")
        self.work = os.path.join(self.tmp, "out", "deformable_nolinear", "work")
        self.extra = ["-q", "20x10x5"]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def calls(self):
        return _read(self.flog).splitlines() if os.path.exists(self.flog) else []

    def resumable(self, iterations, subs=None, extra=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return AG.template_construction_resumable(
                self.ants, subs or self.subs, self.work, "deformable", iterations, 2,
                self.extra if extra is None else extra, os.path.join(self.work, "tc.log"), True)

    def test_per_iteration_argv(self):
        self.resumable(2)
        calls = self.calls()
        self.assertEqual(len(calls), 2, calls)
        names = " ".join(s["dir"] + ".nii.gz" for s in self.subs)
        z1 = os.path.abspath(os.path.join(self.work, "iter_1", "T_template0.nii.gz"))
        for c in calls:
            self.assertIn(" -i 1 ", c)
            self.assertIn(" -r 0 -l 0 ", c)
            self.assertIn(" -c 2 -j 2 ", c)
            self.assertIn(" ".join(AG.PRESETS["deformable"] + self.extra), c)
            self.assertTrue(c.endswith(" " + names), c)
        self.assertNotIn(" -z ", calls[0])
        self.assertEqual(calls[1].count(" -z "), 1)
        self.assertIn(" -q 20x10x5 -z %s %s" % (z1, names), calls[1])
        self.assertTrue(os.path.isfile(os.path.join(self.work, "iter_2", "T_template0.nii.gz")))

    def test_marker_contents(self):
        total = self.resumable(2)
        m = _json(os.path.join(self.work, "iterations.json"))
        self.assertEqual(m["version"], 1)
        self.assertEqual(m["iterations_total"], 2)
        self.assertEqual(m["subjects"], [s["dir"] for s in self.subs])
        self.assertEqual(m["args"], [str(a) for a in AG.PRESETS["deformable"] + self.extra])
        self.assertEqual([d["iteration"] for d in m["done"]], [1, 2])
        for d in m["done"]:
            self.assertTrue(os.path.isabs(d["template"]) and os.path.isfile(d["template"]), d)
            self.assertGreaterEqual(d["seconds"], 0.0)
            self.assertRegex(d["end"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")
        self.assertAlmostEqual(total, sum(d["seconds"] for d in m["done"]))
        self.assertFalse([f for f in os.listdir(self.work) if f.endswith(".tmp")])

    def test_rerun_after_completion_runs_nothing(self):
        t1 = self.resumable(2)
        self.assertEqual(len(self.calls()), 2)
        t2 = self.resumable(2)
        self.assertEqual(len(self.calls()), 2)
        self.assertAlmostEqual(t1, t2)

    def test_crash_then_resume(self):
        self.ants.env["FAKE_FAIL_ITER"] = "2"
        with self.assertRaises(RuntimeError):
            self.resumable(3)
        m = _json(os.path.join(self.work, "iterations.json"))
        self.assertEqual([d["iteration"] for d in m["done"]], [1])
        it1 = os.path.join(self.work, "iter_1", "T_template0.nii.gz")
        mtime = os.path.getmtime(it1)
        self.ants.env.pop("FAKE_FAIL_ITER")
        self.resumable(3)
        calls = self.calls()
        self.assertEqual(len(calls), 4, calls)       # 1 ok, 1 failed, then iterations 2 and 3
        self.assertIn(" -z %s " % os.path.abspath(it1), calls[2])
        self.assertIn(" -z %s " % os.path.abspath(os.path.join(self.work, "iter_2", "T_template0.nii.gz")), calls[3])
        self.assertEqual(os.path.getmtime(it1), mtime)
        m = _json(os.path.join(self.work, "iterations.json"))
        self.assertEqual([d["iteration"] for d in m["done"]], [1, 2, 3])

    def test_mismatch_raises(self):
        self.resumable(1)
        with self.assertRaises(AG.ResumeError):
            self.resumable(2, subs=self.subs[:2])
        with self.assertRaises(AG.ResumeError):
            self.resumable(2, extra=["-q", "10x5x2"])
        self.assertEqual(len(self.calls()), 1)

    def test_refuses_linear(self):
        for ttype, no_linear in (("affine", True), ("rigid", True), ("deformable", False)):
            with self.assertRaises(AG.ResumeError):
                AG.template_construction_resumable(self.ants, self.subs, self.work, ttype, 2, 2, [],
                                                   os.path.join(self.tmp, "x.log"), no_linear)
        self.assertEqual(self.calls(), [])

    def test_run_type_timing(self):
        orig = AG.convert
        AG.convert = lambda *a, **k: {"pass": True}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                AG.run_type(self.ants, self.subs, os.path.join(self.tmp, "out"), "deformable", 2, 2, self.extra,
                            no_linear=True, name="deformable_nolinear", resume_iterations=True)
                AG.run_type(self.ants, self.subs, os.path.join(self.tmp, "out2"), "deformable", 2, 2, self.extra,
                            no_linear=True, name="deformable_nolinear")
        finally:
            AG.convert = orig
        d = os.path.join(self.tmp, "out", "deformable_nolinear")
        t = _json(os.path.join(d, "timing.json"))
        ri = _json(os.path.join(d, "run_info.json"))
        self.assertTrue(t["resume_iterations"] and ri["resume_iterations"])
        self.assertEqual(len(t["iteration_s"]), 2)
        self.assertAlmostEqual(t["template_construction_s"], sum(t["iteration_s"]))
        self.assertEqual(ri["iteration_s"], t["iteration_s"])
        d2 = os.path.join(self.tmp, "out2", "deformable_nolinear")
        for f in ("timing.json", "run_info.json"):
            self.assertNotIn("resume_iterations", _json(os.path.join(d2, f)))
            self.assertNotIn("iteration_s", _json(os.path.join(d2, f)))
        self.assertFalse(os.path.exists(os.path.join(d2, "work", "iterations.json")))
        calls = self.calls()
        self.assertEqual(len(calls), 3, calls)       # 2 resumable + 1 continuous
        self.assertIn(" -i 2 ", calls[2])

    def test_main_rejections(self):
        base = ["--processed-dir", os.path.join(self.tmp, "proc"), "--out", os.path.join(self.tmp, "o"),
                "--ants-path", self.bin]
        err = io.StringIO()
        for argv in (["--type", "rigid", "--resume-iterations", "--groups-dir", self.tmp] + base,
                     ["--type", "affine", "--resume-iterations"] + base,
                     ["--type", "deformable", "--resume-iterations"] + base):
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err), \
                    contextlib.redirect_stdout(io.StringIO()):
                AG.main(argv)
            self.assertEqual(cm.exception.code, 2, argv)
        self.assertIn("--resume-iterations does not apply to --groups-dir", err.getvalue())
        self.assertEqual(self.calls(), [])

    def test_help_lists_flags(self):
        r = subprocess.run([sys.executable, ANTS_PY, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, cwd=REPO)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("--resume-iterations", r.stdout)
        self.assertIn("--self-test-resume", r.stdout)


class TestMultiMorphHelpers(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pet_mm_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_import_has_no_torch(self):
        code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('m', %r); "
                "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "print('TORCH' if 'torch' in sys.modules else 'NO_TORCH')" % MM_PY)
        r = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, cwd=REPO)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "NO_TORCH")

    def test_memory_estimate(self):
        self.assertAlmostEqual(MMG.memory_estimate_gib(101), 239.0 * 1.1)
        self.assertAlmostEqual(MMG.memory_estimate_gib(202), 2 * 239.0 * 1.1)
        self.assertLess(MMG.memory_estimate_gib(101), 300)
        self.assertGreater(MMG.memory_estimate_gib(202), 300)

    def test_memory_guard(self):
        proc = os.path.join(self.tmp, "proc")
        for i in range(202):
            d = os.path.join(proc, "P%03d_PET" % i)
            os.makedirs(d)
            for f in ("image.nii.gz", "labels_synthseg.nii.gz"):
                open(os.path.join(d, f), "w").close()
        mm = os.path.join(self.tmp, "mm")
        os.makedirs(os.path.join(mm, "src"))
        out = os.path.join(self.tmp, "out")
        argv = ["--multimorph-dir", mm, "--processed-dir", proc, "--out", out, "--mem-gb", "300"]
        with contextlib.redirect_stdout(io.StringIO()) as so:
            rc = MMG.main(argv)
        self.assertEqual(rc, 3)
        self.assertIn("REFUSED", so.getvalue())
        self.assertFalse(os.path.exists(os.path.join(out, "run_info.json")))
        sf = os.path.join(self.tmp, "n101.txt")
        with open(sf, "w") as f:
            f.write("\n".join("P%03d_PET" % i for i in range(0, 202, 2)) + "\n")
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            MMG.main(argv + ["--subjects-file", sf])     # passes the guard, stops at the missing model
        self.assertIn("model not found", str(cm.exception.code))
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            MMG.main(argv + ["--force"])
        self.assertIn("model not found", str(cm.exception.code))
        os.makedirs(out)
        open(os.path.join(out, "run_info.json"), "w").close()
        with contextlib.redirect_stdout(io.StringIO()) as so:
            self.assertEqual(MMG.main(argv), 0)
        self.assertIn("already done", so.getvalue())

    def test_field_convention_shift(self):
        shape = (8, 9, 10)
        vol = np.random.RandomState(0).rand(*shape).astype(np.float32)
        raw = np.zeros((3,) + shape, np.float32)
        raw[0] = 2.0
        f = MMG.field_to_xyz3(raw)
        self.assertEqual(f.shape, shape + (3,))
        self.assertEqual(f.dtype, np.float32)
        self.assertTrue(np.all(f[..., 0] == 2.0) and np.all(f[..., 1:] == 0))
        disp = F.Convention("xyz", "+++", "mm").to_canonical(f, (1.0, 1.0, 1.0))
        out = F.warp(vol, disp, order=1)
        np.testing.assert_allclose(out[:-2], vol[2:], atol=1e-6)
        np.testing.assert_array_equal(out[-2:], 0)
        with self.assertRaises(ValueError):
            MMG.field_to_xyz3(np.zeros(shape + (3,)))

    def test_write_subject_outputs(self):
        shape = (4, 5, 6)
        aff = np.diag([1.0, 1.0, 1.0, 1.0])
        aff[:3, 3] = (-2, 3, 5)
        fld = np.ones(shape + (3,), np.float32)
        seg = np.full(shape, 7.0)
        p = MMG.write_subject_outputs(self.tmp, "P001_PET", aff, fld, -fld, np.zeros(shape), seg)
        self.assertEqual(sorted(os.listdir(self.tmp)),
                         sorted("P001_PET_%s.nii.gz" % k for k in ("fwd", "inv", "moved", "moved_seg")))
        for k in ("fwd", "inv", "moved", "moved_seg"):
            img = nib.load(p[k])
            np.testing.assert_allclose(img.affine, aff)
        self.assertEqual(nib.load(p["fwd"]).shape, shape + (3,))
        self.assertEqual(np.asarray(nib.load(p["moved_seg"]).dataobj).dtype, np.int32)
        self.assertTrue(np.all(np.asarray(nib.load(p["inv"]).dataobj) == -1))

    def test_subject_selection(self):
        proc = _processed(os.path.join(self.tmp, "proc"), n=4, suffix="_PET", meta=True)
        os.makedirs(os.path.join(proc, "_qc"))          # QC folder without image.nii.gz is ignored
        subs = MMG.select_subjects(proc, "synthseg")
        self.assertEqual([s["subject"] for s in subs], ["P000", "P001", "P002", "P003"])
        sf = os.path.join(self.tmp, "ids.txt")
        with open(sf, "w") as f:
            f.write("P002\nP000\n")
        self.assertEqual([s["dir"] for s in MMG.select_subjects(proc, "synthseg", sf)], ["P002_PET", "P000_PET"])
        with open(sf, "w") as f:
            f.write("P003_PET\nP001_PET\n")
        self.assertEqual([s["subject"] for s in MMG.select_subjects(proc, "synthseg", sf)], ["P003", "P001"])
        with open(sf, "w") as f:
            f.write("P009\nP001\n")
        with self.assertRaises(ValueError):
            MMG.select_subjects(proc, "synthseg", sf)

    def test_default_mem_gb(self):
        old = os.environ.get("SLURM_MEM_PER_NODE")
        try:
            os.environ["SLURM_MEM_PER_NODE"] = "307200"
            self.assertAlmostEqual(MMG.default_mem_gb(), 300.0)
        finally:
            if old is None:
                os.environ.pop("SLURM_MEM_PER_NODE", None)
            else:
                os.environ["SLURM_MEM_PER_NODE"] = old


class TestScriptsStatic(unittest.TestCase):

    def test_headers(self):
        for path, cpus, mem, time_, sif in ((MM_SH, 20, "300G", "12:00:00", PT_SIF),
                                             (ANTS_SH, 24, "120G", "120:00:00", None)):
            text = _read(path)
            with self.subTest(os.path.basename(path)):
                self.assertNotIn("\r", text)
                self.assertTrue(all(ord(c) < 128 for c in text))
                self.assertNotIn("entre", text.lower())
                for line in ("#SBATCH -A qtim", "#SBATCH -p basic", "#SBATCH -N 1", "#SBATCH --ntasks-per-node=1",
                             "#SBATCH --cpus-per-task=%d" % cpus, "#SBATCH --mem=%s" % mem,
                             "#SBATCH --time=%s" % time_,
                             "#SBATCH --output=%s/%%x-%%j.out" % LOGS, "#SBATCH --error=%s/%%x-%%j.err" % LOGS):
                    self.assertIn(line + "\n", text)
                self.assertNotIn("--gpus", text)
                self.assertNotIn("--nv", text)
                self.assertIn("DO NOT submit without Jay's approval", text)
                self.assertNotRegex(text, r"(?m)^\s*sbatch ")
                if sif:
                    self.assertIn(sif, text)
                for ln in text.splitlines():
                    if ln.lstrip().startswith("singularity exec"):
                        self.assertIn("</dev/null", text[text.index(ln):text.index(ln) + len(ln) + 120])
        self.assertIn("#SBATCH --job-name=bgr-mm\n", _read(MM_SH))
        ants = _read(ANTS_SH)
        self.assertIn("--time=168:00:00 --mem=160G", ants)
        self.assertIn("61.9 h x 9/5 = ~111 h", ants)
        self.assertIn("metric CC", ants)
        self.assertIn("INFEASIBLE", _read(MM_SH))

    @unittest.skipIf(BASH is None, "bash not available")
    def test_bash_syntax(self):
        for path in (MM_SH, ANTS_SH):
            r = subprocess.run([BASH, "-n", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True)
            self.assertEqual(r.returncode, 0, r.stderr)


# Stub `singularity`: drop the container options, run the inner bash -c on the host. Stub `python`:
# log the argv (without -u); STUB_FAIL_SELFTEST=1 makes any --self-test* call fail.
STUB_PY = r'''#!%(py)s
import os, sys
a = sys.argv[1:]
if a and a[0] == "-u":
    a = a[1:]
with open(%(log)r, "a") as f:
    f.write(" ".join(a) + "\n")
if os.environ.get("STUB_FAIL_SELFTEST") and any(x.startswith("--self-test") for x in a):
    sys.exit(1)
'''
STUB_SING = '''#!/bin/sh
while [ $# -gt 0 ] && [ "$1" != "bash" ]; do shift; done
exec "$@"
'''


@unittest.skipIf(BASH is None, "bash not available")
class TestScriptStubRuns(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pet_stub_")
        self.log = os.path.join(self.tmp, "calls.log")
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        for name, body in (("python", STUB_PY % {"py": sys.executable, "log": self.log}),
                           ("singularity", STUB_SING), ("git", "#!/bin/sh\nexit 0\n")):
            _exe(os.path.join(bindir, name), body)
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(self.repo)
        env = {k: v for k, v in os.environ.items() if k not in SCRIPT_ENV}
        env.update(PATH=bindir + os.pathsep + os.environ.get("PATH", ""), PROJ=self.tmp, REPO=self.repo,
                   SIF=os.path.join(self.tmp, "x.sif"), SCRATCH_ROOT=os.path.join(self.tmp, "scratch"),
                   TMPDIR=os.path.join(self.tmp, "tmpdir"), PROCESSED=os.path.join(self.tmp, "proc"),
                   OUT=os.path.join(self.tmp, "out"))
        self.env = env

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, path, **extra):
        env = dict(self.env)
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        if os.path.exists(self.log):
            os.remove(self.log)
        r = subprocess.run([BASH, path], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, stdin=subprocess.DEVNULL)
        calls = _read(self.log).splitlines() if os.path.exists(self.log) else []
        return r, calls

    def test_ants_resumable_flag(self):
        base = dict(TYPE="deformable", NO_LINEAR="1", LABEL_NAME="synthseg")
        r, calls = self.run_script(ANTS_SH, **base)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(calls), 2, calls)
        self.assertTrue(calls[0].startswith("baselines/ants/run_ants_groupwise.py --self-test --ants-path "), calls[0])
        self.assertTrue(calls[1].endswith(" --no-linear"), calls[1])
        for c in calls:
            self.assertNotIn("resume", c)
        r0, calls0 = self.run_script(ANTS_SH, RESUMABLE="0", **base)
        self.assertEqual(calls0, calls)
        r2, calls2 = self.run_script(ANTS_SH, RESUMABLE="1", **base)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertEqual(len(calls2), 3, calls2)
        self.assertEqual(calls2[0], calls[0])
        self.assertEqual(calls2[1], calls[0].replace("--self-test ", "--self-test-resume "))
        self.assertEqual(calls2[2], calls[1] + " --resume-iterations")
        r3, calls3 = self.run_script(ANTS_SH, RESUMABLE="1", SKIP_SELFTEST="1", **base)
        self.assertEqual(calls3, [calls2[2]])
        r4, calls4 = self.run_script(ANTS_SH, RESUMABLE="1", STUB_FAIL_SELFTEST="1", **base)
        self.assertEqual(r4.returncode, 3)
        self.assertEqual(len(calls4), 1, calls4)

    def test_multimorph_runs(self):
        r, calls = self.run_script(MM_SH, SLURM_CPUS_PER_TASK="20")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(calls), 2, calls)
        mm = os.path.join(self.tmp, "baselines", "multimorph")
        self.assertEqual(calls[0], "baselines/multimorph/run_multimorph_group.py --self-test --multimorph-dir " + mm)
        self.assertEqual(calls[1], "baselines/multimorph/run_multimorph_group.py --multimorph-dir %s --model "
                         "%s/trained_models/model_cvpr.pt --processed-dir %s --label-name synthseg --out %s "
                         "--threads 20" % (mm, mm, self.env["PROCESSED"], self.env["OUT"]))
        self.assertTrue(os.path.isdir(os.path.join(self.tmp, "scratch", "manual")))
        r2, calls2 = self.run_script(MM_SH, SKIP_SELFTEST="1", SUBJECTS_FILE="/x/s.txt", FORCE="1", THREADS="8",
                                     LABEL_NAME="train18")
        self.assertEqual(len(calls2), 1, calls2)
        self.assertTrue(calls2[0].endswith(" --label-name train18 --out %s --threads 8 --subjects-file /x/s.txt "
                                           "--force" % self.env["OUT"]), calls2[0])
        r3, calls3 = self.run_script(MM_SH, STUB_FAIL_SELFTEST="1")
        self.assertEqual(r3.returncode, 3)
        self.assertEqual(len(calls3), 1)
        r4, calls4 = self.run_script(MM_SH, BGR_DRY_RUN="1")
        self.assertEqual(r4.returncode, 0, r4.stderr)
        self.assertEqual(calls4, [])
        self.assertIn("RUN self-test: python -u baselines/multimorph/run_multimorph_group.py --self-test", r4.stdout)
        self.assertIn("RUN run: python -u baselines/multimorph/run_multimorph_group.py --multimorph-dir", r4.stdout)
        r5, calls5 = self.run_script(MM_SH, PROCESSED=None)
        self.assertNotEqual(r5.returncode, 0)
        self.assertIn("set PROCESSED", r5.stderr)
        self.assertEqual(calls5, [])


if __name__ == "__main__":
    unittest.main()
