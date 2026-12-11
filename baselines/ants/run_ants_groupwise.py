"""ANTs groupwise template construction (rigid / affine / deformable SyGN) in the MultiMorph format.

Runs ``antsMultivariateTemplateConstruction2.sh`` (Avants et al. 2010, SyGN; ANTs 2.4.4) on all
subjects of a processed dataset (one common grid), then converts every subject's final
transforms into the evaluation format shared with baselines/brainmorph and baselines/synthmorph
(``--components xyz --signs +++ --units mm``, see evaluation/fields.py):

    <out>/<type>/<subject_dir>_fwd.nii.gz   [X,Y,Z,3] mm, atlas grid: x + fwd(x) = atlas -> subject
    <out>/<type>/<subject_dir>_inv.nii.gz   [X,Y,Z,3] mm, subject grid: y + inv(y) = subject -> atlas
    <out>/<type>/<subject_dir>_moved.nii.gz / _moved_seg.nii.gz, atlas.nii.gz, atlas_seg.nii.gz
    <out>/<type>/matrices.npz               rigid / affine: 4x4 fwd / inv (voxel and world mm)
    <out>/<type>/ants_template0.nii.gz      ANTs' own final template (one shape update later)
    <out>/<type>/ants_check.json            our moved image vs ANTs' WarpedToTemplate, field checks
    <out>/<type>/work/                      ANTs working folder (transforms, logs)

Transforms: the script registers every subject (moving) to the template (fixed). fwd is the
composite ``-t <s>1Warp.nii.gz -t <s>0GenericAffine.mat`` (ANTs' own command for warping the
subject into template space; affine only for rigid / affine), inv is
``-t [<s>0GenericAffine.mat,1] -t <s>1InverseWarp.nii.gz``; both are written as dense
displacement fields by antsApplyTransforms (``-o [field,1]``, physical LPS mm) on the processed
grid and converted to grid-axis mm. For rigid / affine inv is the exact inverse; for SyN it is
ANTs' inverse warp. The transforms of the last iteration map to the template BEFORE the final
shape update, so atlas.nii.gz is the mean of our moved images (consistent with the fields);
ANTs' final template is kept for reference.

Defaults per type (override with --ants-args, appended last so they win):
    rigid       -t Rigid  -m MI -q 1000x500x250x100 -f 6x4x2x1 -s 4x2x1x0vox
    affine      -t Affine -m MI -q 1000x500x250x100 -f 6x4x2x1 -s 4x2x1x0vox  (Rigid then Affine)
    deformable  -t SyN    -m CC -q 100x100x70x20    -f 6x4x2x1 -s 3x2x1x0vox  (Rigid + Affine (MI) + SyN)
    all         -i 4 template iterations, -r 1 (rigid init to the initial average), -n 0 (inputs are
                already bias corrected), -c 2 -j <cpus> local parallel, ITK threads 1 per registration
    --no-linear deformable for pre-aligned inputs: -r 0 -l 0 (SyN only; 0GenericAffine.mat = identity),
                results in <out>/deformable_nolinear/
    --resume-iterations  with --type deformable --no-linear only: one -i 1 call per template
                iteration, iteration k > 1 started from iteration k - 1's template (-z), marker
                <out>/deformable_nolinear/work/iterations.json; a resubmission of the identical command
                continues after the last finished iteration (template_construction_resumable).
                Checked against one continuous call by --self-test-resume.

Patient-level mode (--groups-dir, MIRIAD; rigid / affine only): one template construction per group
file of ``python -m evaluation.groups write-groups``, --parallel-groups patients at a time with
--cpus / --parallel-groups registrations each. Outputs in the layout of slurm/eval_miriad.sh:
<out>/ants_<type>/<group>/fields/{matrices.npz, atlas.nii.gz, atlas_seg.nii.gz} (no dense fields;
evaluate with --matrices), <out>/ants_<type>/groups/, and per group <out>/_ants_work/<type>/<group>/
(ANTs .mat transforms, logs, ants_check.json, timing, run_info.json = done marker; finished
groups are skipped, ANTs' images are deleted unless --keep-work). See slurm/ants_miriad.sh.

Timing: <out>/<name>/timing.json and a "TIMING" log line: wall clock of the ANTs template
construction alone (the number to report), its CPU-hours (wall x CPUs), and our conversion.

Run with numpy/scipy/nibabel python (e.g. tf10_nv.sif) and ANTs reachable via --ants-path:
    python baselines/ants/run_ants_groupwise.py --self-test --ants-path <ANTs bin>
    python baselines/ants/run_ants_groupwise.py --type deformable --processed-dir P --out O --cpus 16
See slurm/ants_groupwise.sh.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import nibabel as nib
import numpy as np
from scipy import io as sio

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402
from evaluation.metrics import MajorityVote  # noqa: E402

DEFAULT_ANTS = "/autofs/cluster/pubsw/2/pubsw/Linux2-2.3-x86_64/packages/ANTS/2.4.4/bin"
PRESETS = {
    "rigid": ["-t", "Rigid", "-m", "MI", "-q", "1000x500x250x100", "-f", "6x4x2x1", "-s", "4x2x1x0vox"],
    "affine": ["-t", "Affine", "-m", "MI", "-q", "1000x500x250x100", "-f", "6x4x2x1", "-s", "4x2x1x0vox"],
    "deformable": ["-t", "SyN", "-m", "CC", "-q", "100x100x70x20", "-f", "6x4x2x1", "-s", "3x2x1x0vox"],
}
PREFIX = "T_"
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
def find_subjects(processed_dir, label_name, subjects_file=None):
    dirs = sorted(d for d in os.listdir(processed_dir)
                  if os.path.isfile(os.path.join(processed_dir, d, "image.nii.gz")))
    if subjects_file:
        with open(subjects_file) as f:
            want = [ln.strip() for ln in f if ln.strip()]
        keep = []
        for w in want:
            m = [d for d in dirs if d == w or d == w + "_T1w"]
            if not m:
                raise FileNotFoundError("subject %s not in %s" % (w, processed_dir))
            keep.append(m[0])
        dirs = keep
    subs = []
    for d in dirs:
        if "." in d:
            raise ValueError("subject folder %r contains '.', which ANTs' file naming truncates" % d)
        lab = os.path.join(processed_dir, d, "labels_%s.nii.gz" % label_name)
        subs.append({"dir": d, "image": os.path.join(processed_dir, d, "image.nii.gz"),
                     "labels": lab if os.path.isfile(lab) else None})
    return subs


def save_nii(arr, affine, path):
    nib.save(nib.Nifti1Image(arr, affine), path)


def apply(m, x):
    return x @ m[:3, :3].T + m[:3, 3]


# ------------------------------------------------------------------ ANTs
class Ants:
    def __init__(self, path, threads=1):
        self.path = os.path.abspath(path)
        for b in ("antsRegistration", "antsApplyTransforms", "antsMultivariateTemplateConstruction2.sh",
                  "ANTSpexec.sh"):
            if not os.access(os.path.join(self.path, b), os.X_OK):
                raise SystemExit("ANTs: %s not found / not executable in %s" % (b, self.path))
        self.env = dict(os.environ)
        self.env["ANTSPATH"] = self.path + "/"
        self.env["PATH"] = self.path + os.pathsep + self.env.get("PATH", "")
        self.env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(int(threads))

    def run(self, args, cwd=None, logfile=None):
        cmd = [os.path.join(self.path, args[0])] + [str(a) for a in args[1:]]
        if logfile:
            with open(logfile, "a") as f:
                f.write("\n$ %s\n" % " ".join(cmd))
                f.flush()
                r = subprocess.run(cmd, cwd=cwd, env=self.env, stdout=f, stderr=subprocess.STDOUT)
        else:
            r = subprocess.run(cmd, cwd=cwd, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            tail = "" if logfile else r.stdout.decode(errors="replace")[-3000:]
            raise RuntimeError("ANTs command failed (%d): %s\n%s" % (r.returncode, " ".join(cmd), tail))

    def field(self, ref, transforms, out):
        """Composite displacement field (physical LPS mm) of ``transforms`` on the grid of ``ref``."""
        args = ["antsApplyTransforms", "-d", 3, "-r", ref, "-o", "[%s,1]" % out, "--float", 0]
        for t in transforms:
            args += ["-t", t]
        self.run(args)


def itk_field_to_grid_mm(path, shape, affine):
    """ITK displacement field (LPS physical mm, [X,Y,Z,1,3]) -> [X,Y,Z,3] mm along the grid axes."""
    d = F.to_xyz3(F.load_array(path), shape, path).astype(np.float64)
    d_ras = d * np.array([-1.0, -1.0, 1.0])
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(0))
    R = affine[:3, :3] / spacing  # columns: grid-axis directions in RAS
    return (d_ras @ R).astype(np.float32)


def read_itk_affine(path):
    """ITK .mat (AffineTransform_{float,double}_3_3 + fixed) -> 4x4 point map in physical LPS
    (fixed/template point -> moving/subject point): y = A (x - c) + c + t."""
    m = sio.loadmat(path)
    key = [k for k in m if k.startswith("AffineTransform")][0]
    p = np.asarray(m[key], np.float64).ravel()
    c = np.asarray(m["fixed"], np.float64).ravel()
    A, t = p[:9].reshape(3, 3), p[9:12]
    out = np.eye(4)
    out[:3, :3] = A
    out[:3, 3] = t + c - A @ c
    return out


def write_itk_affine(path, M):
    """4x4 LPS point map -> ITK .mat (fixed centre 0)."""
    sio.savemat(path, {"AffineTransform_double_3_3": np.concatenate([M[:3, :3].ravel(), M[:3, 3]])[:, None],
                       "fixed": np.zeros((3, 1))}, format="4")


def template_construction(ants, subs, work, ttype, iterations, cpus, extra, log_path, no_linear=False):
    """Run antsMultivariateTemplateConstruction2.sh in ``work`` (inputs symlinked there).

    no_linear (deformable only, for pre-aligned inputs): ``-r 0`` (no rigid alignment of the inputs
    to the initial average) and ``-l 0`` (no Rigid / Affine stages in the pairwise registrations; the
    script then runs a 0-iteration identity Rigid stage + SyN, so <s>0GenericAffine.mat is identity)."""
    os.makedirs(work, exist_ok=True)
    names = []
    for s in subs:
        dst = os.path.join(work, s["dir"] + ".nii.gz")
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(s["image"]), dst)
        names.append(s["dir"] + ".nii.gz")
    par = ["-c", 2, "-j", cpus] if cpus > 1 else ["-c", 0]
    lin = ["-r", 0, "-l", 0] if no_linear else ["-r", 1]
    args = (["antsMultivariateTemplateConstruction2.sh", "-d", 3, "-o", PREFIX, "-i", iterations,
             "-n", 0] + lin + par + PRESETS[ttype] + list(extra) + names)
    log("ANTs template construction (%s%s, %d subjects, log %s)" % (
        ttype, ", no rigid/affine stages" if no_linear else "", len(subs), log_path))
    ants.run(args, cwd=work, logfile=log_path)


ITER_MARKER = "iterations.json"


class ResumeError(ValueError):
    """--resume-iterations refused: wrong type, or the marker belongs to a different run."""


def check_resumable(ttype, no_linear):
    if ttype != "deformable" or not no_linear:
        raise ResumeError("--resume-iterations needs --type deformable --no-linear (linear types and the "
                          "linear stages of deformable would redo the -r 1 rigid initialisation on every call)")


def read_iterations_marker(work):
    p = os.path.join(work, ITER_MARKER)
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        return json.load(f)


def _write_json_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def template_construction_resumable(ants, subs, work, ttype, iterations, cpus, extra, log_path, no_linear):
    """Template construction resumable per iteration (deformable + no_linear only).

    Runs one ``antsMultivariateTemplateConstruction2.sh -i 1`` per template iteration; iteration k > 1
    starts from the template of iteration k - 1 via ``-z <abs path of work/iter_<k-1>/T_template0.nii.gz>``
    (ANTs' initial-template option; the script wants the full path). This is the same algorithm as
    one ``-i N`` call with ``-r 0 -l 0``: every iteration registers all inputs to the current template,
    then averages the warped inputs and applies the shape update; iteration 1 starts from the plain
    average of the inputs (no -z) like the continuous call. The per-subject transforms in ``work``
    are those of the last finished iteration, as after one ``-i N`` call.

    Marker ``work/iterations.json`` (written atomically after each iteration): {version 1,
    iterations_total, subjects, args, done: [{iteration, seconds, template, end}]}. A resubmission of
    the identical command continues after the last finished iteration, so a restart loses at most
    the iteration that was running. A marker of a different run (subjects or args differ) raises
    ResumeError. Returns the summed seconds of all recorded iterations (also those of earlier jobs)."""
    check_resumable(ttype, no_linear)
    os.makedirs(work, exist_ok=True)
    marker_path = os.path.join(work, ITER_MARKER)
    dirs = [s["dir"] for s in subs]
    args = [str(a) for a in PRESETS[ttype] + list(extra)]
    marker = read_iterations_marker(work)
    if marker is not None:
        if marker.get("subjects") != dirs or marker.get("args") != args:
            raise ResumeError("%s belongs to a different run (subjects or args differ); use another --out "
                              "or remove the work folder" % marker_path)
    else:
        marker = {"version": 1, "iterations_total": int(iterations), "subjects": dirs, "args": args, "done": []}
    marker["iterations_total"] = int(iterations)
    _write_json_atomic(marker, marker_path)
    start_k = len(marker["done"]) + 1
    if start_k > 1:
        log("resume: %d of %d template iterations already done (%s)" % (start_k - 1, iterations, marker_path))
    for k in range(start_k, int(iterations) + 1):
        extra_k = list(extra)
        if k > 1:
            extra_k += ["-z", os.path.abspath(os.path.join(work, "iter_%d" % (k - 1), PREFIX + "template0.nii.gz"))]
        log("template iteration %d/%d" % (k, iterations))
        t0 = time.time()
        template_construction(ants, subs, work, ttype, 1, cpus, extra_k, log_path, no_linear)
        sec = time.time() - t0
        idir = os.path.join(work, "iter_%d" % k)
        os.makedirs(idir, exist_ok=True)
        dst = os.path.join(idir, PREFIX + "template0.nii.gz")
        shutil.copyfile(os.path.join(work, PREFIX + "template0.nii.gz"), dst)
        marker["done"].append({"iteration": k, "seconds": sec, "template": os.path.abspath(dst),
                               "end": time.strftime("%Y-%m-%dT%H:%M:%S")})
        _write_json_atomic(marker, marker_path)
        log("template iteration %d/%d done: %s" % (k, iterations, hms(sec)))
    return float(sum(d["seconds"] for d in marker["done"]))


def transforms_of(work, ttype, j, name):
    base = os.path.join(work, "%s%s%d" % (PREFIX, name, j))
    aff = base + "0GenericAffine.mat"
    if ttype == "deformable":
        warp, iwarp = base + "1Warp.nii.gz", base + "1InverseWarp.nii.gz"
        return [warp, aff], ["[%s,1]" % aff, iwarp], aff, base
    return [aff], ["[%s,1]" % aff], aff, base


def convert(ants, subs, work, d, ttype, log_every=10, dense=True, field_check_n=None, log=log):
    """Dense fields, moved images/labels, atlas, matrices, checks.

    dense=False (rigid / affine only): no per-subject NIfTIs; matrices.npz + atlas + atlas_seg only,
    the fields for the atlas are built from the .mat matrices; ANTs' own dense field is still
    computed for the first ``field_check_n`` subjects (default 1) to check matrix == field."""
    if not dense and ttype == "deformable":
        raise ValueError("dense=False needs a linear type (deformable fields have no matrices)")
    if field_check_n is None:
        field_check_n = len(subs) if dense else 1
    img0 = nib.load(subs[0]["image"])
    shape, affine = tuple(int(v) for v in img0.shape[:3]), img0.affine
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(0))
    tmp = os.path.join(work, "fields_tmp")
    os.makedirs(tmp, exist_ok=True)
    atlas_sum = np.zeros(shape, np.float64)
    labs, mats, checks = [], [], {"subjects": []}
    g = np.indices(shape, dtype=np.float64).reshape(3, -1).T
    V, Vi = affine, np.linalg.inv(affine)
    t0 = time.time()
    for j, s in enumerate(subs):
        im = nib.load(s["image"])
        if tuple(im.shape[:3]) != shape or not np.allclose(im.affine, affine, atol=1e-4):
            raise ValueError("%s: grid differs from the first subject" % s["image"])
        fwd_t, inv_t, aff_path, base = transforms_of(work, ttype, j, s["dir"])
        for p in fwd_t + [aff_path]:
            p = p.strip("[]").split(",")[0]
            if not os.path.isfile(p):
                raise FileNotFoundError("missing ANTs output %s" % p)
        M = None
        if ttype != "deformable":
            M = Vi @ LPS @ read_itk_affine(aff_path) @ LPS @ V  # voxel: atlas -> subject
            mats.append(M)
        ants_field = dense or M is None or j < field_check_n
        if ants_field:
            ants.field(s["image"], fwd_t, os.path.join(tmp, "fwd.nii.gz"))
            ants.field(s["image"], inv_t, os.path.join(tmp, "inv.nii.gz"))
            fwd_mm = itk_field_to_grid_mm(os.path.join(tmp, "fwd.nii.gz"), shape, affine)
            inv_mm = itk_field_to_grid_mm(os.path.join(tmp, "inv.nii.gz"), shape, affine)
            fwd, inv = fwd_mm / spacing.astype(np.float32), inv_mm / spacing.astype(np.float32)
        else:
            fwd, inv = F.matrix_field(M, shape), F.matrix_field(np.linalg.inv(M), shape)
        img = np.asarray(im.dataobj, np.float32)
        moved = F.warp(img, fwd, order=1)
        atlas_sum += moved
        if dense:
            save_nii(fwd_mm, affine, os.path.join(d, s["dir"] + "_fwd.nii.gz"))
            save_nii(inv_mm, affine, os.path.join(d, s["dir"] + "_inv.nii.gz"))
            save_nii(moved, affine, os.path.join(d, s["dir"] + "_moved.nii.gz"))
        if s["labels"]:
            lab = np.rint(np.asarray(nib.load(s["labels"]).dataobj, np.float32)).astype(np.int32)
            ml = F.warp(lab, fwd, order=0)
            labs.append(ml)
            if dense:
                save_nii(ml, affine, os.path.join(d, s["dir"] + "_moved_seg.nii.gz"))
        row = {"subject": s["dir"], "fwd_mean_mm": float(F.norm_mm(fwd, spacing).mean())}
        if M is not None and ants_field:
            row["matrix_vs_field_max_vox"] = float(np.abs(apply(M, g) - g - fwd.reshape(-1, 3)).max())
        warped = os.path.join(work, "%stemplate0%s%dWarpedToTemplate.nii.gz" % (PREFIX, s["dir"], j))
        if os.path.isfile(warped):
            w = np.asarray(nib.load(warped).dataobj, np.float32)
            m = (w != 0) | (moved != 0)
            row["ncc_vs_ants_warped"] = float(np.corrcoef(w[m], moved[m])[0, 1])
        if j < 3 and ants_field:
            ident = F.norm_mm(F.compose(fwd, inv), spacing)
            row["inv_consistency_mean_mm"] = float(ident.mean())
        checks["subjects"].append(row)
        if j % log_every == 0 or j == len(subs) - 1:
            log("convert %d/%d %s |fwd| %.2f mm, ncc vs ANTs %s (%.0f s)" % (
                j + 1, len(subs), s["dir"], row["fwd_mean_mm"], row.get("ncc_vs_ants_warped"), time.time() - t0))
    shutil.rmtree(tmp, ignore_errors=True)
    save_nii((atlas_sum / len(subs)).astype(np.float32), affine, os.path.join(d, "atlas.nii.gz"))
    if len(labs) == len(subs):
        save_nii(MajorityVote(np.stack(labs)).full().astype(np.int32), affine, os.path.join(d, "atlas_seg.nii.gz"))
    if mats:
        fv = np.stack(mats)
        iv = np.linalg.inv(fv)
        np.savez(os.path.join(d, "matrices.npz"), subjects=np.array([s["dir"] for s in subs]), fwd_vox=fv,
                 inv_vox=iv, fwd_world=V @ fv @ Vi, inv_world=V @ iv @ Vi,
                 note="fwd: atlas -> subject point map (x_subject = M x_atlas), inv = fwd^-1; "
                      "vox = processed-grid voxel coords, world = scanner (RAS) mm of the grid affine")
    tpl = os.path.join(work, PREFIX + "template0.nii.gz")
    if os.path.isfile(tpl) and dense:
        shutil.copy(tpl, os.path.join(d, "ants_template0.nii.gz"))
    nccs = [r["ncc_vs_ants_warped"] for r in checks["subjects"] if "ncc_vs_ants_warped" in r]
    checks["min_ncc_vs_ants_warped"] = min(nccs) if nccs else None
    if mats:
        checks["max_matrix_vs_field_vox"] = max(r["matrix_vs_field_max_vox"] for r in checks["subjects"]
                                                if "matrix_vs_field_max_vox" in r)
    ok = (not nccs or min(nccs) > 0.99) and (not mats or checks["max_matrix_vs_field_vox"] < 0.05)
    checks["pass"] = bool(ok)
    with open(os.path.join(d if dense else work, "ants_check.json"), "w") as f:
        json.dump(checks, f, indent=2)
    log("checks: min NCC(our moved, ANTs WarpedToTemplate) %s, matrix vs field %s -> %s" % (
        checks["min_ncc_vs_ants_warped"], checks.get("max_matrix_vs_field_vox"), "PASS" if ok else "FAIL"))
    return checks


def hms(s):
    s = int(round(s))
    return "%dh %02dm %02ds" % (s // 3600, s % 3600 // 60, s % 60)


def run_type(ants, subs, out, ttype, iterations, cpus, extra, skip_template=False, info=None,
             no_linear=False, name=None, resume_iterations=False):
    """Template construction + conversion, timed. Results in <out>/<name or type>/.

    resume_iterations: template_construction_resumable (one ANTs call per iteration, marker
    work/iterations.json); template_construction_s is then the sum over all recorded iterations."""
    d = os.path.join(out, name or ttype)
    work = os.path.join(d, "work")
    os.makedirs(work, exist_ok=True)
    start = time.time()
    if skip_template:
        prev = os.path.join(d, "timing.json")
        t_tpl = json.load(open(prev))["template_construction_s"] if os.path.isfile(prev) else None
        log("template construction skipped (reusing %s)" % work)
    elif resume_iterations:
        t_tpl = template_construction_resumable(ants, subs, work, ttype, iterations, cpus, extra,
                                                os.path.join(work, "ants_template_construction.log"), no_linear)
        log("template construction done: %s (sum over iterations)" % hms(t_tpl))
    else:
        template_construction(ants, subs, work, ttype, iterations, cpus, extra,
                              os.path.join(work, "ants_template_construction.log"), no_linear)
        t_tpl = time.time() - start
        log("template construction done: %s" % hms(t_tpl))
    t1 = time.time()
    checks = convert(ants, subs, work, d, ttype)
    t_conv = time.time() - t1
    timing = {
        "template_construction_s": t_tpl,
        "template_construction_hms": hms(t_tpl) if t_tpl is not None else None,
        "template_construction_cpu_h": t_tpl * cpus / 3600 if t_tpl is not None else None,
        "conversion_s": t_conv, "conversion_hms": hms(t_conv),
        "wrapper_total_s": time.time() - start, "wrapper_total_hms": hms(time.time() - start),
        "cpus": cpus, "n_subjects": len(subs), "iterations": iterations,
        "note": "template_construction = ANTs registration + template building only (wall clock, "
                "cpus parallel registrations of 1 thread each); conversion = our export to the "
                "evaluation format (not part of the method). cpu_h = wall x allocated CPUs.",
    }
    resume_info = {}
    if resume_iterations and not skip_template:
        marker = read_iterations_marker(work) or {"done": []}
        resume_info = {"resume_iterations": True, "iteration_s": [r["seconds"] for r in marker["done"]]}
        timing.update(resume_info)
    with open(os.path.join(d, "timing.json"), "w") as f:
        json.dump(timing, f, indent=2)
    meta = dict(info or {})
    meta.update(type=ttype, no_linear=no_linear, n_subjects=len(subs), iterations=iterations, cpus=cpus,
                ants_args=(["-r", "0", "-l", "0"] if no_linear else ["-r", "1"]) + PRESETS[ttype] + list(extra),
                timing=timing, checks_pass=checks["pass"],
                convention="--components xyz --signs +++ --units mm")
    meta.update(resume_info)
    with open(os.path.join(d, "run_info.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log("TIMING %s: template construction %s (%s CPU-h on %d CPUs), conversion %s, total %s" % (
        name or ttype, timing["template_construction_hms"],
        "%.1f" % timing["template_construction_cpu_h"] if t_tpl is not None else "n/a", cpus,
        timing["conversion_hms"], timing["wrapper_total_hms"]))
    return checks


# ------------------------------------------------------------------ patient-level mode
def list_groups(groups_dir, only=None):
    names = sorted(f[:-4] for f in os.listdir(groups_dir) if f.endswith(".txt") and not f.startswith("_"))
    if only:
        missing = [g for g in only if g not in names]
        if missing:
            raise SystemExit("groups not in %s: %s" % (groups_dir, missing))
        names = [g for g in names if g in only]
    return names


def run_one_group(ants, a, g, ttype, cpus_per_group, extra, info=None):
    """One patient's template construction + matrices-only conversion. Returns (group, ok, message)."""
    work = os.path.join(a.out, "_%s_work" % a.method_prefix, ttype, g)
    d = os.path.join(a.out, "%s_%s" % (a.method_prefix, ttype), g, "fields")
    marker = os.path.join(work, "run_info.json")
    try:
        subs = find_subjects(a.processed_dir, a.label_name, os.path.join(a.groups_dir, g + ".txt"))
        if len(subs) < 2:
            raise ValueError("group %s has %d scans" % (g, len(subs)))
        os.makedirs(d, exist_ok=True)
        os.makedirs(work, exist_ok=True)
        t0 = time.time()
        if not (a.skip_template and os.path.isfile(os.path.join(work, PREFIX + "template0.nii.gz"))):
            template_construction(ants, subs, work, ttype, a.iterations, cpus_per_group, extra,
                                  os.path.join(work, "ants_template_construction.log"))
        t_tpl = time.time() - t0
        quiet = lambda *_: None  # noqa: E731  (parallel groups: one summary line per group instead)
        checks = convert(ants, subs, work, d, ttype, dense=False, field_check_n=1, log=quiet)
        timing = {"template_construction_s": t_tpl, "template_construction_hms": hms(t_tpl),
                  "template_construction_cpu_h": t_tpl * cpus_per_group / 3600, "cpus": cpus_per_group,
                  "conversion_s": time.time() - t0 - t_tpl, "n_subjects": len(subs), "iterations": a.iterations}
        if not a.keep_work:   # keep the transforms (.mat), logs and checks; drop ANTs' images
            for f in os.listdir(work):
                p = os.path.join(work, f)
                if f.endswith((".nii.gz", ".nii")) and (os.path.islink(p) or os.path.isfile(p)):
                    os.remove(p)
        if not checks["pass"]:
            return g, False, "checks FAILED (see %s/ants_check.json)" % work
        meta = dict(info or {})
        meta.update(group=g, type=ttype, subjects=[s["dir"] for s in subs], iterations=a.iterations,
                    ants_args=["-r", "1"] + PRESETS[ttype] + list(extra), timing=timing, checks=checks,
                    dense_fields=False, convention="matrices.npz (python -m evaluation run --matrices)")
        with open(marker, "w") as f:
            json.dump(meta, f, indent=2)
        return g, True, "%d scans, template construction %s, min NCC vs ANTs %.4f, matrix vs field %.1e vox" % (
            len(subs), hms(t_tpl), checks["min_ncc_vs_ants_warped"] or float("nan"),
            checks.get("max_matrix_vs_field_vox", float("nan")))
    except Exception as e:  # one failing patient must not stop the others
        import traceback
        with open(os.path.join(work, "error.txt") if os.path.isdir(work) else os.devnull, "w") as f:
            f.write(traceback.format_exc())
        return g, False, "%s: %s" % (type(e).__name__, e)


def run_groups(ants, a, ttype, info=None):
    """Patient-level mode (MIRIAD): one ANTs template construction per group file, ``a.parallel_groups``
    patients at a time, each with ``a.cpus // a.parallel_groups`` parallel registrations. Layout of
    slurm/eval_miriad.sh: <out>/<prefix>_<type>/<group>/fields/{matrices.npz, atlas.nii.gz,
    atlas_seg.nii.gz}, <out>/<prefix>_<type>/groups/ (copy of the group files); ANTs transforms, logs,
    ants_check.json and run_info.json (= done marker; finished groups are skipped) in
    <out>/_<prefix>_work/<type>/<group>/. Returns the exit status (0 ok, 1 some group failed)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if ttype == "deformable":
        raise SystemExit("--groups-dir supports rigid and affine only")
    groups = list_groups(a.groups_dir, a.groups)
    if not groups:
        log("no group files in %s" % a.groups_dir)
        return 2
    gd = os.path.join(a.out, "%s_%s" % (a.method_prefix, ttype), "groups")
    os.makedirs(gd, exist_ok=True)
    for f in os.listdir(a.groups_dir):
        if f.endswith(".txt") or f == "groups.csv":
            shutil.copyfile(os.path.join(a.groups_dir, f), os.path.join(gd, f))
    todo = [g for g in groups if not os.path.isfile(
        os.path.join(a.out, "_%s_work" % a.method_prefix, ttype, g, "run_info.json"))]
    par = max(1, min(int(a.parallel_groups), len(todo) or 1))
    per = max(1, int(a.cpus) // par)
    log("%s: %d groups, %d already done, %d to run: %d at a time x %d parallel registrations" % (
        ttype, len(groups), len(groups) - len(todo), len(todo), par, per))
    extra = a.ants_args.split()
    if todo:   # fill the shared identity-grid cache before the worker threads start (it is not locked)
        first = find_subjects(a.processed_dir, a.label_name, os.path.join(a.groups_dir, todo[0] + ".txt"))[0]
        F.identity_grid(nib.load(first["image"]).shape[:3])
    t0 = time.time()
    failed, done = [], 0
    with ThreadPoolExecutor(max_workers=par) as ex:
        futures = [ex.submit(run_one_group, ants, a, gg, ttype, per, extra, info) for gg in todo]
        for fut in as_completed(futures):
            g, ok, msg = fut.result()
            done += 1
            log("[%d/%d, %s] %s %s: %s" % (done, len(todo), hms(time.time() - t0), g, "OK" if ok else "FAILED", msg))
            if not ok:
                failed.append(g)
    log("groups: %d done, %d already done, %d failed (of %d)%s; wall %s" % (
        len(todo) - len(failed), len(groups) - len(todo), len(failed), len(groups),
        (": " + " ".join(failed)) if failed else "", hms(time.time() - t0)))
    return 1 if failed else 0


# ------------------------------------------------------------------ self-test
def _synthetic_blob(rng, shape):
    """Sum of 30 random Gaussian blobs (max 1000) and the voxel index grid [3, X, Y, Z]."""
    xx = np.indices(shape).astype(np.float32)
    blob = np.zeros(shape, np.float32)
    for _ in range(30):
        ctr = rng.uniform(6, np.array(shape) - 6)
        blob += np.exp(-((xx - ctr[:, None, None, None]) ** 2).sum(0) / (2 * rng.uniform(2, 5) ** 2))
    blob *= 1000.0 / blob.max()
    return xx, blob


def _synthetic_subjects(proc, blob, affine, xx, rng, n):
    """Processed dataset S<i>_T1w/{image, labels_dkt31aseg}.nii.gz: blob pulled through a known
    affine about the centre per subject."""
    lab0 = np.digitize(blob, np.quantile(blob, [0.5, 0.7, 0.85, 0.95])).astype(np.int32)
    ctr = (np.array(blob.shape) - 1) / 2.0
    for i in range(n):
        A = np.eye(4)
        A[:3, :3] += rng.uniform(-0.06, 0.06, (3, 3))
        A[:3, 3] = rng.uniform(-3, 3, 3) + ctr - A[:3, :3] @ ctr
        disp = np.moveaxis(np.einsum("ij,j...->i...", A[:3, :3], xx) + A[:3, 3, None, None, None] - xx, 0, -1)
        dd = os.path.join(proc, "S%d_T1w" % i)
        os.makedirs(dd)
        save_nii(F.warp(blob, disp, 1), affine, os.path.join(dd, "image.nii.gz"))
        save_nii(F.warp(lab0, disp, 0), affine, os.path.join(dd, "labels_dkt31aseg.nii.gz"))


def self_test_resume(ants, keep=False):
    """--resume-iterations on synthetic data (3 subjects, deformable --no-linear, 2 iterations):
    run A = one continuous -i 2 call, run B = the resumable path in two calls (iterations 1, then
    iterations 2 = a simulated restart). B's second call must run only iteration 2, B's template
    must match A's (NCC > 0.99), B must differ from its iteration-1 template and be closer to A
    than that template is (control against ANTs ignoring -z), and B's conversion must pass its
    checks."""
    rng = np.random.RandomState(1)
    ok = True

    def check(name, cond, val):
        nonlocal ok
        ok &= bool(cond)
        log("%-60s %s  (%s)" % (name, "PASS" if cond else "FAIL", val))

    tmp = tempfile.mkdtemp(prefix="ants_selftest_resume_")
    shape = (40, 48, 36)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = (-20, -30, -10)
    xx, blob = _synthetic_blob(rng, shape)
    proc = os.path.join(tmp, "processed")
    _synthetic_subjects(proc, blob, affine, xx, rng, 3)
    subs = find_subjects(proc, "dkt31aseg")
    small = ["-q", "20x10x5", "-f", "4x2x1", "-s", "2x1x0vox"]
    t = time.time()
    wa = os.path.join(tmp, "A", "work")
    template_construction(ants, subs, wa, "deformable", 2, 2, small,
                          os.path.join(wa, "ants_template_construction.log"), no_linear=True)
    check("continuous -i 2 ran (%.0f s)" % (time.time() - t), os.path.isfile(os.path.join(wa, PREFIX + "template0.nii.gz")), "")
    db = os.path.join(tmp, "B")
    wb = os.path.join(db, "work")
    lb = os.path.join(wb, "ants_template_construction.log")
    t = time.time()
    template_construction_resumable(ants, subs, wb, "deformable", 1, 2, small, lb, True)
    it1 = os.path.join(wb, "iter_1", PREFIX + "template0.nii.gz")
    m1 = os.path.getmtime(it1)
    template_construction_resumable(ants, subs, wb, "deformable", 2, 2, small, lb, True)
    marker = read_iterations_marker(wb)
    calls = [ln for ln in open(lb) if ln.startswith("$ ") and "antsMultivariateTemplateConstruction2.sh" in ln]
    check("resumable: 2 calls, marker iterations [1, 2] (%.0f s)" % (time.time() - t),
          [r["iteration"] for r in marker["done"]] == [1, 2] and len(calls) == 2, [r["iteration"] for r in marker["done"]])
    check("resumable: restart ran only iteration 2 (iter_1 untouched, -z on call 2 only)",
          os.path.getmtime(it1) == m1 and " -z " not in calls[0] and (" -z %s " % it1) in calls[1], "")
    ta = np.asarray(nib.load(os.path.join(wa, PREFIX + "template0.nii.gz")).dataobj, np.float64)
    tb = np.asarray(nib.load(os.path.join(wb, PREFIX + "template0.nii.gz")).dataobj, np.float64)
    m = (ta != 0) | (tb != 0)
    ncc = float(np.corrcoef(ta[m], tb[m])[0, 1])
    check("template NCC(continuous, resumable)", ncc > 0.99, round(ncc, 5))
    # control: if ANTs ignored -z, call 2 would restart from the plain average and B would equal a
    # 1-iteration template; require that B moved away from iter_1 and ended closer to A than iter_1
    t1 = np.asarray(nib.load(it1).dataobj, np.float64)
    m1m = m | (t1 != 0)
    ncc1 = float(np.corrcoef(ta[m1m], t1[m1m])[0, 1])
    ncc_b = float(np.corrcoef(ta[m1m], tb[m1m])[0, 1])
    rel = float(np.abs(tb[m1m] - t1[m1m]).mean() / max(np.abs(tb[m1m]).mean(), 1e-12))
    check("control: NCC(resumable, continuous) > NCC(iter_1, continuous)", ncc_b > ncc1,
          "%.5f vs %.5f" % (ncc_b, ncc1))
    check("control: resumable template moved from iter_1 (mean |B - iter_1| / mean |B| > 1e-3)",
          rel > 1e-3, "%.2e" % rel)
    c = convert(ants, subs, wb, db, "deformable")
    check("resumable: conversion checks pass", c["pass"], c["min_ncc_vs_ants_warped"])
    log("self-test files: %s" % tmp)
    if not keep and ok:
        shutil.rmtree(tmp, ignore_errors=True)
    log("SELF-TEST RESUME %s" % ("PASSED" if ok else "FAILED"))
    return ok


def self_test(ants, keep=False, linear_only=False):
    """ANTs conversions on synthetic data: a known affine through antsApplyTransforms, then small
    real affine and SyN template constructions (4 subjects, 40x48x36 voxels), then the patient-level
    mode (two groups of two, matrices only). linear_only: skip the SyN parts (MIRIAD job)."""
    rng = np.random.RandomState(0)
    ok = True

    def check(name, cond, val):
        nonlocal ok
        ok &= bool(cond)
        log("%-60s %s  (%s)" % (name, "PASS" if cond else "FAIL", val))

    tmp = tempfile.mkdtemp(prefix="ants_selftest_")
    shape = (40, 48, 36)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = (-20, -30, -10)
    xx, blob = _synthetic_blob(rng, shape)
    ref = os.path.join(tmp, "ref.nii.gz")
    save_nii(blob, affine, ref)

    # 1. known LPS affine -> antsApplyTransforms field -> our convention
    M = np.eye(4)
    M[:3, :3] += rng.uniform(-0.08, 0.08, (3, 3))
    M[:3, 3] = rng.uniform(-4, 4, 3)
    mat = os.path.join(tmp, "known.mat")
    write_itk_affine(mat, M)
    check("ITK .mat write/read round trip", np.abs(read_itk_affine(mat) - M).max() < 1e-9, "")
    ants.field(ref, [mat], os.path.join(tmp, "known_field.nii.gz"))
    got = itk_field_to_grid_mm(os.path.join(tmp, "known_field.nii.gz"), shape, affine)
    Mv = np.linalg.inv(affine) @ LPS @ M @ LPS @ affine
    g = np.indices(shape, dtype=np.float64).reshape(3, -1).T
    exp = (apply(Mv, g) - g).reshape(shape + (3,))
    check("antsApplyTransforms field == analytic (grid mm)", np.abs(got - exp).max() < 1e-3,
          "%.1e" % np.abs(got - exp).max())

    # 2. synthetic processed dataset: subject = base pulled through a known affine about the centre
    proc = os.path.join(tmp, "processed")
    _synthetic_subjects(proc, blob, affine, xx, rng, 4)
    subs = find_subjects(proc, "dkt31aseg")
    out = os.path.join(tmp, "out")
    small = {"affine": ["-q", "100x50x20", "-f", "4x2x1", "-s", "2x1x0vox"],
             "deformable": ["-q", "20x10x5", "-f", "4x2x1", "-s", "2x1x0vox"]}
    for ttype in (("affine",) if linear_only else ("affine", "deformable")):
        t = time.time()
        c = run_type(ants, subs, out, ttype, 2, 2, small[ttype])
        d = os.path.join(out, ttype)
        check("%s: ANTs ran + %d subjects converted (%.0f s)" % (ttype, len(subs), time.time() - t),
              len(c["subjects"]) == 4, "")
        check("%s: our moved == ANTs WarpedToTemplate (min NCC)" % ttype,
              (c["min_ncc_vs_ants_warped"] or 0) > 0.995, c["min_ncc_vs_ants_warped"])
        if ttype == "affine":
            check("affine: .mat matrix == dense field", c["max_matrix_vs_field_vox"] < 0.01,
                  "%.1e" % c["max_matrix_vs_field_vox"])
        ic = max(r["inv_consistency_mean_mm"] for r in c["subjects"] if "inv_consistency_mean_mm" in r)
        check("%s: mean |compose(fwd, inv)| [mm]" % ttype, ic < (0.01 if ttype == "affine" else 0.2), "%.3f" % ic)
        mv = [np.asarray(nib.load(os.path.join(d, "S%d_T1w_moved.nii.gz" % i)).dataobj) for i in (0, 2)]
        m = (mv[0] > 0.2 * mv[0].max()) & (mv[1] > 0)
        ncc = float(np.corrcoef(mv[0][m], mv[1][m])[0, 1])
        check("%s: moved S0 vs moved S2 NCC (registration works)" % ttype, ncc > 0.97, round(ncc, 4))
        r = subprocess.run([sys.executable, "-m", "evaluation", "check-convention", "--processed-dir", proc,
                            "--n-subjects", "4", "--fwd", d + "/{subject_dir}_fwd.nii.gz",
                            "--inv", d + "/{subject_dir}_inv.nii.gz", "--moved", d + "/{subject_dir}_moved.nii.gz"],
                           cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        txt = r.stdout.decode(errors="replace")
        # top-ranked convention; with small synthetic transforms the negated/role-swapped variant can
        # come close (RESULT: AMBIGUOUS), so test the ranking itself
        lines = txt.splitlines()
        top = [ln.strip() for i, ln in enumerate(lines) if i > 0 and lines[i - 1].startswith("top conventions")]
        check("%s: evaluation check-convention ranks xyz +++ mm first" % ttype,
              bool(top) and "components=xyz signs=+++ units=mm swap_roles=False" in top[0],
              top[0] if top else txt[-500:])
        check("%s: timing.json written" % ttype, os.path.isfile(os.path.join(d, "timing.json")), "")

    # 3. deformable without rigid / affine stages (-r 0 -l 0): affine files must be identity
    if not linear_only:
        t = time.time()
        c = run_type(ants, subs, out, "deformable", 2, 2, small["deformable"], no_linear=True,
                     name="deformable_nolinear")
        w = os.path.join(out, "deformable_nolinear", "work")
        dev = max(np.abs(read_itk_affine(transforms_of(w, "deformable", j, s["dir"])[2]) - np.eye(4)).max()
                  for j, s in enumerate(subs))
        check("deformable no-linear: ran + converted (%.0f s)" % (time.time() - t), len(c["subjects"]) == 4, "")
        check("deformable no-linear: every 0GenericAffine.mat is identity", dev < 1e-6, "%.1e" % dev)
        check("deformable no-linear: our moved == ANTs WarpedToTemplate (min NCC)",
              (c["min_ncc_vs_ants_warped"] or 0) > 0.995, c["min_ncc_vs_ants_warped"])

    # 4. patient-level mode: two groups of two subjects, two at a time, matrices only
    import types
    gdir = os.path.join(tmp, "groups")
    os.makedirs(gdir)
    for g, members in (("PA", ["S0_T1w", "S1_T1w"]), ("PB", ["S2_T1w", "S3_T1w"])):
        with open(os.path.join(gdir, g + ".txt"), "w") as f:
            f.write("\n".join(members) + "\n")
    gout = os.path.join(tmp, "groups_out")
    for ttype in ("rigid", "affine"):
        ga = types.SimpleNamespace(groups_dir=gdir, groups=None, out=gout, method_prefix="ants",
                                   processed_dir=proc, label_name="dkt31aseg", iterations=2, cpus=2,
                                   parallel_groups=2, ants_args=" ".join(small["affine"]), skip_template=False,
                                   keep_work=False)
        t = time.time()
        rc = run_groups(ants, ga, ttype)
        fd = os.path.join(gout, "ants_" + ttype, "PA", "fields")
        have = sorted(os.listdir(fd)) if os.path.isdir(fd) else []
        check("groups %s: rc 0, fields/ = matrices.npz + atlas + atlas_seg (%.0f s)" % (ttype, time.time() - t),
              rc == 0 and have == ["atlas.nii.gz", "atlas_seg.nii.gz", "matrices.npz"], have)
        wk = os.path.join(gout, "_ants_work", ttype, "PA")
        ri = json.load(open(os.path.join(wk, "run_info.json")))
        check("groups %s: checks pass (NCC vs ANTs %.4f, matrix vs field %.1e)" % (
            ttype, ri["checks"]["min_ncc_vs_ants_warped"], ri["checks"]["max_matrix_vs_field_vox"]),
            ri["checks"]["pass"], "")
        check("groups %s: work folder keeps transforms, no images" % ttype,
              not [f for f in os.listdir(wk) if f.endswith(".nii.gz")]
              and any(f.endswith("0GenericAffine.mat") for f in os.listdir(wk)), "")
        mats = F.load_matrices(os.path.join(fd, "matrices.npz"))
        if ttype == "rigid":
            r = mats["S0_T1w"][0][:3, :3]
            check("groups rigid: matrices are rotations", abs(np.linalg.det(r) - 1) < 1e-4, "%.6f" % np.linalg.det(r))
        else:   # S0 moved into S1's space via the template matches S1 (true maps are affine)
            src = F.FieldSource(None, None, F.Convention(), shape, (1.0, 1.0, 1.0),
                                matrices=os.path.join(fd, "matrices.npz"))
            u = F.compose(src.get("inv", {"subject": "S1", "dir": "S1_T1w"}),
                          src.get("fwd", {"subject": "S0", "dir": "S0_T1w"}))
            i0 = np.asarray(nib.load(subs[0]["image"]).dataobj, np.float32)
            i1 = np.asarray(nib.load(subs[1]["image"]).dataobj, np.float32)
            pw = F.warp(i0, u, 1)
            m = (i1 > 0.2 * i1.max()) & (pw > 0)
            ncc = float(np.corrcoef(pw[m], i1[m])[0, 1])
            check("groups affine: pair S0 -> S1 via matrices NCC", ncc > 0.97, round(ncc, 4))
        mtime = os.path.getmtime(os.path.join(wk, "run_info.json"))
        rc2 = run_groups(ants, ga, ttype)
        check("groups %s: rerun skips finished groups" % ttype,
              rc2 == 0 and os.path.getmtime(os.path.join(wk, "run_info.json")) == mtime, rc2)
    log("self-test files: %s" % tmp)
    if not keep and ok:
        shutil.rmtree(tmp, ignore_errors=True)
    log("SELF-TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true", help="synthetic checks (needs ANTs, ~5-15 min)")
    ap.add_argument("--keep-self-test", action="store_true")
    ap.add_argument("--self-test-linear-only", action="store_true",
                    help="with --self-test: skip the SyN parts (rigid / affine and patient-level mode only)")
    ap.add_argument("--type", choices=("rigid", "affine", "deformable"))
    ap.add_argument("--processed-dir", help="<subject>_T1w/image.nii.gz folders on one common grid")
    ap.add_argument("--label-name", default="dkt31aseg", help="labels_<name>.nii.gz (optional)")
    ap.add_argument("--subjects-file", default=None)
    ap.add_argument("--max-subjects", type=int, default=0)
    ap.add_argument("--out", help="output folder; results in <out>/<type>/")
    ap.add_argument("--iterations", type=int, default=4, help="template iterations (-i)")
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="parallel registrations (-c 2 -j), 1 = serial")
    ap.add_argument("--ants-path", default=os.environ.get("ANTSPATH", DEFAULT_ANTS))
    ap.add_argument("--ants-args", default="", help="extra template-construction flags, appended last")
    ap.add_argument("--skip-template", action="store_true",
                    help="reuse the transforms in <out>/<type>/work (only redo the conversion)")
    ap.add_argument("--groups-dir", default=None,
                    help="patient-level mode (MIRIAD, rigid / affine): one template construction per <group>.txt "
                         "(python -m evaluation.groups write-groups); matrices-only outputs, see run_groups")
    ap.add_argument("--groups", nargs="+", default=None, help="with --groups-dir: only these groups")
    ap.add_argument("--method-prefix", default="ants", help="with --groups-dir (default %(default)s)")
    ap.add_argument("--parallel-groups", type=int, default=2,
                    help="with --groups-dir: patients run at the same time; each gets --cpus / this many "
                         "parallel registrations (default %(default)s)")
    ap.add_argument("--keep-work", action="store_true",
                    help="with --groups-dir: keep ANTs' images in the work folders (default: keep only "
                         "transforms, logs and checks)")
    ap.add_argument("--no-linear", action="store_true",
                    help="deformable only: skip all rigid / affine alignment (-r 0 -l 0), for inputs that "
                         "are already affinely aligned (e.g. processed Mindboggle); results in "
                         "<out>/deformable_nolinear/")
    ap.add_argument("--resume-iterations", action="store_true",
                    help="deformable --no-linear only: one ANTs call per template iteration (-i 1, -z <previous "
                         "template>) with the marker <out>/deformable_nolinear/work/iterations.json; resubmit the "
                         "identical command to continue after the last finished iteration")
    ap.add_argument("--self-test-resume", action="store_true",
                    help="synthetic check of --resume-iterations (needs ANTs, ~5-10 min): continuous -i 2 vs "
                         "two resumable calls")
    a = ap.parse_args(argv)

    if a.resume_iterations and a.groups_dir:
        ap.error("--resume-iterations does not apply to --groups-dir")
    ants = Ants(a.ants_path, threads=1)
    if a.self_test:
        sys.exit(0 if self_test(ants, a.keep_self_test, a.self_test_linear_only) else 1)
    if a.self_test_resume:
        sys.exit(0 if self_test_resume(ants, a.keep_self_test) else 1)
    for k in ("type", "processed_dir", "out"):
        if not getattr(a, k):
            ap.error("--%s is required" % k.replace("_", "-"))
    if a.resume_iterations:
        try:
            check_resumable(a.type, a.no_linear)
        except ResumeError as e:
            ap.error(str(e))
    if a.groups_dir:
        if a.type == "deformable" or a.no_linear:
            ap.error("--groups-dir supports --type rigid / affine only")
        sys.exit(run_groups(ants, a, a.type, {"processed_dir": os.path.abspath(a.processed_dir),
                                              "ants_path": ants.path}))
    subs = find_subjects(a.processed_dir, a.label_name, a.subjects_file)
    if a.max_subjects:
        subs = subs[:a.max_subjects]
    if len(subs) < 2:
        raise SystemExit("need at least 2 subjects")
    if any(not s["labels"] for s in subs):
        log("WARNING: labels_%s missing for some subjects -> no moved_seg / atlas_seg" % a.label_name)
    extra = a.ants_args.split()
    info = {"processed_dir": os.path.abspath(a.processed_dir), "ants_path": ants.path}
    if a.no_linear and a.type != "deformable":
        ap.error("--no-linear only applies to --type deformable")
    name = "deformable_nolinear" if a.no_linear else a.type
    if a.resume_iterations:
        try:
            c = run_type(ants, subs, a.out, a.type, a.iterations, max(1, a.cpus), extra, a.skip_template, info,
                         no_linear=a.no_linear, name=name, resume_iterations=True)
        except ResumeError as e:
            log("ERROR: %s" % e)
            sys.exit(2)
        log("done: %s/%s (checks %s)" % (a.out, name, "PASS" if c["pass"] else "FAIL"))
        sys.exit(0 if c["pass"] else 4)
    c = run_type(ants, subs, a.out, a.type, a.iterations, max(1, a.cpus), extra, a.skip_template, info,
                 no_linear=a.no_linear, name=name)
    log("done: %s/%s (checks %s)" % (a.out, name, "PASS" if c["pass"] else "FAIL"))
    sys.exit(0 if c["pass"] else 4)


if __name__ == "__main__":
    main()
