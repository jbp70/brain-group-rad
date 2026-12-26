#!/usr/bin/env python
"""FreeSurfer mri_robust_template as a groupwise rigid / affine baseline (MIRIAD, patient level).

mri_robust_template (Reuter, Schmansky, Rosas, Fischl, NeuroImage 61, 2012) builds an unbiased
within-subject template: every scan is registered with the robust inverse-consistent method
(Reuter et al., NeuroImage 53, 2010; Tukey biweight M-estimator) to a mid-space median image, the
median is rebuilt from the aligned scans, and this repeats. No time point is the reference: all
scans are resampled and the template space is the average of the scans' positions.

One template construction per patient (all scans of a patient = one group file of
``python -m evaluation.groups write-groups``), --parallel-groups patients at a time, outputs in the
layout of slurm/eval_miriad.sh (as baselines/ants --groups-dir):

    <out>/<prefix>_<type>/<group>/fields/{matrices.npz, atlas.nii.gz, atlas_seg.nii.gz}
    <out>/<prefix>_<type>/groups/<group>.txt (+ groups.csv)        copy of the group files
    <out>/_<prefix>_work/<type>/<group>/                            per patient:
        <scan>.lta, <scan>_iscale.txt   the tool's transforms and intensity scales
        robust_template.log             the tool's command line and output
        rt_check.json                   conversion checks (below)
        run_info.json                   done marker (written last): settings, timing, checks
        error.txt                       traceback of a failed patient
A finished patient (run_info.json present) is skipped, so a resubmission resumes. A patient whose
checks fail keeps its outputs in <group>/fields_failed/ (no fields/, no run_info.json), so
eval_miriad.sh cannot evaluate it by mistake. The tool's images (template, mapped scans) live in a
scratch folder under $TMPDIR and are deleted unless --keep-work (then copied to <work>/images/).

Settings (PRESETS; --rt-args appends flags, which override earlier ones):
    rigid   --average 1 --sat 4.685 --iscale                      (6 DOF, the tool's default)
    affine  --average 1 --sat 4.685 --iscale --affine --inittp 0  (12 DOF)
  median template (the tool's default); Tukey saturation 4.685 (the FreeSurfer longitudinal base
  stream uses it for skull-stripped norm.mgz; --satit is meant for head scans) on skull-stripped,
  [0, 1]-normalised scans; a global intensity scale per scan (--iscale, as in the base stream);
  rigid: initial time point = the tool's default random pick from an image-content seed
  (deterministic), only used to initialise: no --inittp / --fixtp, the template is then iterated
  against the median of all scans; affine: --inittp 0, no initial registration to a time point (the
  first template is the median of the scans aligned by their centroids, then the same iterations),
  because the tool's affine initialisation to a time point fails on our scans (FreeSurfer 7.4.1 and
  dev-20260312: "MatrixLog Error", exp(log A) = nan, with >= 3 scans; "LTAgetV2V" with 2). With
  --inittp 0 the tool's 2-scan path registers nothing (mri_robust_template.cpp registers 2 scans only
  with an initial time point), so such groups need >= 3 scans (MIRIAD: 4-12) and smaller ones fail
  before the tool runs. The tool's default iterations (5 template iterations, stopped once every
  transform changes by less than 0.03 mm; 2 scans: one halfway registration); no subsampling (the
  tool's default; recon-all's 200 would not apply to a 160 x 224 x 192 grid). OMP_NUM_THREADS =
  --threads (default 1): the tool only parallelises its initial registrations and the resampling over
  scans (its template iterations run the registrations in an OpenMP critical section).

Template frame with --inittp 0 (the affine preset). The tool's no-initialisation path
(MultiRegistration::initialAverageSet) maps the mean RAS centroid of the scans through the vox2ras a
second time, so its template frame (template header and every LTA) is shifted by the constant
D = V(cbar) - cbar, on our 1 mm identity-cosine grid the RAS point of voxel (0, 0, 0), plus the drift
of the template iterations; the scan-to-scan maps M_j^-1 M_i are not affected. The wrapper removes
the common translation of the patient's maps, a pure choice of the template frame:
    M_i' = T(-c) M_i,   c = Fbar^-1(b) - b,   Fbar = mean_i M_i^-1   (template -> scan, plain mean)
with b = the mean over the scans of their intensity-weighted centroids (RAS mm, the tool's own
centre). Then the plain mean of the atlas -> scan maps fixes the brain centre, mean_i M_i'^-1 b = b
(zero centrality there; over a brain mask with centroid b this is the least-squares translation).
c uses every scan and the brain, not the RAS origin, a grid corner or one scan's LTA, and it is
equivariant, c(T(t) M) = c(M) + t, so the corrected maps do not depend on the tool's offset. The same
T(-c) moves the tool's outputs into our atlas world wherever they are compared (template, --mapmov
grid, --mapmovhdr header, LTA dst geometry). The linear part of the frame stays the tool's.
Recorded in rt_check.json "frame" (c, b, the tool's template centre, centrality); keyed on the
flags (--inittp 0), so the rigid preset is untouched.

Transform convention. The tool reads the processed NIfTI files directly (no conversion, no
conforming). It writes per scan an LTA of type LINEAR_RAS_TO_RAS: M_i maps scanner RAS points of
scan i (the NIfTI header affine V, the same for all scans of the processed grid) to RAS points of
the template (mid) space; --mapmov resamples scan i into the template grid V_T (the tool's
template: same cosines and voxel size, re-centred at the brain centroid), out(y) = I_i(V^-1
M_i^-1 V_T y). The template RAS frame is used as our atlas world, with our atlas on the processed
grid V (atlas voxel x <-> template RAS point V x), so

    fwd_vox_i = V^-1 M_i^-1 V      (atlas voxel -> scan voxel, evaluation/fields.load_matrices)
    inv_vox_i = V^-1 M_i V,  fwd_world_i = M_i^-1,  inv_world_i = M_i
(with --inittp 0, M_i' = T(-c) M_i in place of M_i, see above).

FreeSurfer works in RAS like our grid, so unlike ANTs (LPS, ITK centre parameters) there are no
sign flips; the only bridge is the processed grid's own affine V. V_T is not needed for the
matrices. LINEAR_VOX_TO_VOX LTAs (--vox2vox) are converted with the LTA's volume geometries:
M = V_dst L V_src^-1. atlas.nii.gz = mean of our trilinear moved scans, atlas_seg.nii.gz =
majority vote of the nearest-neighbour moved labels (as the other baselines).

Checks per patient (rt_check.json; thresholds in THRESHOLDS; any failure fails the patient):
  geometry    LTA src volume geometry == the scan's NIfTI affine as nibabel reads it, and LTA dst
              geometry == the template header (max distance over the 8 grid corners, mm):
              FreeSurfer read our header like nibabel does
  mapmovhdr   M_i V == the vox2ras of the tool's header-only mapped scan (--mapmovhdr, no
              resampling): the parsed LTA is the transform the tool applies, in the stated direction
              (affine: FreeSurfer keeps the voxel size and stores the scaled / sheared columns, so
              the header still holds M_i V; its log warns "voxel size is inconsistent with scale")
  mapmov      NCC(our cubic B-spline resampling of scan i through M_i^-1 onto the tool's mapped
              scan grid, the tool's --mapmov output (cubic B-spline, intensity-scaled)) >= 0.995
  template    NCC(our atlas, the tool's template resampled onto our grid by RAS) >= 0.95: our atlas
              lives in the tool's template space
  matrices    finite, det > 0; rigid: orthonormal linear part
  frame       (--inittp 0 only) every scan's brain (voxels > 5 % of its maximum) lands inside the
              atlas grid after the shift: min fraction >= 0.99 (an un-removed or wrong-sign shift
              moves it out: D is ~176 mm on the MIRIAD grid); the uncorrected fraction is recorded

Timing (run_info.json "timing"): robust_template_s = wall clock of the mri_robust_template call
(registrations + template; it includes writing the template, the LTAs and 2 x n verification
volumes uncompressed to node-local scratch, a few seconds), the number of OpenMP threads and of
patients run in parallel; conversion_s = our matrices, atlas and checks (not part of the method).
.agents/tasks/paper-outline/build_tables.py reads robust_template_s per patient (as ANTs' recorded
template_construction_s).

Self-test (--self-test, first step of every cluster job): synthetic skull-stripped phantoms on a
RAS-aligned 1 mm grid like the processed data, scans with known rigid (rigid run) or affine (affine
run) maps, rigid: 5 scans in patients of 2 and 3 scans (the tool's halfway and iterative paths) on a
56 x 64 x 48 grid, affine: 7 scans in patients of 3 and 4 (the iterative path with --inittp 0, as
MIRIAD) on a 144 x 160 x 152 grid (with --inittp 0 the tool's first registrations stop at its pyramid
level 3, which needs >= 136 voxels per axis: SELFTEST_GRIDS), run
through the production patient-level code and presets with the real binary: all checks above, plus
the known maps recovered by composition (subject j -> i through the template), a wrong-direction
control that the checks must reject, no scan left untransformed (no fixed time point; affine: in the
linear part, the translation being the frame gauge), small centrality in the corrected frame, the
tool's no-initialisation path in its log and its frame offset logged (affine), the output layout,
``python -m evaluation run --matrices`` on one patient (registration improves pair Dice over
identity) and the resume. Locally the tests run it against a numpy stand-in for the binary
(tests/robust_template_mock.py).

Python 3.8, numpy 1.21 / scipy 1.4 / nibabel 3.1 (tf10_nv.sif) or FreeSurfer's fspython:
    python baselines/robust_template/run_robust_template.py --self-test --fs-home /usr/local/freesurfer/dev
    python baselines/robust_template/run_robust_template.py --type rigid --processed-dir P \\
        --groups-dir G --out O --threads 1 --parallel-groups 24
See slurm/robust_template_miriad.sh.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

import nibabel as nib
import numpy as np
from scipy import ndimage

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402
from evaluation.metrics import MajorityVote  # noqa: E402

TOOL = "mri_robust_template"
DEFAULT_FS_HOME = "/usr/local/freesurfer/dev"
METHOD_PREFIX = "robust_template"
PRESETS = {
    "rigid": ["--average", "1", "--sat", "4.685", "--iscale"],
    "affine": ["--average", "1", "--sat", "4.685", "--iscale", "--affine", "--inittp", "0"],
}
LTA_VOX2VOX, LTA_RAS2RAS = 0, 1
LTA_TYPE_NAMES = {LTA_VOX2VOX: "LINEAR_VOX_TO_VOX", LTA_RAS2RAS: "LINEAR_RAS_TO_RAS"}
THRESHOLDS = {"geometry_mm": 1e-3, "mapmovhdr_mm": 0.01, "ncc_mapmov": 0.995, "ncc_atlas_template": 0.95,
              "rigid_orthonormality": 1e-4}
FRAME_THRESHOLDS = {"brain_inside_frac": 0.99}   # --inittp 0 only (added to the recorded thresholds there)
BRAIN_REL = 0.05              # brain voxels of a scan for the frame check: > 5 % of its maximum
DEFAULT_EPSIT = 0.03          # the tool's template-iteration stop (> 2 scans)
TRUTH_FILE = "selftest_truth_world.txt"


def log(*a):
    print(*a, flush=True)


def hms(s):
    s = int(round(s))
    return "%dh %02dm %02ds" % (s // 3600, s % 3600 // 60, s % 60)


def save_nii(arr, affine, path):
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, path)


def _write_json_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _fmt(x, f="%.1e"):
    return "n/a" if x is None else f % x


def read_mgh(path, data=True):
    """(voxels float32 or None, affine, shape) of the tool's uncompressed .mgh outputs, read through a
    file closed here (nibabel 3.1 keeps the header file object of nib.load open)."""
    from nibabel.fileholders import FileHolder
    with open(path, "rb") as f:
        img = nib.MGHImage.from_file_map({"image": FileHolder(path, f)}, mmap=False)
        arr = np.asarray(img.dataobj, np.float32).reshape(img.shape[:3]) if data else None
        return arr, np.asarray(img.affine, np.float64), tuple(int(x) for x in img.shape[:3])


# ------------------------------------------------------------------ data
def find_subjects(processed_dir, label_name, subjects_file):
    """Scans of one group file: [{dir, image, labels or None}] (names or <name>_T1w folders)."""
    with open(subjects_file) as f:
        want = [ln.strip() for ln in f if ln.strip()]
    subs, seen = [], set()
    for w in want:
        d = next((c for c in (w, w + "_T1w") if os.path.isfile(os.path.join(processed_dir, c, "image.nii.gz"))), None)
        if d is None:
            raise FileNotFoundError("scan %s: no %s/%s[_T1w]/image.nii.gz" % (w, processed_dir, w))
        if d in seen:
            raise ValueError("scan %s listed twice in %s" % (d, subjects_file))
        seen.add(d)
        lab = os.path.join(processed_dir, d, "labels_%s.nii.gz" % label_name)
        subs.append({"dir": d, "image": os.path.join(processed_dir, d, "image.nii.gz"),
                     "labels": lab if os.path.isfile(lab) else None})
    return subs


def list_groups(groups_dir, only=None):
    names = sorted(f[:-4] for f in os.listdir(groups_dir) if f.endswith(".txt") and not f.startswith("_"))
    if only:
        missing = [g for g in only if g not in names]
        if missing:
            raise SystemExit("groups not in %s: %s" % (groups_dir, missing))
        names = [g for g in names if g in only]
    return names


# ------------------------------------------------------------------ LTA files and volume geometry
def geom_from_affine(shape, affine):
    """FreeSurfer volume geometry (LTA 'volume info') of a grid: dims, voxel size, direction
    cosines and c_ras = the RAS point of voxel (dims / 2) (FreeSurfer's centre convention)."""
    a = np.asarray(affine, np.float64)
    vs = np.sqrt((a[:3, :3] ** 2).sum(0))
    mdc = a[:3, :3] / vs
    dims = np.asarray(shape[:3], np.float64)
    c = a[:3, :3] @ (dims / 2.0) + a[:3, 3]
    return {"valid": 1, "volume": [int(x) for x in shape[:3]], "voxelsize": vs.tolist(),
            "xras": mdc[:, 0].tolist(), "yras": mdc[:, 1].tolist(), "zras": mdc[:, 2].tolist(), "cras": c.tolist()}


def geom_vox2ras(g):
    """4x4 voxel -> RAS of a volume geometry: [Mdc diag(voxelsize) | c_ras - Mdc diag(vs) dims / 2]."""
    dims = np.asarray(g["volume"], np.float64)
    md = np.column_stack([g["xras"], g["yras"], g["zras"]]).astype(np.float64) * np.asarray(g["voxelsize"], np.float64)
    out = np.eye(4)
    out[:3, :3] = md
    out[:3, 3] = np.asarray(g["cras"], np.float64) - md @ (dims / 2.0)
    return out


_GEOM_VECTORS = ("volume", "voxelsize", "xras", "yras", "zras", "cras")


def read_lta(path):
    """FreeSurfer LTA text file -> {type, matrix [4, 4], src, dst} (src / dst: volume geometry dicts,
    {} when absent). One transform only."""
    with open(path) as f:
        raw = f.read().splitlines()
    out = {"type": None, "matrix": None, "src": {}, "dst": {}, "path": path}
    section = None
    i = 0
    while i < len(raw):
        ln = raw[i].split("#", 1)[0].strip()
        i += 1
        if not ln:
            continue
        low = ln.lower()
        if low == "src volume info":
            section = "src"
            continue
        if low == "dst volume info":
            section = "dst"
            continue
        if section is None:
            if "=" in ln:
                key, val = [x.strip() for x in ln.split("=", 1)]
                if key.lower() == "type":
                    out["type"] = int(val.split()[0])
                elif key.lower() == "nxforms" and int(val.split()[0]) != 1:
                    raise ValueError("%s: %s transforms (one expected)" % (path, val))
            elif out["matrix"] is None and re.match(r"^\d+\s+4\s+4$", ln):
                rows = [[float(x) for x in raw[i + k].split()] for k in range(4)]
                out["matrix"] = np.asarray(rows, np.float64)
                i += 4
            continue
        if "=" in ln:
            key, val = [x.strip() for x in ln.split("=", 1)]
            if key in _GEOM_VECTORS:
                vals = [float(x) for x in val.split()]
                out[section][key] = [int(v) for v in vals] if key == "volume" else vals
            elif key == "valid":
                out[section]["valid"] = int(val.split()[0])
            elif key == "filename":
                out[section]["filename"] = val
    if out["type"] is None or out["matrix"] is None or out["matrix"].shape != (4, 4):
        raise ValueError("%s: no LTA type / 4x4 matrix found" % path)
    for sec in ("src", "dst"):
        g = out[sec]
        if g.get("valid") and not all(k in g for k in _GEOM_VECTORS):
            raise ValueError("%s: incomplete %s volume info" % (path, sec))
    return out


def write_lta(path, matrix, src_geom, dst_geom, lta_type=LTA_RAS2RAS, src_name="", dst_name=""):
    """LTA in FreeSurfer's text layout (LTAwriteEx): used by the self-test helpers and tests."""
    def block(title, g, name):
        return [title, "valid = 1  # volume info valid", "filename = %s" % name,
                "volume = %d %d %d" % tuple(g["volume"]),
                "voxelsize = %.15e %.15e %.15e" % tuple(g["voxelsize"]),
                "xras   = %.15e %.15e %.15e" % tuple(g["xras"]), "yras   = %.15e %.15e %.15e" % tuple(g["yras"]),
                "zras   = %.15e %.15e %.15e" % tuple(g["zras"]), "cras   = %.15e %.15e %.15e" % tuple(g["cras"])]
    m = np.asarray(matrix, np.float64)
    lines = (["# transform file %s" % path, "# created by run_robust_template.py", "",
              "type      = %d # %s" % (lta_type, LTA_TYPE_NAMES[lta_type]), "nxforms   = 1",
              "mean      = 0.0000 0.0000 0.0000", "sigma     = 1.0000", "1 4 4"]
             + ["%.15e %.15e %.15e %.15e" % tuple(r) for r in m]
             + block("src volume info", src_geom, src_name) + block("dst volume info", dst_geom, dst_name)
             + ["subject subject-unknown", "fscale 0.100000"])
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def lta_ras2ras(lta):
    """4x4 RAS -> RAS map (source scan -> template) of a parsed LTA."""
    m = lta["matrix"]
    if lta["type"] == LTA_RAS2RAS:
        return m
    if lta["type"] == LTA_VOX2VOX:
        if not (lta["src"].get("valid") and lta["dst"].get("valid")):
            raise ValueError("%s: VOX2VOX LTA without valid volume geometries" % lta["path"])
        return geom_vox2ras(lta["dst"]) @ m @ np.linalg.inv(geom_vox2ras(lta["src"]))
    raise ValueError("%s: unsupported LTA type %s" % (lta["path"], lta["type"]))


def fwd_vox_from_ras2ras(m, affine):
    """Atlas voxel -> scan voxel on the processed grid (affine V) for a scan -> template RAS map M:
    V^-1 M^-1 V (the atlas world is the template RAS frame)."""
    v = np.asarray(affine, np.float64)
    return np.linalg.inv(v) @ np.linalg.inv(m) @ v


def grid_corners(shape):
    s = np.asarray(shape[:3], np.float64) - 1.0
    return np.array([[i, j, k, 1.0] for i in (0.0, s[0]) for j in (0.0, s[1]) for k in (0.0, s[2])]).T


def corner_distance(a, b, shape):
    """Max over the 8 corners c of a grid of |a c - b c| (4x4 maps of voxel coordinates)."""
    c = grid_corners(shape)
    return float(np.sqrt(((((np.asarray(a) - np.asarray(b)) @ c)[:3]) ** 2).sum(0)).max())


# ------------------------------------------------------------------ template frame (--inittp 0)
def flag_value(flags, name):
    """Value after the last ``name`` in a flag list (later flags override earlier ones), or None."""
    flags = [str(f) for f in flags]
    val = None
    for i, f in enumerate(flags[:-1]):
        if f == name:
            val = flags[i + 1]
    return val


def no_init(flags):
    """True when the tool runs with --inittp 0 (no initial registration to a time point): its
    template frame is then offset (module docstring) and it does not register 2 scans."""
    val = flag_value(flags, "--inittp")
    try:
        return val is not None and int(val) == 0
    except ValueError:
        return False


def translation(t):
    out = np.eye(4)
    out[:3, 3] = np.asarray(t, np.float64)
    return out


def brain_centre_ras(img, affine):
    """Intensity-weighted centroid (RAS mm) of a skull-stripped scan (negative values count as 0),
    the tool's brain centre (CostFunctions::centroid, without its 1-based voxel indices)."""
    w = np.maximum(np.asarray(img, np.float64), 0.0)
    tot = float(w.sum())
    if not tot > 0:
        raise ValueError("brain centre: the scan has no positive voxels")
    idx = [float((w.sum(axis=tuple(k for k in range(3) if k != ax)) * np.arange(w.shape[ax])).sum()) / tot
           for ax in range(3)]
    return (np.asarray(affine, np.float64) @ np.r_[idx, 1.0])[:3]


def common_translation(ras_maps, brain_centre):
    """Common translation c (mm) of a group's scan -> template RAS maps M_i: with M_i' = T(-c) M_i the
    plain mean of the template -> scan maps fixes the brain centre b, mean_i M_i'^-1 b = b, i.e.
    c = Fbar^-1(b) - b with Fbar = mean_i M_i^-1. Every scan-to-scan map M_j'^-1 M_i' = M_j^-1 M_i
    is unchanged, and c(T(t) M) = c(M) + t for any translation t of the tool's frame."""
    inv = [np.linalg.inv(np.asarray(m, np.float64)) for m in ras_maps]
    lin = np.mean([x[:3, :3] for x in inv], axis=0)
    tr = np.mean([x[:3, 3] for x in inv], axis=0)
    b = np.asarray(brain_centre, np.float64)
    return np.linalg.solve(lin, b - tr) - b


def tool_frame_to_atlas(shift, a):
    """A 4x4 map or vox2ras given in the tool's template RAS frame, expressed in our atlas world
    (shift = T(-c); None: the frames coincide, as without --inittp 0)."""
    return a if shift is None else np.asarray(shift, np.float64) @ np.asarray(a, np.float64)


def brain_inside_fraction(img, scan_to_atlas_vox, shape, rel=BRAIN_REL):
    """Fraction of a scan's brain voxels (> rel x its maximum) that the scan -> atlas voxel map puts
    inside the atlas grid, [0, n - 1] per axis (None for a scan without positive voxels)."""
    img = np.asarray(img)
    top = float(img.max())
    if not top > 0:
        return None
    pts = np.nonzero(img > rel * top)
    p = np.vstack([np.asarray(pts, np.float64), np.ones(len(pts[0]))])
    q = (np.asarray(scan_to_atlas_vox, np.float64) @ p)[:3]
    hi = np.asarray(shape[:3], np.float64)[:, None] - 1.0
    return float(np.all((q >= 0.0) & (q <= hi), axis=0).mean())


def centrality_mm(fwd_vox, mask, spacing):
    """|mean_i fwd_i(x) - x| in mm at the voxels of ``mask`` (the evaluation's centrality, from the
    matrices): (mean, max), or (None, None) for an empty mask."""
    pts = np.nonzero(mask)
    if not len(pts[0]):
        return None, None
    d = np.mean(np.asarray(fwd_vox, np.float64), axis=0) - np.eye(4)
    u = d[:3, :3] @ np.asarray(pts, np.float64) + d[:3, 3:4]
    n = np.sqrt(((u * np.asarray(spacing, np.float64)[:, None]) ** 2).sum(0))
    return float(n.mean()), float(n.max())


# ------------------------------------------------------------------ resampling and similarity
def resample(src, src_affine, ref_shape, ref_affine, world_map=None, order=1, chunk=16):
    """src resampled onto a reference grid: out(y) = src(src_affine^-1 W ref_affine y), W = world_map
    (reference world -> src world, default identity). order 3 = cubic B-spline (prefiltered once),
    zero outside src. Processed in slabs of ``chunk`` x-slices."""
    w = np.eye(4) if world_map is None else np.asarray(world_map, np.float64)
    vm = np.linalg.inv(np.asarray(src_affine, np.float64)) @ w @ np.asarray(ref_affine, np.float64)
    data = np.asarray(src, np.float64)
    if order > 1:
        data = ndimage.spline_filter(data, order=order)
    ref_shape = tuple(int(s) for s in ref_shape[:3])
    out = np.zeros(ref_shape, np.float32)
    jj, kk = np.meshgrid(np.arange(ref_shape[1], dtype=np.float64), np.arange(ref_shape[2], dtype=np.float64),
                         indexing="ij")
    jk = np.stack([jj.ravel(), kk.ravel()])
    for i0 in range(0, ref_shape[0], chunk):
        i1 = min(i0 + chunk, ref_shape[0])
        n = i1 - i0
        pts = np.vstack([np.repeat(np.arange(i0, i1, dtype=np.float64), jk.shape[1]), np.tile(jk, n),
                         np.ones(n * jk.shape[1])])
        c = (vm @ pts)[:3]
        out[i0:i1] = ndimage.map_coordinates(data, c, order=order, mode="constant", cval=0.0,
                                             prefilter=False).reshape(n, ref_shape[1], ref_shape[2])
    return out


def ncc(a, b, rel_eps=1e-3):
    """Pearson correlation over the voxels where either image exceeds rel_eps x its max (nan if
    undefined)."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("ncc: shapes differ (%s vs %s)" % (a.shape, b.shape))
    m = (np.abs(a) > rel_eps * max(np.abs(a).max(), 1e-30)) | (np.abs(b) > rel_eps * max(np.abs(b).max(), 1e-30))
    if m.sum() < 2:
        return float("nan")
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


# ------------------------------------------------------------------ the FreeSurfer binary
def _tail(path, n=3000):
    try:
        with open(path, errors="replace") as f:
            return f.read()[-n:]
    except OSError:
        return ""


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.lower().startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


class RobustTemplate:
    """mri_robust_template of one FreeSurfer installation, run with FREESURFER_HOME, PATH and
    OMP_NUM_THREADS set (the container does not inherit the host PATH), stdin closed, a timeout."""

    def __init__(self, fs_home, threads=1):
        self.fs_home = os.path.abspath(fs_home)
        self.binary = os.path.join(self.fs_home, "bin", TOOL)
        if not os.access(self.binary, os.X_OK):
            raise SystemExit("%s not found / not executable (FreeSurfer home %s)" % (self.binary, self.fs_home))
        self.threads = max(1, int(threads))
        env = dict(os.environ)
        env["FREESURFER_HOME"] = self.fs_home
        env["PATH"] = os.path.join(self.fs_home, "bin") + os.pathsep + env.get("PATH", "")
        env["OMP_NUM_THREADS"] = str(self.threads)
        self.env = env

    def version(self, timeout=120):
        """First output line of ``mri_robust_template --version`` (None if it fails)."""
        try:
            r = subprocess.run([self.binary, "--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, env=self.env, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return None
        lines = [ln.strip() for ln in r.stdout.decode(errors="replace").splitlines() if ln.strip()]
        return lines[0] if lines else None

    def run(self, args, log_path, timeout, cwd=None):
        """Run the tool with ``args``; stdout + stderr to log_path. Returns the wall clock (s)."""
        cmd = [self.binary] + [str(x) for x in args]
        with open(log_path, "w") as f:
            f.write("$ OMP_NUM_THREADS=%d %s\n" % (self.threads, " ".join(shlex.quote(c) for c in cmd)))
            f.flush()
            t0 = time.time()
            try:
                r = subprocess.run(cmd, cwd=cwd, env=self.env, stdin=subprocess.DEVNULL, stdout=f,
                                   stderr=subprocess.STDOUT, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise RuntimeError("%s timed out after %.0f s (log %s)" % (TOOL, timeout, log_path))
            sec = time.time() - t0
        if r.returncode != 0:
            raise RuntimeError("%s failed (rc %d, log %s):\n%s" % (TOOL, r.returncode, log_path, _tail(log_path)))
        return sec


def tool_command(subs, sdir, ttype, extra=()):
    """Arguments of one template construction and the output paths (all in the scratch folder sdir)."""
    flags = PRESETS[ttype] + list(extra)
    p = {"template": os.path.join(sdir, "template.mgh"),
         "lta": [os.path.join(sdir, s["dir"] + ".lta") for s in subs],
         "mapmov": [os.path.join(sdir, s["dir"] + "_mapmov.mgh") for s in subs],
         "mapmovhdr": [os.path.join(sdir, s["dir"] + "_mapmovhdr.mgh") for s in subs],
         "iscale": [os.path.join(sdir, s["dir"] + "_iscale.txt") for s in subs] if "--iscale" in flags else []}
    args = (["--mov"] + [s["image"] for s in subs] + ["--template", p["template"], "--lta"] + p["lta"]
            + ["--mapmov"] + p["mapmov"] + ["--mapmovhdr"] + p["mapmovhdr"])
    if p["iscale"]:
        args += ["--iscaleout"] + p["iscale"]
    return args + flags, p


def parse_tool_log(text, flags=()):
    """Facts from the tool's output: version line, initial time point and seed, template
    iterations, the last maximal transform change (mm) and whether it met the stop criterion."""
    out = {"version_line": None, "init_tp": None, "seed": None}
    for ln in text.splitlines():
        s = ln.strip()
        if s and not s.startswith("$") and not s.startswith("--"):
            out["version_line"] = s
            break
    m = re.search(r"Will use TP (\d+) as random initial target \(seed (\d+)", text)
    if m:
        out["init_tp"], out["seed"] = int(m.group(1)), int(m.group(2))
    else:
        m = re.search(r"--inittp: Using TP (\d+)", text)
        if m:
            out["init_tp"] = int(m.group(1))
        elif re.search(r"--inittp 0: No initialization", text):
            out["init_tp"] = 0            # no initial registration: first mean from the original scans
    out["global_iterations"] = len(re.findall(r"Working on global iteration : \d+", text))
    ch = [float(x) for x in re.findall(r"Maxchange: ([-+0-9.eE]+)", text)]
    out["maxchange_mm"] = ch
    flags = list(flags)
    eps = float(flags[flags.index("--epsit") + 1]) if "--epsit" in flags[:-1] else DEFAULT_EPSIT
    out["epsit_mm"] = eps
    out["converged"] = (ch[-1] <= eps) if ch else None
    out["not_converged_warnings"] = len(re.findall(r"did not converge", text))
    m = re.search(r"registration took (\d+) minutes and (\d+) seconds", text)
    out["tool_reported_s"] = 60 * int(m.group(1)) + int(m.group(2)) if m else None
    return out


# ------------------------------------------------------------------ conversion and checks
def _read_scan(s, shape, v):
    im = nib.load(s["image"])
    if tuple(im.shape[:3]) != shape or not np.allclose(im.affine, v, atol=1e-4):
        raise ValueError("%s: grid differs from the first scan of the group" % s["image"])
    return np.asarray(im.dataobj, np.float32).reshape(shape)


def frame_gauge(subs, paths, shape, v):
    """--inittp 0: the shift T(-c) that removes the common translation of the tool's maps (module
    docstring; one pass over the LTAs and the scans before the conversion) and its record."""
    raw = [lta_ras2ras(read_lta(p)) for p in paths["lta"]]
    b = np.mean([brain_centre_ras(_read_scan(s, shape, v), v) for s in subs], axis=0)
    c = np.asarray(common_translation(raw, b), np.float64)
    rec = {"reason": "--inittp 0: the tool's no-initialisation path offsets its template frame by a common "
                     "translation (initialAverageSet maps the mean centroid through the vox2ras twice)",
           "definition": "M_i' = T(-c) M_i; c = Fbar^-1(b) - b, Fbar = mean_i M_i^-1 (template -> scan), b = mean "
                         "of the scans' intensity-weighted centroids; scan-to-scan maps unchanged",
           "brain_centre_ras_mm": b.tolist(), "common_translation_mm": c.tolist(),
           "common_translation_norm_mm": float(np.linalg.norm(c)),
           "grid_voxel0_ras_mm": np.asarray(v, np.float64)[:3, 3].tolist()}
    return translation(-c), rec


def convert_group(subs, paths, d, ttype, controls=False, gauge=False):
    """The tool's outputs (paths of tool_command) -> d/{matrices.npz, atlas.nii.gz, atlas_seg.nii.gz}
    and the checks of the module docstring. controls: also the NCC of the WRONG direction (scan
    resampled through M_i instead of M_i^-1) per scan, for the self-test. gauge (--inittp 0): remove
    the common translation of the maps first and compare the tool's outputs in the shifted frame."""
    img0 = nib.load(subs[0]["image"])
    shape, v = tuple(int(x) for x in img0.shape[:3]), np.asarray(img0.affine, np.float64)
    spacing = np.sqrt((v[:3, :3] ** 2).sum(0))
    tmpl_data, vt, tshape = read_mgh(paths["template"])
    shift, frame = frame_gauge(subs, paths, shape, v) if gauge else (None, None)
    rows, fv, labs = [], [], []
    atlas_sum = np.zeros(shape, np.float64)
    cover = np.zeros(shape, np.int32) if frame is not None else None
    for i, s in enumerate(subs):
        img = _read_scan(s, shape, v)
        lta = read_lta(paths["lta"][i])
        m_tool = lta_ras2ras(lta)
        m = m_tool if shift is None else shift @ m_tool          # scan RAS -> our atlas world
        row = {"subject": s["dir"], "lta_type": lta["type"], "det": float(np.linalg.det(m[:3, :3]))}
        row["src_geometry_dev_mm"] = (corner_distance(geom_vox2ras(lta["src"]), v, shape)
                                      if lta["src"].get("valid") else None)
        row["dst_geometry_dev_mm"] = (corner_distance(tool_frame_to_atlas(shift, geom_vox2ras(lta["dst"])),
                                                      tool_frame_to_atlas(shift, vt), tshape)
                                      if lta["dst"].get("valid") else None)
        row["mapmovhdr_dev_mm"] = corner_distance(
            m @ v, tool_frame_to_atlas(shift, read_mgh(paths["mapmovhdr"][i], data=False)[1]), shape)
        mm_data, mm_aff, mm_shape = read_mgh(paths["mapmov"][i])
        mm_aff = tool_frame_to_atlas(shift, mm_aff)
        pred = resample(img, v, mm_shape, mm_aff, world_map=np.linalg.inv(m), order=3)
        row["ncc_vs_mapmov"] = ncc(pred, mm_data)
        if controls:
            row["ncc_inverse_direction"] = ncc(resample(img, v, mm_shape, mm_aff, world_map=m, order=3), mm_data)
        del pred, mm_data
        if ttype == "rigid":
            row["rigid_orthonormality_dev"] = float(np.abs(m[:3, :3].T @ m[:3, :3] - np.eye(3)).max())
        fwd_vox = fwd_vox_from_ras2ras(m, v)
        fwd = F.matrix_field(fwd_vox, shape)
        moved = F.warp(img, fwd, order=1)
        atlas_sum += moved
        row["fwd_mean_mm"] = float(F.norm_mm(fwd, spacing).mean())
        if frame is not None:
            cover += moved > 0
            row["brain_inside_frac"] = brain_inside_fraction(img, np.linalg.inv(fwd_vox), shape)
            row["brain_inside_frac_uncorrected"] = brain_inside_fraction(
                img, np.linalg.inv(fwd_vox_from_ras2ras(m_tool, v)), shape)
            b = np.r_[frame["brain_centre_ras_mm"], 1.0]
            row["brain_centre_disp_mm"] = float(np.linalg.norm((np.linalg.solve(m, b) - b)[:3]))
        if s["labels"]:
            lab = np.rint(np.asarray(nib.load(s["labels"]).dataobj, np.float32)).astype(np.int32).reshape(shape)
            labs.append(F.warp(lab, fwd, order=0))
        del fwd, moved
        fv.append(fwd_vox)
        rows.append(row)
    os.makedirs(d, exist_ok=True)
    atlas = (atlas_sum / len(subs)).astype(np.float32)
    save_nii(atlas, v, os.path.join(d, "atlas.nii.gz"))
    if len(labs) == len(subs):
        save_nii(MajorityVote(np.stack(labs)).full().astype(np.int32), v, os.path.join(d, "atlas_seg.nii.gz"))
    del labs
    fv = np.stack(fv)
    iv = np.linalg.inv(fv)
    vi = np.linalg.inv(v)
    note = ("mri_robust_template: fwd = atlas -> subject point map (x_subject = M x_atlas), inv = fwd^-1 "
            "(= the tool's RAS2RAS subject -> template map in world units); vox = processed-grid voxel "
            "coords, world = scanner (RAS) mm of the grid affine; atlas world = the tool's template RAS frame")
    if frame is not None:
        note += (" shifted by -c (--inittp 0: common translation of the maps removed, inv = T(-c) x the tool's "
                 "map; c in _robust_template_work/<type>/<group>/rt_check.json frame)")
    np.savez(os.path.join(d, "matrices.npz"), subjects=np.array([s["dir"] for s in subs]), fwd_vox=fv, inv_vox=iv,
             fwd_world=v @ fv @ vi, inv_world=v @ iv @ vi, note=note)
    tmpl_on_grid = resample(tmpl_data, tool_frame_to_atlas(shift, vt), shape, v, order=1)
    if frame is not None:
        cen_mean, cen_max = centrality_mm(fv, 2 * cover >= len(subs), spacing)
        xb = np.linalg.solve(v, np.r_[frame["brain_centre_ras_mm"], 1.0])
        tc = np.asarray(geom_from_affine(tshape, vt)["cras"], np.float64)
        unc = [r["brain_inside_frac_uncorrected"] for r in rows]
        frame.update(
            tool_template_cras_mm=tc.tolist(), template_cras_mm=(tc + shift[:3, 3]).tolist(),
            centrality_mean_mm=cen_mean, centrality_max_mm=cen_max,
            centrality_at_brain_centre_mm=float(np.linalg.norm(((fv.mean(0) @ xb - xb)[:3]) * spacing)),
            atlas_mask_voxels=int((2 * cover >= len(subs)).sum()),
            uncorrected_min_brain_inside_frac=None if any(x is None for x in unc) else float(min(unc)))
    return summarize_checks(rows, ttype, ncc(atlas, tmpl_on_grid), frame)


def summarize_checks(rows, ttype, ncc_template, frame=None):
    def worst(key, fn):
        vals = [r[key] for r in rows]
        if any(x is None or not np.isfinite(x) for x in vals):
            return None
        return float(fn(vals))
    c = {"subjects": rows, "thresholds": dict(THRESHOLDS), "lta_types": sorted({r["lta_type"] for r in rows}),
         "max_src_geometry_dev_mm": worst("src_geometry_dev_mm", max),
         "max_dst_geometry_dev_mm": worst("dst_geometry_dev_mm", max),
         "max_mapmovhdr_dev_mm": worst("mapmovhdr_dev_mm", max), "min_ncc_vs_mapmov": worst("ncc_vs_mapmov", min),
         "ncc_atlas_vs_template": ncc_template if np.isfinite(ncc_template) else None,
         "min_det": worst("det", min)}
    if ttype == "rigid":
        c["max_rigid_orthonormality_dev"] = worst("rigid_orthonormality_dev", max)
    if frame is not None:
        c["thresholds"].update(FRAME_THRESHOLDS)
        c["min_brain_inside_frac"] = worst("brain_inside_frac", min)
        c["frame"] = frame
    t = THRESHOLDS
    tests = [("lta_type", all(x in (LTA_VOX2VOX, LTA_RAS2RAS) for x in c["lta_types"])),
             ("matrices", c["min_det"] is not None and c["min_det"] > 0),
             ("src_geometry", c["max_src_geometry_dev_mm"] is not None and c["max_src_geometry_dev_mm"] <= t["geometry_mm"]),
             ("dst_geometry", c["max_dst_geometry_dev_mm"] is not None and c["max_dst_geometry_dev_mm"] <= t["geometry_mm"]),
             ("mapmovhdr", c["max_mapmovhdr_dev_mm"] is not None and c["max_mapmovhdr_dev_mm"] <= t["mapmovhdr_mm"]),
             ("mapmov", c["min_ncc_vs_mapmov"] is not None and c["min_ncc_vs_mapmov"] >= t["ncc_mapmov"]),
             ("template", c["ncc_atlas_vs_template"] is not None and c["ncc_atlas_vs_template"] >= t["ncc_atlas_template"])]
    if ttype == "rigid":
        tests.append(("rigid", c["max_rigid_orthonormality_dev"] is not None
                      and c["max_rigid_orthonormality_dev"] <= t["rigid_orthonormality"]))
    if frame is not None:
        tests.append(("frame", c["min_brain_inside_frac"] is not None
                      and c["min_brain_inside_frac"] >= FRAME_THRESHOLDS["brain_inside_frac"]))
    c["failed"] = [name for name, ok in tests if not ok]
    c["pass"] = not c["failed"]
    return c


# ------------------------------------------------------------------ patient-level mode
def _scratch_root():
    """$TMPDIR (/scratch/$SLURM_JOB_ID in jobs) when usable, else Python's temp folder."""
    t = os.environ.get("TMPDIR")
    if t and os.path.isdir(t) and os.access(t, os.W_OK):
        return t
    return tempfile.gettempdir()


def run_one_group(tool, a, g, ttype, extra, info, grid_shape):
    """One patient's template construction + conversion + checks. Returns (group, ok, message)."""
    work = os.path.join(a.out, "_%s_work" % a.method_prefix, ttype, g)
    gdir = os.path.join(a.out, "%s_%s" % (a.method_prefix, ttype), g)
    d, stage, failed_dir = (os.path.join(gdir, x) for x in ("fields", "fields.tmp", "fields_failed"))
    sdir = None
    try:
        os.makedirs(work, exist_ok=True)
        # no run_info.json: everything here is from an unfinished earlier attempt
        for f in os.listdir(work):
            if f in ("error.txt", "rt_check.json") or f.endswith((".lta", "_iscale.txt")):
                os.remove(os.path.join(work, f))
        for p in (d, stage, failed_dir, os.path.join(work, "images")):
            if os.path.isdir(p):
                shutil.rmtree(p)
        subs = find_subjects(a.processed_dir, a.label_name, os.path.join(a.groups_dir, g + ".txt"))
        if len(subs) < 2:
            raise ValueError("group %s has %d scans" % (g, len(subs)))
        flags = PRESETS[ttype] + list(extra)
        gauge = no_init(flags)
        if gauge and len(subs) < 3:
            raise ValueError("group %s has %d scans: with --inittp 0 %s does not register 2 scans (its 2-scan path "
                             "registers only from an initial time point), so this setting needs >= 3"
                             % (g, len(subs), TOOL))
        shape = tuple(int(x) for x in nib.load(subs[0]["image"]).shape[:3])
        if grid_shape is not None and shape != grid_shape:
            raise ValueError("group %s is on a %s grid, the run on %s (one processed grid per run)" % (g, shape, grid_shape))
        sdir = tempfile.mkdtemp(prefix="rt_%s_%s_" % (ttype, g), dir=_scratch_root())
        args, paths = tool_command(subs, sdir, ttype, extra)
        log_path = os.path.join(work, "robust_template.log")
        t_tool = tool.run(args, log_path, a.timeout, cwd=sdir)
        with open(log_path, errors="replace") as f:
            tinfo = parse_tool_log(f.read(), flags)
        t1 = time.time()
        checks = convert_group(subs, paths, stage, ttype, controls=getattr(a, "controls", False), gauge=gauge)
        t_conv = time.time() - t1
        for p in paths["lta"] + paths["iscale"]:
            if os.path.isfile(p):
                shutil.copy2(p, work)
        if a.keep_work:
            idir = os.path.join(work, "images")
            os.makedirs(idir, exist_ok=True)
            for p in [paths["template"]] + paths["mapmov"] + paths["mapmovhdr"]:
                if os.path.isfile(p):
                    shutil.copy2(p, idir)
        _write_json_atomic(checks, os.path.join(work, "rt_check.json"))
        if not checks["pass"]:
            os.rename(stage, failed_dir)
            return g, False, "checks FAILED: %s (see %s/rt_check.json; outputs in %s)" % (
                ", ".join(checks["failed"]), work, failed_dir)
        os.rename(stage, d)
        timing = {"robust_template_s": t_tool, "robust_template_hms": hms(t_tool),
                  "robust_template_cpu_h": t_tool * tool.threads / 3600.0, "threads": tool.threads,
                  "parallel_groups": getattr(a, "parallel_groups_used", None), "conversion_s": t_conv,
                  "tool_reported_s": tinfo.get("tool_reported_s"), "n_subjects": len(subs), "host": socket.gethostname(),
                  "cpu_model": cpu_model(),
                  "note": "robust_template_s = wall clock of the mri_robust_template call (registrations + template "
                          "+ writing the template, LTAs and the 2 x n verification volumes to node-local scratch) "
                          "with `threads` OpenMP threads, `parallel_groups` patients running at the same time on "
                          "the node; conversion_s = our matrices, atlas and checks (not part of the method)."}
        if gauge:
            convention = ("matrices.npz (python -m evaluation run --matrices); fwd_vox = V^-1 (T(-c) M)^-1 V with M "
                          "the tool's RAS2RAS scan -> template map and c the common translation of the patient's "
                          "maps (--inittp 0; checks.frame)")
        else:
            convention = ("matrices.npz (python -m evaluation run --matrices); "
                          "fwd_vox = V^-1 M^-1 V with M the tool's RAS2RAS scan -> template map")
        meta = dict(info or {})
        meta.update(group=g, type=ttype, subjects=[s["dir"] for s in subs], flags=flags,
                    command=[tool.binary] + [str(x) for x in args], tool_log=tinfo, timing=timing, checks=checks,
                    dense_fields=False, convention=convention)
        _write_json_atomic(meta, os.path.join(work, "run_info.json"))
        msg = ("%d scans, %s %s, init TP %s, %d template iterations (last change %s mm), min NCC vs "
               "mapmov %.5f, mapmovhdr %.1e mm, geometry %.1e mm, atlas vs template %.4f" % (
                   len(subs), TOOL, hms(t_tool), tinfo.get("init_tp"), tinfo["global_iterations"],
                   tinfo["maxchange_mm"][-1] if tinfo["maxchange_mm"] else "n/a",
                   checks["min_ncc_vs_mapmov"], checks["max_mapmovhdr_dev_mm"],
                   checks["max_src_geometry_dev_mm"], checks["ncc_atlas_vs_template"]))
        if gauge:
            fr = checks["frame"]
            msg += ("; frame shift %.1f mm removed: brain inside the atlas grid min %.4f (uncorrected %s), "
                    "centrality %s mm" % (fr["common_translation_norm_mm"], checks["min_brain_inside_frac"],
                                          _fmt(fr["uncorrected_min_brain_inside_frac"], "%.4f"),
                                          _fmt(fr["centrality_mean_mm"], "%.3f")))
        return g, True, msg
    except Exception as e:  # noqa: BLE001  (one failing patient must not stop the others)
        if os.path.isdir(work):
            with open(os.path.join(work, "error.txt"), "w") as f:
                f.write(traceback.format_exc())
        return g, False, "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else "")
    finally:
        if sdir:
            shutil.rmtree(sdir, ignore_errors=True)
        if os.path.isdir(stage):
            shutil.rmtree(stage, ignore_errors=True)


def run_groups(tool, a, ttype, info=None):
    """Patient-level mode: one template construction per group file, a.parallel_groups patients at a
    time (0 = a.cpus // threads). Returns the exit status (0 ok, 1 some group failed, 2 no groups)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    groups = list_groups(a.groups_dir, a.groups)
    if not groups:
        log("no group files in %s" % a.groups_dir)
        return 2
    gd = os.path.join(a.out, "%s_%s" % (a.method_prefix, ttype), "groups")
    os.makedirs(gd, exist_ok=True)
    for f in os.listdir(a.groups_dir):
        if f.endswith(".txt") or f == "groups.csv":
            shutil.copyfile(os.path.join(a.groups_dir, f), os.path.join(gd, f))
    work_root = os.path.join(a.out, "_%s_work" % a.method_prefix, ttype)
    todo = [g for g in groups if not os.path.isfile(os.path.join(work_root, g, "run_info.json"))]
    want = int(a.parallel_groups) if int(a.parallel_groups) > 0 else max(1, int(a.cpus) // tool.threads)
    par = max(1, min(want, len(todo) or 1))
    a.parallel_groups_used = par
    extra = shlex.split(a.rt_args or "")
    log("%s %s: %d groups, %d already done, %d to run, %d at a time with %d thread(s) each; flags %s" % (
        TOOL, ttype, len(groups), len(groups) - len(todo), len(todo), par, tool.threads,
        " ".join(PRESETS[ttype] + extra)))
    if not todo:
        return 0
    grid_shape = None                 # from the first readable group; unreadable groups fail on their own
    for g in todo:
        try:
            first = find_subjects(a.processed_dir, a.label_name, os.path.join(a.groups_dir, g + ".txt"))[0]
            grid_shape = tuple(int(x) for x in nib.load(first["image"]).shape[:3])
            break
        except (OSError, ValueError, IndexError):
            continue
    if grid_shape is not None:
        F.identity_grid(grid_shape)   # fill the shared identity-grid cache before the worker threads start
    meta = dict(info or {})
    meta.update(fs_home=tool.fs_home, tool_version=tool.version(), threads=tool.threads)
    t0 = time.time()
    failed, done = [], 0
    with ThreadPoolExecutor(max_workers=par) as ex:
        futures = [ex.submit(run_one_group, tool, a, g, ttype, extra, meta, grid_shape) for g in todo]
        for fut in as_completed(futures):
            g, ok, msg = fut.result()
            done += 1
            log("[%d/%d, %s] %s %s: %s" % (done, len(todo), hms(time.time() - t0), g, "OK" if ok else "FAILED", msg))
            if not ok:
                failed.append(g)
    log("%s %s groups: %d done, %d already done, %d failed (of %d)%s; wall %s" % (
        TOOL, ttype, len(todo) - len(failed), len(groups) - len(todo), len(failed), len(groups),
        (": " + " ".join(sorted(failed))) if failed else "", hms(time.time() - t0)))
    return 1 if failed else 0


# ------------------------------------------------------------------ self-test
def _rotation(angles):
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    return (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))


def synthetic_base(rng, shape, blob_scale=1.0):
    """Skull-stripped-like phantom in [0, 1]: random smooth blobs on a tissue floor inside an
    ellipsoid (sharp brain boundary, zero background) and 4 labels (intensity quantile bins). The
    ellipsoid and the blob positions scale with the grid; blob_scale multiplies the blob widths (2-5
    voxels), so a larger grid can carry the same design (1.0: the original phantom, draw for draw)."""
    xx = np.indices(shape).astype(np.float64)
    c = (np.asarray(shape, np.float64) - 1) / 2.0
    radii = np.asarray(shape, np.float64) * np.array([0.31, 0.33, 0.30])
    r = np.sqrt((((xx - c[:, None, None, None]) / radii[:, None, None, None]) ** 2).sum(0))
    inside = r < 1.0
    blob = np.zeros(shape)
    for _ in range(40):
        ctr = c + rng.uniform(-0.8, 0.8, 3) * radii
        blob += rng.uniform(0.3, 1.0) * np.exp(-((xx - ctr[:, None, None, None]) ** 2).sum(0)
                                               / (2.0 * (blob_scale * rng.uniform(2.0, 5.0)) ** 2))
    img = (0.25 + blob / blob.max()) * inside
    img /= img.max()
    lab = np.zeros(shape, np.int32)
    q = np.quantile(img[inside], [0.4, 0.65, 0.85])
    lab[inside] = 1 + np.digitize(img[inside], q)
    return img.astype(np.float32), lab


def synthetic_map(rng, shape, ttype):
    """Voxel map scan -> base about the grid centre: rotation up to 6 deg per axis, translation up to
    4 mm; affine adds per-axis scale up to +-6 % and shears up to 0.04."""
    a = _rotation(np.deg2rad(rng.uniform(-6.0, 6.0, 3)))
    if ttype == "affine":
        h = np.eye(3)
        h[0, 1], h[0, 2], h[1, 2] = rng.uniform(-0.04, 0.04, 3)
        a = a @ np.diag(np.exp(rng.uniform(-0.06, 0.06, 3))) @ h
    c = (np.asarray(shape, np.float64) - 1) / 2.0
    b = np.eye(4)
    b[:3, :3] = a
    b[:3, 3] = c - a @ c + rng.uniform(-4.0, 4.0, 3)
    return b


def synthetic_processed(proc, base, lab, affine, rng, n, ttype):
    """<proc>/S<i>_T1w/{image, labels_synthseg}.nii.gz: scan i(x) = base(B_i x) (voxel maps B_i),
    plus selftest_truth_world.txt = V B_i V^-1 (scan world -> base world; read only by the local
    stand-in of the binary). Returns {folder: B_i}."""
    truth = {}
    for i in range(n):
        b = synthetic_map(rng, base.shape, ttype)
        dd = os.path.join(proc, "S%d_T1w" % i)
        os.makedirs(dd)
        u = F.matrix_field(b, base.shape)
        save_nii(F.warp(base, u, 1), affine, os.path.join(dd, "image.nii.gz"))
        save_nii(F.warp(lab, u, 0).astype(np.int32), affine, os.path.join(dd, "labels_synthseg.nii.gz"))
        np.savetxt(os.path.join(dd, TRUTH_FILE), affine @ b @ np.linalg.inv(affine))
        truth["S%d_T1w" % i] = b
    return truth


def _pair_errors(mats, truth, labels, members, wrong_direction=False):
    """Errors (mm, 1 mm grid) of scan j -> scan i maps through the template, F_i F_j^-1, against the
    truth B_i^-1 B_j at the labelled voxels of scan j, all ordered pairs of a group."""
    errs = []
    for j in members:
        pts = np.argwhere(labels[j] > 0)[::3].T.astype(np.float64)
        pts = np.vstack([pts, np.ones(pts.shape[1])])
        for i in members:
            if i == j:
                continue
            fi, fj = mats[i][0], mats[j][0]
            est = (np.linalg.inv(fi) @ fj) if wrong_direction else (fi @ np.linalg.inv(fj))
            true = np.linalg.inv(truth[i]) @ truth[j]
            errs.append(np.sqrt((((est - true) @ pts)[:3] ** 2).sum(0)))
    return np.concatenate(errs)


def _linear_part_dev(m, shape):
    """Max over the grid corners of |(L - I)(x - x0)| (mm on a 1 mm grid; L = linear part of m, x0 =
    grid centre): how far a voxel map is from a pure translation."""
    x0 = np.r_[(np.asarray(shape[:3], np.float64) - 1.0) / 2.0, 1.0]
    return corner_distance(m, translation((m @ x0 - x0)[:3]), shape)


# rigid: the tool's 2-scan (halfway) and iterative paths; affine (--inittp 0, where 2 scans are not
# registered): the iterative path with 3 and 4 scans (MIRIAD patients have 4-12)
SELFTEST_GROUPS = {"rigid": (("PA", ["S0_T1w", "S1_T1w"]), ("PB", ["S2_T1w", "S3_T1w", "S4_T1w"])),
                   "affine": (("PA", ["S0_T1w", "S1_T1w", "S2_T1w"]),
                              ("PB", ["S3_T1w", "S4_T1w", "S5_T1w", "S6_T1w"]))}
SELFTEST_PATHS = {"rigid": "2 scans: halfway path, 3 scans: iterative",
                  "affine": "3 and 4 scans: iterative path with --inittp 0"}
# Phantom grid per type: RAS-aligned 1 mm like the processed data, origin = RAS of voxel 0 (grid centre at
# RAS (-2.5, -6.5, 2.5)), blob_scale of synthetic_base, random seed. With --inittp 0 (affine) the tool has
# no initial transforms, so the registrations of its first template iterations stop at pyramid level 3
# (MultiRegistration::computeTemplate: maxres 3 in the 3 passes of iteration 1, 2 in iteration 2, then 0),
# and Registration::computeMultiresRegistration exits ("Input images have insufficient resoltuion", rc 251)
# unless the Gaussian pyramid has >= 4 levels: getGPLimits halves the smallest axis while it stays above 16
# voxels, which needs >= 136 voxels on every axis (144 leaves 8). The rigid default path registers down to
# level 0 only (initialXforms, then template iterations from those transforms): any grid >= 16^3.
SELFTEST_GRIDS = {"rigid": {"shape": (56, 64, 48), "origin": (-30.0, -38.0, -21.0), "blob_scale": 1.0, "seed": 0},
                  "affine": {"shape": (144, 160, 152), "origin": (-74.0, -86.0, -73.0), "blob_scale": 2.5,
                             "seed": 1}}


def self_test(tool, keep=False):
    """Synthetic end-to-end test of the patient-level code with ``tool`` (see the module docstring)."""
    import types
    ok = True

    def check(name, cond, val=""):
        nonlocal ok
        ok &= bool(cond)
        log("%-78s %s  (%s)" % (name, "PASS" if cond else "FAIL", val))

    t_start = time.time()
    tmp = tempfile.mkdtemp(prefix="rt_selftest_", dir=_scratch_root())
    log("self-test in %s; %s: %s" % (tmp, tool.binary, tool.version()))
    for ttype in ("rigid", "affine"):
        grid = SELFTEST_GRIDS[ttype]
        shape = tuple(int(s) for s in grid["shape"])
        affine = np.eye(4)
        affine[:3, 3] = grid["origin"]          # RAS-aligned 1 mm grid, origin off the grid centre
        if no_init(PRESETS[ttype]):
            log("%s phantoms: %d x %d x %d voxels, 1 mm (--inittp 0: the tool's first registrations stop at its "
                "pyramid level 3, which needs >= 136 voxels per axis)" % ((ttype,) + shape))
        rng = np.random.RandomState(grid["seed"])
        base, lab = synthetic_base(rng, shape, grid["blob_scale"])
        groups = SELFTEST_GROUPS[ttype]
        proc = os.path.join(tmp, "processed_" + ttype)
        truth = synthetic_processed(proc, base, lab, affine, rng, sum(len(m) for _, m in groups), ttype)
        labels = {s: np.asarray(nib.load(os.path.join(proc, s, "labels_synthseg.nii.gz")).dataobj) for s in truth}
        gdir = os.path.join(tmp, "groups_" + ttype)
        os.makedirs(gdir)
        for g, members in groups:
            with open(os.path.join(gdir, g + ".txt"), "w") as f:
                f.write("\n".join(members) + "\n")
        out = os.path.join(tmp, "out_" + ttype)
        a = types.SimpleNamespace(groups_dir=gdir, groups=None, out=out, method_prefix=METHOD_PREFIX,
                                  processed_dir=proc, label_name="synthseg", parallel_groups=2, cpus=2, rt_args="",
                                  keep_work=False, timeout=1800.0, controls=True)
        t = time.time()
        rc = run_groups(tool, a, ttype, {"self_test": True})
        wroot = os.path.join(out, "_%s_work" % METHOD_PREFIX, ttype)
        markers = {g: os.path.join(wroot, g, "run_info.json") for g, _ in groups}
        all_done = rc == 0 and all(os.path.isfile(p) for p in markers.values())
        check("%s: run_groups rc 0, both patients done (%s) (%.0f s)" % (
            ttype, SELFTEST_PATHS[ttype], time.time() - t), all_done, "rc %s" % rc)
        ctrl, corr = [], []
        for g, members in groups:
            cpath = os.path.join(wroot, g, "rt_check.json")
            if not os.path.isfile(cpath):       # the tool or the conversion failed before the checks
                check("%s %s: tool ran and the outputs were converted" % (ttype, g), False,
                      _tail(os.path.join(wroot, g, "error.txt"), 1500))
                continue
            c = _load_json(cpath)
            if os.path.isfile(markers[g]):
                ri = _load_json(markers[g])
                tl = ri["tool_log"]
                log("%s %s: init TP %s (seed %s), %d template iterations, last change %s mm, %s %.1f s" % (
                    ttype, g, tl.get("init_tp"), tl.get("seed"), tl["global_iterations"], tl["maxchange_mm"][-1:],
                    TOOL, ri["timing"]["robust_template_s"]))
            gauge = no_init(PRESETS[ttype])
            if gauge:
                with open(os.path.join(wroot, g, "robust_template.log"), errors="replace") as f:
                    tl0 = parse_tool_log(f.read())
                check("%s %s: the tool ran its no-initialisation path (--inittp 0 in its log)" % (ttype, g),
                      tl0["init_tp"] == 0, "init TP %s" % tl0["init_tp"])
                fr = c.get("frame")
                check("%s %s: the common translation of the maps was removed (rt_check.json frame)" % (ttype, g),
                      fr is not None, None if fr is None else "|c| %.2f mm" % fr["common_translation_norm_mm"])
                if fr is not None:
                    log("%s %s: the tool's template frame is offset by c = (%.2f, %.2f, %.2f) mm (RAS of grid voxel 0: "
                        "(%.1f, %.1f, %.1f)); brain inside the atlas grid %s, uncorrected %s; centrality %s mm" % (
                            (ttype, g) + tuple(fr["common_translation_mm"]) + tuple(fr["grid_voxel0_ras_mm"])
                            + (_fmt(c.get("min_brain_inside_frac"), "%.4f"),
                               _fmt(fr["uncorrected_min_brain_inside_frac"], "%.4f"),
                               _fmt(fr["centrality_mean_mm"], "%.3f"))))
                    check("%s %s: frame: with c removed every scan's brain maps into the atlas grid [min fraction]"
                          % (ttype, g), "frame" not in c["failed"], _fmt(c.get("min_brain_inside_frac"), "%.4f"))
            check("%s %s: LTA type RAS2RAS; src geometry == NIfTI affine, dst == template header [mm]" % (ttype, g),
                  c["lta_types"] == [LTA_RAS2RAS] and "src_geometry" not in c["failed"]
                  and "dst_geometry" not in c["failed"],
                  "%s / %s" % (_fmt(c["max_src_geometry_dev_mm"]), _fmt(c["max_dst_geometry_dev_mm"])))
            check("%s %s: LTA M V == vox2ras of the tool's --mapmovhdr scans [mm]" % (ttype, g),
                  "mapmovhdr" not in c["failed"], _fmt(c["max_mapmovhdr_dev_mm"]))
            check("%s %s: our resampling through M^-1 == the tool's --mapmov scans (min NCC)" % (ttype, g),
                  "mapmov" not in c["failed"], _fmt(c["min_ncc_vs_mapmov"], "%.5f"))
            check("%s %s: our atlas == the tool's template (NCC)" % (ttype, g), "template" not in c["failed"],
                  _fmt(c["ncc_atlas_vs_template"], "%.4f"))
            if ttype == "rigid":
                check("rigid %s: RAS2RAS maps are rotations" % g, "rigid" not in c["failed"],
                      _fmt(c["max_rigid_orthonormality_dev"]))
            check("%s %s: all production checks pass" % (ttype, g), c["pass"], c["failed"])
            ctrl += [r["ncc_inverse_direction"] for r in c["subjects"]]
            corr += [r["ncc_vs_mapmov"] for r in c["subjects"]]
            gfields = os.path.join(out, "%s_%s" % (METHOD_PREFIX, ttype), g, "fields" if c["pass"] else "fields_failed")
            mats = F.load_matrices(os.path.join(gfields, "matrices.npz"))
            e = _pair_errors(mats, truth, labels, members)
            ew = _pair_errors(mats, truth, labels, members, wrong_direction=True)
            check("%s %s: scan j -> i via the template recovers the known maps (mean / p99 mm)" % (ttype, g),
                  e.mean() < 0.5 and np.percentile(e, 99) < 1.5, "%.3f / %.3f" % (e.mean(), np.percentile(e, 99)))
            check("%s %s: control: wrong direction (M instead of M^-1) misses them (mean mm)" % (ttype, g),
                  ew.mean() > 1.0, "%.2f" % ew.mean())
            if gauge:       # the translation is the frame gauge: a fixed time point keeps its linear part
                dist = [_linear_part_dev(np.linalg.inv(mats[s][0]), shape) for s in members]
                check("%s %s: every scan is moved to the template (no fixed time point; linear part) [min mm]"
                      % (ttype, g), min(dist) > 0.1, "%.2f" % min(dist))
            else:
                dist = [corner_distance(np.linalg.inv(mats[s][0]), np.eye(4), shape) for s in members]
                check("%s %s: every scan is moved to the template (no fixed time point) [min mm]" % (ttype, g),
                      min(dist) > 0.1, "%.2f" % min(dist))
            atlas = np.asarray(nib.load(os.path.join(gfields, "atlas.nii.gz")).dataobj)
            msk = atlas > 0.05 * atlas.max()
            gpts = np.argwhere(msk).T.astype(np.float64)
            gpts = np.vstack([gpts, np.ones(gpts.shape[1])])
            mean_disp = np.mean([(mats[s][0] @ gpts - gpts)[:3] for s in members], axis=0)
            cen = float(np.sqrt((mean_disp ** 2).sum(0)).mean())
            check("%s %s: centrality |mean_i fwd_i| over the atlas mask [mm]" % (ttype, g), cen < 1.0, "%.3f" % cen)
        if ctrl:
            check("%s: control: wrong direction lowers the mapmov NCC (median, vs correct)" % ttype,
                  np.median(ctrl) < np.median(corr) - 0.02, "%.4f vs %.4f" % (np.median(ctrl), np.median(corr)))
        if not all_done:                        # layout, evaluation and resume need both patients done
            continue
        fd = os.path.join(out, "%s_%s" % (METHOD_PREFIX, ttype), "PB", "fields")
        have = sorted(os.listdir(fd))
        check("%s: fields/ = matrices.npz + atlas + atlas_seg" % ttype,
              have == ["atlas.nii.gz", "atlas_seg.nii.gz", "matrices.npz"], have)
        gcopy = os.path.join(out, "%s_%s" % (METHOD_PREFIX, ttype), "groups")
        check("%s: group files copied for eval_miriad.sh" % ttype, sorted(os.listdir(gcopy)) == ["PA.txt", "PB.txt"],
              sorted(os.listdir(gcopy)))
        wk = sorted(os.listdir(os.path.join(wroot, "PB")))
        want = sorted(["robust_template.log", "rt_check.json", "run_info.json"] + ["%s.lta" % s for s in groups[1][1]]
                      + ["%s_iscale.txt" % s for s in groups[1][1]])
        check("%s: work folder keeps LTAs, scales, log, checks; no images" % ttype, wk == want, wk)
        ev = {}
        for tag in ("rt", "identity"):
            o = os.path.join(tmp, "eval_%s_%s" % (ttype, tag))
            cmd = [sys.executable, "-m", "evaluation", "run", "--processed-dir", proc, "--label-name", "synthseg",
                   "--subjects-file", os.path.join(gdir, "PB.txt"), "--method", tag, "--pairs", "all", "--out", o]
            cmd += (["--identity"] if tag == "identity" else
                    ["--matrices", os.path.join(fd, "matrices.npz"), "--atlas", os.path.join(fd, "atlas.nii.gz"),
                     "--atlas-seg", os.path.join(fd, "atlas_seg.nii.gz")])
            r = subprocess.run(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            ev[tag] = _load_json(os.path.join(o, "summary.json")) if r.returncode == 0 else None
            if r.returncode != 0:
                log(r.stdout.decode(errors="replace")[-2000:])
        pd = {k: (v["pair_metrics"]["pair_dice"]["mean"] if v else float("nan")) for k, v in ev.items()}
        # exact maps give ~0.89 here (labels resampled twice by nearest neighbour), identity ~0.33; affine (larger
        # phantom, larger label regions): ~0.95, identity ~0.60
        check("%s: python -m evaluation run --matrices: pair Dice > max(0.7, identity + 0.2)" % ttype,
              ev["rt"] is not None and pd["rt"] > max(0.7, pd["identity"] + 0.2),
              "%.4f vs identity %.4f" % (pd["rt"], pd["identity"]))
        mtime = os.path.getmtime(markers["PB"])
        rc2 = run_groups(tool, a, ttype, {"self_test": True})
        check("%s: a rerun skips finished patients" % ttype, rc2 == 0 and os.path.getmtime(markers["PB"]) == mtime, rc2)
    log("self-test files: %s (%.0f s)" % (tmp, time.time() - t_start))
    if not keep and ok:
        shutil.rmtree(tmp, ignore_errors=True)
    log("SELF-TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true", help="synthetic end-to-end test with the real binary (minutes)")
    ap.add_argument("--keep-self-test", action="store_true", help="keep the self-test files")
    ap.add_argument("--fs-home", default=os.environ.get("FREESURFER_HOME") or DEFAULT_FS_HOME,
                    help="FreeSurfer home with bin/%s (default $FREESURFER_HOME or %s)" % (TOOL, DEFAULT_FS_HOME))
    ap.add_argument("--type", choices=("rigid", "affine"))
    ap.add_argument("--processed-dir", help="<scan>_T1w/image.nii.gz folders on one common grid")
    ap.add_argument("--groups-dir", help="<group>.txt files of python -m evaluation.groups write-groups")
    ap.add_argument("--out", help="output root (e.g. $PROJ/results/predict_miriad)")
    ap.add_argument("--groups", nargs="+", default=None, help="only these groups")
    ap.add_argument("--label-name", default="synthseg", help="labels_<name>.nii.gz (default %(default)s)")
    ap.add_argument("--method-prefix", default=METHOD_PREFIX, help="output folder prefix (default %(default)s)")
    ap.add_argument("--threads", type=int, default=1, help="OpenMP threads per template construction (default 1)")
    ap.add_argument("--parallel-groups", type=int, default=0, help="patients at a time (default 0 = cpus // threads)")
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="CPUs of the job (default $SLURM_CPUS_PER_TASK or 1)")
    ap.add_argument("--rt-args", default="",
                    help="extra %s flags appended to the preset (use --rt-args='--maxit 8')" % TOOL)
    ap.add_argument("--timeout", type=float, default=6 * 3600.0, help="seconds per patient (default 6 h)")
    ap.add_argument("--keep-work", action="store_true", help="also keep the tool's images in <work>/images/")
    ap.add_argument("--controls", action="store_true",
                    help="also record the wrong-direction control NCC per scan (one more resampling per scan)")
    a = ap.parse_args(argv)
    if a.self_test:
        sys.exit(0 if self_test(RobustTemplate(a.fs_home, a.threads), a.keep_self_test) else 1)
    for k in ("type", "processed_dir", "groups_dir", "out"):
        if not getattr(a, k):
            ap.error("--%s is required" % k.replace("_", "-"))
    tool = RobustTemplate(a.fs_home, a.threads)
    info = {"processed_dir": os.path.abspath(a.processed_dir), "groups_dir": os.path.abspath(a.groups_dir),
            "python": sys.version.split()[0], "numpy": np.__version__, "nibabel": nib.__version__}
    sys.exit(run_groups(tool, a, a.type, info))


if __name__ == "__main__":
    main()
