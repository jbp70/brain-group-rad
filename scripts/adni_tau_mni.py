#!/usr/bin/env python
"""ADNI tau PET population-template experiment: MNI-affine preprocessing of the baseline T1s and
baseline PETs onto ONE 160x224x192 1 mm grid (LUMIR grid, MNI world). Jay runs these steps (data handling).

Geometry. Every matrix is a 4x4 POINT map in world RAS mm (nibabel convention); image(x) = data at
inv(affine) @ x. ANTs / ITK .mat files map FIXED points to MOVING points (adni_tau_common.read_itk_affine
returns them as RAS point maps).
    A_T1  = read_itk_affine(<t1_mni>/<pid>_T1w/affine_to_template.mat)
            MNI / target world -> processed centroid T1 world (T1proc); T1_mni(x) = T1proc(A_T1 x)
    R     = read_itk_affine(<pet_mni>/<pid>_PET/pet_to_t1_0GenericAffine.mat)
            T1proc world -> processed centroid PET world (PETproc), ANTs rigid MI (fixed T1proc, moving PETproc)
    C_pet = read_matrix_txt(<pet_processed>/<pid>_bl_PET/affine_to_template_world.txt)
            native PET world -> PETproc world (centroid translation); PETproc(y) = PETnative(inv(C_pet) y)
    M     = inv(C_pet) @ R @ A_T1   target world -> native PET world
    PET_mni(x) = PETnative(M x): ONE linear resampling of the native static PET (meta row.image_path),
    anti-alias smoothing only on native axes finer than 0.95 mm (pipeline rule), mask = T1-MNI SynthSeg > 0,
    p99.5 inside the mask (no lower percentile, as adni_tau_pet). Labels of the PET folders are byte copies
    of the T1-MNI label files, so every run of the experiment uses identical labels.

Subcommands (in this order; slurm/adni_tau_mni.sh STEP=<name> runs each one):

  t1-manifest  preprocessing manifest of the processed centroid T1s (dataset adni_tau_t1_mni, contrast T1w,
               skull_stripped / bias_corrected true, NO labels), --exclude 002_S_4229 (corrupt T1) by default.
  (pipeline)   python -m preprocessing run with preprocessing/config_adni_tau_t1_mni.yaml (ANTs Rigid +
               Affine to MNI152 1 mm, lumir_ants recipe) -> data/processed/adni_tau_t1_mni/<pid>_T1w/.
  t1-finish    per T1-MNI folder: labels_synthseg nearest-neighbour with A_T1 (uint16), labels_train18
               (uint8), .mat convention check (NCC of our linear pull of T1proc vs the pipeline's image inside
               image > 0, must be >= 0.98) -> mni_check.json. Never touches the pipeline's meta.json.
  pet          per patient: ANTs rigid PETproc -> T1proc, one resampling of the native PET with M,
               normalisation, label copies, ANTs QC, qc.json, meta.json (written LAST = done marker)
               -> data/processed/adni_tau_pet_mni/<pid>_PET/.
  pet --check-only
               QC only, for patients the `pet` step already completed: reads the meta.json matrices (checked
               against the .mat / .txt files), recomputes the QC and rewrites qc.json. Never writes image.nii.gz,
               label files, meta.json, .mat files or logs. Reports max |recomputed - stored image|.
  qc           qc_summary.csv + summary.json with flags, PNG overlays (worst / random / named patients) and
               an axial montage of every patient -> <pet_mni>/_qc/.
  selftest     synthetic exactness checks without ANTs (composition, NN labels, ITK .mat round trip, QC check
               on a realistic masked + clipped PETproc).

ANTs QC (qc.json, QC_VERSION 2):
  ants_e2e_ncc      antsApplyTransforms of the native PET (the same array and affine as our input, written to a
                    temporary NIfTI; anti-aliased first if `pet` smoothed it) onto the T1-MNI grid with
                    -t affine_to_template.mat -t pet_to_t1_0GenericAffine.mat -t inv(C_pet) vs our unnormalised
                    resample with M, NCC inside the T1 SynthSeg mask restricted to voxels whose native coordinate
                    lies inside the native field of view. Tests the .mat conventions, the composition and the
                    resampling (identical inputs on both sides). Flag below FLAG_E2E_NCC.
  residual_*_mm     residual ANTs rigid MI of the unmasked composed PET (moving) to the T1-MNI image (fixed),
                    fixed mask = SynthSeg mask dilated by DILATION_VOX, init identity (same grid); displacement
                    over the brain mask. Tests the PET -> T1 registration R itself. Flag mean above FLAG_RESIDUAL_MM.
  rotation_deg      rotation angle of R: informational only (native PET vs T1 head orientation differs up to
                    ~30 deg on ADNI), no flag.
  The QC_VERSION 1 key ants_vs_ours_ncc (ANTs of the masked, clipped PETproc vs our pull of the raw native PET)
  measured intensity content, not geometry, and is no longer written.

    P=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg; D=$P/data/processed
    python scripts/adni_tau_mni.py t1-manifest --t1-processed $D/adni_tau_t1 --out $P/data/manifests/adni_tau_t1_mni.csv
    python -m preprocessing run --config preprocessing/config_adni_tau_t1_mni.yaml \
        --manifest $P/data/manifests/adni_tau_t1_mni.csv --out-root $D --threads 6     (preprocessing/slurm/run_array.sh)
    python -m preprocessing qc-summary --out-root $D --dataset adni_tau_t1_mni \
        --config preprocessing/config_adni_tau_t1_mni.yaml --png flagged
    python scripts/adni_tau_mni.py t1-finish --t1-processed $D/adni_tau_t1 --t1-mni $D/adni_tau_t1_mni
    python scripts/adni_tau_mni.py pet --pet-processed $D/adni_tau_pet --t1-processed $D/adni_tau_t1 \
        --t1-mni $D/adni_tau_t1_mni --out-dir $D/adni_tau_pet_mni --threads 4 [--start 0 --end 51]
    python scripts/adni_tau_mni.py pet --check-only <same arguments as pet>     (QC_VERSION 2 for existing outputs)
    python scripts/adni_tau_mni.py qc --pet-mni $D/adni_tau_pet_mni --t1-mni $D/adni_tau_t1_mni
    python scripts/adni_tau_mni.py selftest
SLURM (basic, Jay submits): REPO=$C STEP=<step> sbatch [--array=0-3%2] slurm/adni_tau_mni.sh.

Python 3.8, numpy 1.21 / scipy 1.4 / nibabel 3.1 (tf10_nv.sif); ANTs 2.4.4 for `pet`.
"""
import argparse
import csv
import datetime as _dt
import glob
import json
import os
import shutil
import sys
import tempfile
import traceback
from collections import OrderedDict
from typing import Callable, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import adni_tau_common as C  # noqa: E402
from preprocessing.intensity import antialias_smooth, normalize_intensity  # noqa: E402
from preprocessing.labels import resample_labels_nearest  # noqa: E402
from preprocessing.luts import LUTS, apply_lut  # noqa: E402
from preprocessing.manifest import ManifestRow, write_manifest  # noqa: E402
from preprocessing.nifti import (load_data, read_matrix_txt, resample_world, save_like, voxel_sizes,  # noqa: E402
                                 write_matrix_txt)

T1_SUFFIX = "_T1w"
PET_SUFFIX = "_PET"
MAT_CHECK_MIN = 0.98
DEFAULT_EXCLUDE = "002_S_4229"
QC_VERSION = 2
DILATION_VOX = 5                 # brain mask dilation for frac_inside and the residual registration's fixed mask
# qc flag thresholds (choice: .agents/tasks/pet-template/qc-fix-report.md)
FLAG_E2E_NCC = 0.999             # identical inputs on both sides: only float32 rounding differs
FLAG_RESIDUAL_MM = 2.0           # mean residual displacement over the brain
FLAG_IMAGE_RECOMPUTE = 1e-5      # check-only: max |recomputed - stored image| (images in [0, 1])
FLAG_TRANS_MM = 15.0
FLAG_FOV_LOST = 0.01
FLAG_MAD_K = 4.0


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _read_json(path: str) -> Dict:
    with open(path) as f:
        return json.load(f)


def _write_json(obj, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _id_list(values) -> List[str]:
    out = []
    for v in values or []:
        out += [x for x in str(v).replace(",", " ").split() if x]
    return out


def _pids(root: str, suffix: str) -> List[str]:
    return sorted(os.path.basename(d)[:-len(suffix)] for d in glob.glob(os.path.join(root, "*" + suffix))
                  if os.path.isdir(d))


def _select(pids: List[str], a) -> List[str]:
    want = set(_id_list(getattr(a, "patients", None)))
    if want:
        pids = [p for p in pids if p in want]
    return pids[a.start:a.end]


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, bool)
    x = np.asarray(a, np.float64)[m]
    y = np.asarray(b, np.float64)[m]
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def _meta_completed(path: str) -> bool:
    try:
        return _read_json(path).get("status") == "completed"
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------ t1-manifest
def cmd_t1_manifest(a) -> int:
    exclude = set(_id_list(a.exclude))
    rows, excluded, skipped = [], [], []
    for d in sorted(glob.glob(os.path.join(a.t1_processed, "*" + T1_SUFFIX))):
        if not os.path.isdir(d):
            continue
        pid = os.path.basename(d)[:-len(T1_SUFFIX)]
        if pid in exclude:
            excluded.append(pid)
            continue
        meta_path = os.path.join(d, "meta.json")
        try:
            meta = _read_json(meta_path)
        except (OSError, ValueError) as e:
            skipped.append((pid, "meta.json unreadable (%s)" % e))
            continue
        if meta.get("status") != "completed":
            skipped.append((pid, "status %s" % meta.get("status")))
            continue
        missing = [f for f in ("image.nii.gz", "labels_synthseg.nii.gz") if not os.path.isfile(os.path.join(d, f))]
        if missing:
            skipped.append((pid, "missing %s" % ", ".join(missing)))
            continue
        subject = (meta.get("row") or {}).get("subject") or pid
        rows.append(ManifestRow(dataset=a.dataset, subject=subject, contrast="T1w",
                                image_path=os.path.abspath(os.path.join(d, "image.nii.gz")),
                                skull_stripped=True, in_template_space=False, bias_corrected=True))
    for pid, why in skipped:
        print("skipped %s: %s" % (pid, why))
    write_manifest(rows, a.out)
    print("%d rows -> %s; %d excluded (%s); %d skipped"
          % (len(rows), a.out, len(excluded), " ".join(excluded) or "-", len(skipped)))
    return 0


# ------------------------------------------------------------------ t1-finish
def finish_t1(pid: str, t1_processed: str, t1_mni: str) -> Dict[str, object]:
    """Labels NN + train18 + .mat check for one patient; returns the mni_check.json record."""
    src = os.path.join(t1_processed, pid + T1_SUFFIX)
    dst = os.path.join(t1_mni, pid + T1_SUFFIX)
    A = C.read_itk_affine(os.path.join(dst, "affine_to_template.mat"))
    mni, mni_img = load_data(os.path.join(dst, "image.nii.gz"), np.float32)
    shape, taff = mni.shape, mni_img.affine
    lab, lab_img = load_data(os.path.join(src, "labels_synthseg.nii.gz"), np.int32)
    labels = resample_labels_nearest(lab, np.linalg.inv(A) @ lab_img.affine, shape, taff)
    save_like(labels, taff, os.path.join(dst, "labels_synthseg.nii.gz"), np.uint16)
    t18 = apply_lut(labels, LUTS["train18"], "uint8")
    save_like(t18, taff, os.path.join(dst, "labels_train18.nii.gz"), np.uint8)
    t1p, t1p_img = load_data(os.path.join(src, "image.nii.gz"), np.float32)
    ours = resample_world(t1p, np.linalg.inv(A) @ t1p_img.affine, shape, taff, order=1)
    inside = mni > 0
    fg = labels > 0
    rec = OrderedDict([
        ("patient", pid), ("created", _now()),
        ("mat_check_ncc", ncc(mni, ours, inside)),
        ("label_voxels_outside_image_frac", float((fg & ~inside).sum() / max(int(fg.sum()), 1))),
        ("n_labels", int(len(np.unique(labels[fg])))),
        ("A", np.asarray(A).tolist()),
        ("note", "A = affine_to_template.mat as RAS point map, MNI/target world -> processed centroid T1 world"),
    ])
    _write_json(rec, os.path.join(dst, "mni_check.json"))
    return rec


def cmd_t1_finish(a) -> int:
    pids = _select(_pids(a.t1_mni, T1_SUFFIX), a)
    bad, done, skipped, failed = [], 0, 0, []
    for pid in pids:
        dst = os.path.join(a.t1_mni, pid + T1_SUFFIX)
        if not _meta_completed(os.path.join(dst, "meta.json")):
            print("%s: pipeline meta.json not completed, skipped" % pid)
            continue
        out = os.path.join(dst, "mni_check.json")
        try:
            if os.path.isfile(out) and not a.overwrite:
                rec = _read_json(out)
                skipped += 1
            else:
                rec = finish_t1(pid, a.t1_processed, a.t1_mni)
                done += 1
                print("%s: mat check NCC %.4f, %d labels" % (pid, rec["mat_check_ncc"], rec["n_labels"]))
        except Exception as e:  # noqa: BLE001 (per-patient failure: report and continue)
            failed.append(pid)
            print("%s: FAILED: %s" % (pid, e), file=sys.stderr)
            continue
        v = rec.get("mat_check_ncc")
        if v is None or not (v >= MAT_CHECK_MIN):
            bad.append((pid, v))
    print("t1-finish: %d written, %d existing kept, %d failed, %d below NCC %.2f"
          % (done, skipped, len(failed), len(bad), MAT_CHECK_MIN))
    for pid, v in bad:
        print("  mat check FAILED %s: NCC %s" % (pid, v))
    return 1 if (bad or failed) else 0


# ------------------------------------------------------------------ pet
def register_rigid(fixed: str, moving: str, prefix: str, threads: int, ants_bin: str,
                   runner: Callable = None) -> np.ndarray:
    """ANTs rigid MI, init 0 (image centres); writes <prefix>0GenericAffine.mat and returns it as the RAS
    point map fixed (T1proc) -> moving (PETproc). runner(argv, log_path, threads) defaults to C.run."""
    runner = runner or C.run
    runner(C.ants_rigid_cmd(ants_bin, fixed, moving, prefix, init=0, threads=threads), prefix + "ants.log", threads)
    return C.read_itk_affine(prefix + "0GenericAffine.mat")


def register_residual(fixed: str, moving: str, mask: str, prefix: str, threads: int, ants_bin: str,
                      runner: Callable = None) -> np.ndarray:
    """Residual ANTs rigid MI with a fixed-image mask. fixed and moving share one grid, so init 0 (image centres)
    is the identity. Returns the RAS point map fixed world -> moving world."""
    runner = runner or C.run
    runner(C.ants_rigid_cmd(ants_bin, fixed, moving, prefix, init=0, threads=threads, fixed_mask=mask),
           prefix + "ants.log", threads)
    return C.read_itk_affine(prefix + "0GenericAffine.mat")


def ants_apply(inp: str, ref: str, transforms, out: str, threads: int, ants_bin: str,
               runner: Callable = None) -> None:
    """antsApplyTransforms -n Linear of inp onto ref (fixed = ref). transforms: one .mat path or a list, passed as
    -t in this order; a reference point x maps to T_last(...(T_first x)) (ANTs 2.4.4 behaviour verified in
    .agents/tasks/pet-template/mni-ncc-investigation.md: -t A_T1 -t R -t inv(C_pet) reproduces M)."""
    runner = runner or C.run
    tool = os.path.join(ants_bin, "antsApplyTransforms") if ants_bin else "antsApplyTransforms"
    ts = [transforms] if isinstance(transforms, str) else list(transforms)
    argv = [tool, "-d", "3", "-i", inp, "-r", ref]
    for t in ts:
        argv += ["-t", t]
    runner(argv + ["-n", "Linear", "-o", out, "--float", "1"], out + ".log", threads)


def pull_map(C_pet: np.ndarray, R: np.ndarray, A_T1: np.ndarray) -> np.ndarray:
    """M: target world -> native PET world."""
    return np.linalg.inv(C_pet) @ R @ A_T1


def resample_native(native: np.ndarray, native_affine: np.ndarray, M: np.ndarray, shape, target_affine):
    """Anti-alias (axes < 0.95 mm) + ONE linear resampling: out(x) = native(M x). Unnormalised.
    Returns (out, sigma_vox, applied)."""
    data, sig, applied = antialias_smooth(native, voxel_sizes(native_affine), 1.0, 0.95)
    out = resample_world(np.asarray(data, np.float32), np.linalg.inv(M) @ native_affine, shape, target_affine,
                         order=1, cval=0.0)
    return out, sig, applied


def _outside_native_fov(idx: np.ndarray, target_affine, M, native_affine, native_shape) -> np.ndarray:
    """Per target voxel index [K, 3]: True if its native voxel coordinate lies outside [0, n-1] on any axis."""
    v2v = np.linalg.inv(native_affine) @ M @ np.asarray(target_affine, float)
    c = idx @ v2v[:3, :3].T + v2v[:3, 3]
    n = np.asarray(native_shape[:3], float)
    return np.any((c < -1e-6) | (c > n - 1 + 1e-6), axis=1)


def fov_lost_fraction(mask: np.ndarray, target_affine, M, native_affine, native_shape) -> float:
    """Fraction of mask voxels whose native voxel coordinate lies outside [0, n-1] on any axis."""
    idx = np.argwhere(np.asarray(mask, bool))
    if not len(idx):
        return 0.0
    return float(_outside_native_fov(idx, target_affine, M, native_affine, native_shape).mean())


def inside_fov_mask(mask: np.ndarray, target_affine, M, native_affine, native_shape) -> np.ndarray:
    """mask restricted to voxels whose native voxel coordinate lies inside the native field of view."""
    m = np.asarray(mask, bool)
    idx = np.argwhere(m)
    out = np.zeros(m.shape, bool)
    if len(idx):
        keep = idx[~_outside_native_fov(idx, target_affine, M, native_affine, native_shape)]
        out[tuple(keep.T)] = True
    return out


def _rotation_deg(R: np.ndarray) -> float:
    c = (np.trace(np.asarray(R, float)[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _pet_patients(a) -> List[str]:
    out = []
    for pid in _pids(a.t1_mni, T1_SUFFIX):
        d = os.path.join(a.t1_mni, pid + T1_SUFFIX)
        if not (os.path.isfile(os.path.join(d, "mni_check.json"))
                and os.path.isfile(os.path.join(d, "labels_synthseg.nii.gz"))
                and os.path.isfile(os.path.join(d, "labels_train18.nii.gz"))):
            continue
        if os.path.isdir(os.path.join(a.pet_processed, "%s_%s%s" % (pid, a.timepoint, PET_SUFFIX))):
            out.append(pid)
    return _select(out, a)


def compose_and_resample(native_path: str, t1m_dir: str, A_T1: np.ndarray, R: np.ndarray,
                         C_pet: np.ndarray) -> Dict[str, object]:
    """Step (c) of `pet` (shared with `pet --check-only`): M, ONE resampling of the native PET onto the T1-MNI
    grid (unnormalised), T1-MNI labels and mask, fov_lost_frac."""
    _, t1m_img = load_data(os.path.join(t1m_dir, "image.nii.gz"), np.float32)
    shape, taff = tuple(int(s) for s in t1m_img.shape[:3]), np.asarray(t1m_img.affine, float)
    native, nimg = load_data(native_path, np.float32)
    if native.ndim != 3:
        raise RuntimeError("native PET is not 3D: shape %s" % (native.shape,))
    naff = np.asarray(nimg.affine, float)
    M = pull_map(C_pet, R, A_T1)
    res, sig, applied = resample_native(native, naff, M, shape, taff)
    labels, _ = load_data(os.path.join(t1m_dir, "labels_synthseg.nii.gz"), np.int32)
    t18, _ = load_data(os.path.join(t1m_dir, "labels_train18.nii.gz"), np.int32)
    mask = labels > 0
    fov_lost = fov_lost_fraction(mask, taff, M, naff, native.shape)
    return {"shape": shape, "taff": taff, "native": native, "naff": naff, "M": M, "res": res, "sig": sig,
            "applied": applied, "t18": t18, "mask": mask, "fov_lost": fov_lost, "A_T1": A_T1, "R": R,
            "C_pet": C_pet, "native_path": native_path, "t1m_dir": t1m_dir}


def pet_qc(pid: str, a, work: str, d: Dict[str, object], y: np.ndarray, stats: Dict[str, float], r_mat: str,
           apply: Callable, residual: Callable, y_stored: Optional[np.ndarray] = None,
           mode: str = "pet") -> Dict[str, object]:
    """qc.json record (QC_VERSION 2, see the module docstring). d = compose_and_resample(...); y, stats = the
    normalised image; r_mat = the PET -> T1 .mat; y_stored = the image on disk (check-only) or None."""
    from scipy import ndimage
    R, A_T1, M, res, mask = d["R"], d["A_T1"], d["M"], d["res"], d["mask"]
    taff, naff, t1m_dir = d["taff"], d["naff"], d["t1m_dir"]
    idx = np.argwhere(mask)
    cen_world = (taff @ np.r_[idx.mean(0), 1.0])[:3]
    cen_t1 = (A_T1 @ np.r_[cen_world, 1.0])[:3]
    sub = idx[::max(1, len(idx) // 20000)]
    pts_mni = (taff @ np.c_[sub, np.ones(len(sub))].T)[:3].T
    pts_t1 = (A_T1 @ np.c_[pts_mni, np.ones(len(sub))].T)[:3].T
    disp = C.displacement_stats(R, pts_t1)
    dil = ndimage.binary_dilation(mask, iterations=DILATION_VOX)
    tot = float(res[dil].sum())
    img = y if y_stored is None else y_stored
    t18 = d["t18"]
    wm = img[t18 == 1]
    ctx = img[t18 == 2]
    e2e_ncc, e2e_vox, resid, Q = None, None, {"mean_mm": None, "max_mm": None}, None
    if not a.no_ants_check:
        # (1) end-to-end ANTs reproduction of our resample: same native array + affine, same three transforms
        src = os.path.join(work, "native_input.nii.gz")
        data = d["native"]
        if d["applied"]:
            data, _, _ = antialias_smooth(d["native"], voxel_sizes(naff), 1.0, 0.95)
        save_like(data, naff, src, np.float32)
        cinv = os.path.join(work, "cinv.mat")
        C.write_itk_affine(np.linalg.inv(d["C_pet"]), cinv)
        out = os.path.join(work, "ants_e2e.nii.gz")
        t1m_image = os.path.join(t1m_dir, "image.nii.gz")
        apply(src, t1m_image, [os.path.join(t1m_dir, "affine_to_template.mat"), r_mat, cinv], out, a.threads,
              a.ants_bin)
        ants_img, _ = load_data(out, np.float32)
        if ants_img.shape != res.shape:
            raise RuntimeError("antsApplyTransforms output shape %s != %s" % (ants_img.shape, res.shape))
        sel = inside_fov_mask(mask, taff, M, naff, d["native"].shape)
        e2e_vox = int(sel.sum())
        e2e_ncc = ncc(ants_img, res, sel) if e2e_vox else float("nan")
        # (2) residual rigid registration of the unmasked composed PET to the T1-MNI image
        mov = os.path.join(work, "pet_composed.nii.gz")
        save_like(res, taff, mov, np.float32)
        fmask = os.path.join(work, "residual_fixed_mask.nii.gz")
        save_like(dil.astype(np.uint8), taff, fmask, np.uint8)
        Q = residual(t1m_image, mov, fmask, os.path.join(work, "residual_"), a.threads, a.ants_bin)
        resid = C.displacement_stats(Q, pts_mni)
    diff = None
    if y_stored is not None:
        if y_stored.shape != y.shape:
            raise RuntimeError("stored image shape %s != %s" % (y_stored.shape, y.shape))
        diff = float(np.abs(np.asarray(y_stored, np.float64) - np.asarray(y, np.float64)).max())
    return OrderedDict([
        ("patient", pid), ("qc_version", QC_VERSION), ("mode", mode), ("created", _now()),
        ("rotation_deg", _rotation_deg(R)),
        ("translation_mm", C.displacement_stats(R, cen_t1[None])["mean_mm"]),
        ("displacement_mask_mean_mm", disp["mean_mm"]), ("displacement_mask_max_mm", disp["max_mm"]),
        ("rigid_deviation", C.rigid_deviation(R)),
        ("frac_inside", float(res[mask].sum()) / tot if tot > 0 else float("nan")),
        ("cortex_wm_ratio", float(ctx.mean() / wm.mean()) if wm.size and ctx.size and wm.mean() > 0
         else float("nan")),
        ("p_hi", stats["p_hi"]), ("frac_clipped_high", stats["frac_clipped_high"]),
        ("fov_lost_frac", d["fov_lost"]),
        ("ants_e2e_ncc", e2e_ncc), ("ants_e2e_voxels", e2e_vox),
        ("residual_mean_mm", resid["mean_mm"]), ("residual_max_mm", resid["max_mm"]),
        ("residual_rotation_deg", None if Q is None else _rotation_deg(Q)),
        ("residual_matrix", None if Q is None else np.asarray(Q).tolist()),
        ("image_recompute_max_abs", diff),
        ("antialias_sigma_vox", np.asarray(d["sig"]).tolist()), ("native_spacing_mm", voxel_sizes(naff).tolist()),
    ])


def process_pet(pid: str, a, register: Callable = None, apply: Callable = None, residual: Callable = None,
                return_arrays: bool = False) -> Dict[str, object]:
    """One patient of the `pet` step (see the module docstring). Writes meta.json LAST."""
    register = register or register_rigid
    apply = apply or ants_apply
    residual = residual or register_residual
    t1p_dir = os.path.join(a.t1_processed, pid + T1_SUFFIX)
    t1m_dir = os.path.join(a.t1_mni, pid + T1_SUFFIX)
    petp_dir = os.path.join(a.pet_processed, "%s_%s%s" % (pid, a.timepoint, PET_SUFFIX))
    out_dir = os.path.join(a.out_dir, pid + PET_SUFFIX)
    os.makedirs(out_dir, exist_ok=True)
    steps = []
    work = tempfile.mkdtemp(prefix="adni_mni_%s_" % pid)
    try:
        # (a) ANTs rigid, fixed T1proc, moving PETproc
        t1p_path = os.path.join(t1p_dir, "image.nii.gz")
        petp_path = os.path.join(petp_dir, "image.nii.gz")
        prefix = os.path.join(work, "pet_to_t1_")
        register(t1p_path, petp_path, prefix, a.threads, a.ants_bin)
        mat = os.path.join(out_dir, "pet_to_t1_0GenericAffine.mat")
        shutil.copyfile(prefix + "0GenericAffine.mat", mat)
        R = C.read_itk_affine(mat)
        dev = C.rigid_deviation(R)
        if not dev < 1e-3:
            raise RuntimeError("PET -> T1 transform is not rigid (deviation %g)" % dev)
        steps.append({"step": "register", "finished": _now(), "fixed": t1p_path, "moving": petp_path})
        # (b) the processed PET must be a plain centroid translation of the native static PET
        pmeta = _read_json(os.path.join(petp_dir, "meta.json"))
        reg = pmeta.get("registration") or {}
        if reg.get("backend") != "centroid" or "perturbation" in reg:
            raise RuntimeError("%s: registration must be the centroid backend without perturbation (got %s%s)"
                               % (petp_dir, reg.get("backend"), ", perturbed" if "perturbation" in reg else ""))
        C_pet = read_matrix_txt(os.path.join(petp_dir, "affine_to_template_world.txt"))
        native_path = (pmeta.get("row") or {}).get("image_path")
        if not native_path or not os.path.isfile(native_path):
            raise RuntimeError("native static PET not found: %s" % native_path)
        # (c) compose and resample once
        A_T1 = C.read_itk_affine(os.path.join(t1m_dir, "affine_to_template.mat"))
        d = compose_and_resample(native_path, t1m_dir, A_T1, R, C_pet)
        M, res, mask, taff = d["M"], d["res"], d["mask"], d["taff"]
        steps.append({"step": "resample", "finished": _now(), "antialias_sigma_vox": np.asarray(d["sig"]).tolist(),
                      "antialias_applied": bool(d["applied"]), "interp": "linear"})
        # (d) normalise inside the T1 SynthSeg mask, write image + label copies
        y, stats = normalize_intensity(res, mask, 99.5, None)
        save_like(y, taff, os.path.join(out_dir, "image.nii.gz"), np.float32)
        for name in ("labels_synthseg.nii.gz", "labels_train18.nii.gz"):
            shutil.copyfile(os.path.join(t1m_dir, name), os.path.join(out_dir, name))
        steps.append({"step": "normalize", "finished": _now(), "stats": stats})
        # (e) ANTs QC (end-to-end reproduction + residual registration) and (f) qc.json
        qc = pet_qc(pid, a, work, d, y, stats, mat, apply, residual)
        if not a.no_ants_check:
            steps.append({"step": "ants_check", "finished": _now(), "qc_version": QC_VERSION,
                          "ants_e2e_ncc": qc["ants_e2e_ncc"], "residual_mean_mm": qc["residual_mean_mm"]})
        _write_json(qc, os.path.join(out_dir, "qc.json"))
        # (g) meta.json LAST (done marker)
        meta = OrderedDict([
            ("row", OrderedDict([("dataset", "adni_tau_pet_mni"), ("subject", pid), ("contrast", "PET"),
                                 ("image_path", native_path)])),
            ("status", "completed"), ("created", _now()),
            ("sources", OrderedDict([("t1_processed", t1p_dir), ("t1_mni", t1m_dir), ("pet_processed", petp_dir),
                                     ("native_pet", native_path)])),
            ("matrices", OrderedDict([
                ("A_T1", A_T1.tolist()), ("R", R.tolist()), ("C_pet", C_pet.tolist()), ("M", M.tolist()),
                ("note", "RAS point maps: A_T1 target -> T1proc, R T1proc -> PETproc, C_pet native -> PETproc, "
                         "M = inv(C_pet) R A_T1 target -> native PET")])),
            ("steps", steps),
        ])
        _write_json(meta, os.path.join(out_dir, "meta.json"))
        rec = {"qc": qc, "meta": meta}
        if return_arrays:
            rec.update(res=res, mask=mask, M=M, shape=d["shape"], target_affine=taff)
        return rec
    finally:
        logs = sorted(glob.glob(os.path.join(work, "*.log")))
        if logs:                                   # keep the ANTs logs (also of failed patients)
            os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
            for lg in logs:
                shutil.copyfile(lg, os.path.join(out_dir, "logs", os.path.basename(lg)))
        shutil.rmtree(work, ignore_errors=True)


def _same(name: str, want, got, where: str) -> None:
    err = float(np.abs(np.asarray(want, float) - np.asarray(got, float)).max())
    if not err <= 1e-9:
        raise RuntimeError("%s: %s differs from meta.json (max |diff| %g); rerun `pet --overwrite` for this patient"
                           % (where, name, err))


def check_pet(pid: str, a, apply: Callable = None, residual: Callable = None) -> Dict[str, object]:
    """`pet --check-only` for one completed patient: recompute the QC from the meta.json matrices (verified against
    the files) and rewrite qc.json. Writes nothing else into the output folder (ANTs files stay in a temporary
    folder; their logs are printed to stderr on failure)."""
    apply = apply or ants_apply
    residual = residual or register_residual
    t1m_dir = os.path.join(a.t1_mni, pid + T1_SUFFIX)
    petp_dir = os.path.join(a.pet_processed, "%s_%s%s" % (pid, a.timepoint, PET_SUFFIX))
    out_dir = os.path.join(a.out_dir, pid + PET_SUFFIX)
    meta = _read_json(os.path.join(out_dir, "meta.json"))
    if meta.get("status") != "completed":
        raise RuntimeError("meta.json status %s" % meta.get("status"))
    mats = meta.get("matrices") or {}
    A_T1, R, C_pet, M = (np.asarray(mats[k], float) for k in ("A_T1", "R", "C_pet", "M"))
    r_mat = os.path.join(out_dir, "pet_to_t1_0GenericAffine.mat")
    _same("R", R, C.read_itk_affine(r_mat), r_mat)
    a_mat = os.path.join(t1m_dir, "affine_to_template.mat")
    _same("A_T1", A_T1, C.read_itk_affine(a_mat), a_mat)
    c_txt = os.path.join(petp_dir, "affine_to_template_world.txt")
    _same("C_pet", C_pet, read_matrix_txt(c_txt), c_txt)
    _same("M", M, pull_map(C_pet, R, A_T1), "meta.json")
    native_path = (meta.get("sources") or {}).get("native_pet") or (meta.get("row") or {}).get("image_path")
    if not native_path or not os.path.isfile(native_path):
        raise RuntimeError("native static PET not found: %s" % native_path)
    work = tempfile.mkdtemp(prefix="adni_mni_check_%s_" % pid)
    try:
        d = compose_and_resample(native_path, t1m_dir, A_T1, R, C_pet)
        y, stats = normalize_intensity(d["res"], d["mask"], 99.5, None)
        y_stored, _ = load_data(os.path.join(out_dir, "image.nii.gz"), np.float32)
        qc = pet_qc(pid, a, work, d, y, stats, r_mat, apply, residual, y_stored=y_stored, mode="check-only")
        _write_json(qc, os.path.join(out_dir, "qc.json"))
        return qc
    except Exception:
        for lg in sorted(glob.glob(os.path.join(work, "*.log"))):
            with open(lg) as f:
                tail = f.read().splitlines()[-20:]
            print("--- %s (last %d lines)\n%s" % (os.path.basename(lg), len(tail), "\n".join(tail)), file=sys.stderr)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _qc_version(path: str):
    try:
        return _read_json(path).get("qc_version")
    except (OSError, ValueError):
        return None


def cmd_pet_check(a) -> int:
    pids = _pet_patients(a)
    done, kept, missing, failed = 0, 0, [], []
    for pid in pids:
        out_dir = os.path.join(a.out_dir, pid + PET_SUFFIX)
        if not _meta_completed(os.path.join(out_dir, "meta.json")):
            missing.append(pid)
            print("%s: no completed pet output, skipped" % pid)
            continue
        if not a.overwrite and _qc_version(os.path.join(out_dir, "qc.json")) == QC_VERSION:
            kept += 1
            continue
        try:
            q = check_pet(pid, a)
            done += 1
            print("%s: e2e NCC %.6f (%d voxels), residual mean %.3f / max %.3f mm, rot %.2f deg, "
                  "image recompute max |diff| %.3g"
                  % (pid, q["ants_e2e_ncc"], q["ants_e2e_voxels"], q["residual_mean_mm"], q["residual_max_mm"],
                     q["rotation_deg"], q["image_recompute_max_abs"]))
        except Exception as e:  # noqa: BLE001 (per-patient failure: log and continue; qc.json left unchanged)
            failed.append(pid)
            print("%s: FAILED: %s" % (pid, e), file=sys.stderr)
            traceback.print_exc()
    print("pet --check-only: %d patients selected, %d rechecked, %d already qc_version %d kept, "
          "%d without completed output, %d failed%s"
          % (len(pids), done, kept, QC_VERSION, len(missing), len(failed),
             (" (%s)" % " ".join(failed)) if failed else ""))
    return 1 if failed else 0


def cmd_pet(a) -> int:
    if a.ants_bin is None:
        a.ants_bin = C.default_ants_bin()
    if a.check_only:
        if a.no_ants_check:
            print("--check-only needs the ANTs QC; drop --no-ants-check", file=sys.stderr)
            return 2
        return cmd_pet_check(a)
    pids = _pet_patients(a)
    done, skipped, failed = 0, 0, []
    for pid in pids:
        out_dir = os.path.join(a.out_dir, pid + PET_SUFFIX)
        if _meta_completed(os.path.join(out_dir, "meta.json")) and not a.overwrite:
            skipped += 1
            continue
        try:
            rec = process_pet(pid, a)
            q = rec["qc"]
            done += 1
            print("%s: rot %.2f deg, trans %.2f mm, frac_inside %.4f, e2e NCC %s, residual mean %s mm, "
                  "fov_lost %.4f" % (pid, q["rotation_deg"], q["translation_mm"], q["frac_inside"],
                                     q["ants_e2e_ncc"], q["residual_mean_mm"], q["fov_lost_frac"]))
        except Exception as e:  # noqa: BLE001 (per-patient failure: log, mark, continue)
            failed.append(pid)
            print("%s: FAILED: %s" % (pid, e), file=sys.stderr)
            traceback.print_exc()
            try:
                os.makedirs(out_dir, exist_ok=True)
                _write_json({"status": "failed", "error": "%s: %s" % (type(e).__name__, e), "created": _now()},
                            os.path.join(out_dir, "meta.json"))
            except OSError:
                pass
    print("pet: %d patients selected, %d done, %d already completed, %d failed%s"
          % (len(pids), done, skipped, len(failed), (" (%s)" % " ".join(failed)) if failed else ""))
    return 1 if failed else 0


# ------------------------------------------------------------------ qc
QC_COLUMNS = ["patient", "flags", "qc_version", "rotation_deg", "translation_mm", "frac_inside", "cortex_wm_ratio",
              "p_hi", "fov_lost_frac", "ants_e2e_ncc", "residual_mean_mm", "residual_max_mm", "residual_rotation_deg",
              "image_recompute_max_abs", "mat_check_ncc"]
QC_STAT_KEYS = ["rotation_deg", "translation_mm", "frac_inside", "cortex_wm_ratio", "fov_lost_frac", "ants_e2e_ncc",
                "residual_mean_mm", "residual_max_mm", "residual_rotation_deg", "image_recompute_max_abs",
                "mat_check_ncc"]


def qc_flags(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Adds row['flags'] (list of names); returns the thresholds used."""
    fi = np.array([float(r["frac_inside"]) for r in rows if r.get("frac_inside") is not None
                   and np.isfinite(float(r["frac_inside"]))], float)
    med = float(np.median(fi)) if fi.size else float("nan")
    mad = float(np.median(np.abs(fi - med))) if fi.size else float("nan")
    lo = med - FLAG_MAD_K * mad

    def val(r, k):
        v = r.get(k)
        return None if v is None else float(v)

    for r in rows:
        f = []
        if r.get("qc_version") != QC_VERSION:     # old qc.json: rerun `pet --check-only`
            f.append("qc_version")
        v = val(r, "ants_e2e_ncc")
        if v is not None and not v >= FLAG_E2E_NCC:
            f.append("ants_e2e_ncc")
        v = val(r, "residual_mean_mm")
        if v is not None and not v <= FLAG_RESIDUAL_MM:
            f.append("residual_mean_mm")
        v = val(r, "image_recompute_max_abs")
        if v is not None and not v <= FLAG_IMAGE_RECOMPUTE:
            f.append("image_recompute")
        v = val(r, "frac_inside")
        if v is None or not np.isfinite(v) or (np.isfinite(lo) and v < lo):
            f.append("frac_inside")
        if (val(r, "translation_mm") or 0.0) > FLAG_TRANS_MM:
            f.append("translation_mm")
        if (val(r, "fov_lost_frac") or 0.0) > FLAG_FOV_LOST:
            f.append("fov_lost_frac")
        v = val(r, "mat_check_ncc")
        if v is not None and not v >= MAT_CHECK_MIN:
            f.append("mat_check_ncc")
        r["flags"] = f
    return {"qc_version": QC_VERSION, "ants_e2e_ncc_min": FLAG_E2E_NCC, "residual_mean_mm_max": FLAG_RESIDUAL_MM,
            "image_recompute_max_abs_max": FLAG_IMAGE_RECOMPUTE, "frac_inside_median": med, "frac_inside_mad": mad,
            "frac_inside_min": lo, "rotation_deg": "informational (no flag)", "translation_mm_max": FLAG_TRANS_MM,
            "fov_lost_frac_max": FLAG_FOV_LOST, "mat_check_ncc_min": MAT_CHECK_MIN}


def _slices(vol: np.ndarray, c) -> List[np.ndarray]:
    i, j, k = (int(round(x)) for x in c)
    return [np.rot90(vol[i, :, :]), np.rot90(vol[:, j, :]), np.rot90(vol[:, :, k])]


def render_patient_png(pet_dir: str, out_png: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, _ = load_data(os.path.join(pet_dir, "image.nii.gz"), np.float32)
    t18, _ = load_data(os.path.join(pet_dir, "labels_train18.nii.gz"), np.int32)
    c = np.argwhere(t18 > 0).mean(0)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, img, wm, ven in zip(axes, _slices(y, c), _slices((t18 == 1).astype(float), c),
                                _slices((t18 == 3).astype(float), c)):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if wm.any() and wm.min() < 1:
            ax.contour(wm, levels=[0.5], colors="r", linewidths=0.6)
        if ven.any() and ven.min() < 1:
            ax.contour(ven, levels=[0.5], colors="c", linewidths=0.6)
        ax.axis("off")
    fig.suptitle(title + "  (red: WM / cortex boundary, cyan: ventricles)", fontsize=9)
    fig.savefig(out_png, dpi=100, bbox_inches="tight")
    plt.close(fig)


def render_montage(pet_mni: str, rows: List[Dict[str, object]], out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    ncol = max(1, min(15, n))
    nrow = int(np.ceil(n / float(ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.4 * ncol, 1.7 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows):
        d = os.path.join(pet_mni, str(r["patient"]) + PET_SUFFIX)
        y, _ = load_data(os.path.join(d, "image.nii.gz"), np.float32)
        t18, _ = load_data(os.path.join(d, "labels_train18.nii.gz"), np.int32)
        k = int(round(np.argwhere(t18 > 0)[:, 2].mean()))
        ax.imshow(np.rot90(y[:, :, k]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ctx = np.rot90((t18[:, :, k] == 2).astype(float))
        if ctx.any() and ctx.min() < 1:
            ax.contour(ctx, levels=[0.5], colors="r", linewidths=0.3)
        ax.set_title(str(r["patient"]), fontsize=5, color="red" if r["flags"] else "black")
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def cmd_qc(a) -> int:
    out = a.out or os.path.join(a.pet_mni, "_qc")
    os.makedirs(out, exist_ok=True)
    rows = []
    for pid in _pids(a.pet_mni, PET_SUFFIX):
        p = os.path.join(a.pet_mni, pid + PET_SUFFIX, "qc.json")
        if not os.path.isfile(p):
            continue
        q = _read_json(p)
        r = OrderedDict((k, q.get(k)) for k in QC_COLUMNS if k not in ("patient", "flags", "mat_check_ncc"))
        r["patient"] = pid
        r["mat_check_ncc"] = None
        if a.t1_mni:
            m = os.path.join(a.t1_mni, pid + T1_SUFFIX, "mni_check.json")
            if os.path.isfile(m):
                r["mat_check_ncc"] = _read_json(m).get("mat_check_ncc")
        rows.append(r)
    thr = qc_flags(rows)
    with open(os.path.join(out, "qc_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(QC_COLUMNS)
        for r in rows:
            w.writerow([";".join(r["flags"]) if k == "flags" else ("" if r.get(k) is None else r.get(k))
                        for k in QC_COLUMNS])
    flagged = [r for r in rows if r["flags"]]
    summary = OrderedDict([("n_patients", len(rows)), ("n_flagged", len(flagged)), ("thresholds", thr),
                           ("flagged", OrderedDict((str(r["patient"]), r["flags"]) for r in flagged))])
    for k in QC_STAT_KEYS:
        v = np.array([float(r[k]) for r in rows if r.get(k) is not None], float)
        v = v[np.isfinite(v)]
        if v.size:
            summary[k] = {"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()),
                          "max": float(v.max()), "n": int(v.size)}
    pngs = []
    if rows and not a.no_png:
        order = sorted(rows, key=lambda r: (float(r["frac_inside"]) if r.get("frac_inside") is not None
                                            and np.isfinite(float(r["frac_inside"])) else -np.inf))
        pick = [str(r["patient"]) for r in order[:a.n_worst]]
        rest = [str(r["patient"]) for r in rows if str(r["patient"]) not in pick]
        rng = np.random.RandomState(a.seed)
        if rest and a.n_random > 0:
            pick += [rest[i] for i in sorted(rng.choice(len(rest), min(a.n_random, len(rest)), replace=False))]
        known = {str(r["patient"]): r for r in rows}
        pick += [p for p in _id_list(a.patients) if p in known and p not in pick]
        for pid in pick:
            r = known[pid]
            png = os.path.join(out, "%s.png" % pid)
            fi = r.get("frac_inside")
            render_patient_png(os.path.join(a.pet_mni, pid + PET_SUFFIX), png,
                               "%s  frac_inside %s  flags %s" % (pid, "-" if fi is None else "%.4f" % float(fi),
                                                                 ",".join(r["flags"]) or "-"))
            pngs.append(os.path.basename(png))
        render_montage(a.pet_mni, rows, os.path.join(out, "montage_axial.png"))
        pngs.append("montage_axial.png")
    summary["pngs"] = pngs
    _write_json(summary, os.path.join(out, "summary.json"))
    print("qc: %d patients, %d flagged -> %s" % (len(rows), len(flagged), out))
    for r in flagged:
        print("  FLAG %s: %s" % (r["patient"], ", ".join(r["flags"])))
    return 0


# ------------------------------------------------------------------ selftest
HOT_MM = 12.5            # synthetic native PET: hot signal beyond this distance (mm) from the brain centre
LEGACY_FLAG_NCC = 0.95   # flag threshold of the QC_VERSION 1 check (selftest / tests only)


def _rot(axis: int, deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    i, j = [k for k in range(3) if k != axis]
    m = np.eye(4)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def _trans(t) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = t
    return m


def _grid_affine(shape, spacing, rot=None) -> np.ndarray:
    aff = np.diag([spacing, spacing, spacing, 1.0])
    aff[:3, 3] = -spacing * (np.asarray(shape, float) - 1) / 2.0
    return aff if rot is None else rot @ aff


def _world(shape, aff) -> np.ndarray:
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
    return (idx @ np.asarray(aff, float)[:3, :3].T + aff[:3, 3]).reshape(tuple(shape) + (3,))


def fake_register(R: np.ndarray) -> Callable:
    """register(...) stand-in: writes R as <prefix>0GenericAffine.mat (for tests / selftest)."""
    def register(fixed, moving, prefix, threads, ants_bin):
        C.write_itk_affine(R, prefix + "0GenericAffine.mat")
        return C.read_itk_affine(prefix + "0GenericAffine.mat")
    return register


def fake_residual(Q: Optional[np.ndarray] = None) -> Callable:
    """register_residual(...) stand-in: writes Q (default identity) and returns it (for tests / selftest)."""
    def residual(fixed, moving, mask, prefix, threads, ants_bin):
        C.write_itk_affine(np.eye(4) if Q is None else Q, prefix + "0GenericAffine.mat")
        return C.read_itk_affine(prefix + "0GenericAffine.mat")
    return residual


def compose_transforms(transforms) -> np.ndarray:
    """Point map of an antsApplyTransforms -t list (see ants_apply): T_last @ ... @ T_first."""
    T = np.eye(4)
    for t in ([transforms] if isinstance(transforms, str) else transforms):
        T = C.read_itk_affine(t) @ T
    return T


def fake_apply(inp, ref, transforms, out, threads, ants_bin) -> None:
    """antsApplyTransforms stand-in (linear): out(x) = inp(T x), T = fixed(ref) -> moving(inp) composed as in
    ants_apply."""
    T = compose_transforms(transforms)
    d, img = load_data(inp, np.float32)
    _, rimg = load_data(ref, np.float32)
    save_like(resample_world(d, np.linalg.inv(T) @ img.affine, rimg.shape[:3], rimg.affine, 1), rimg.affine,
              out, np.float32)


def build_synthetic(root: str, pid: str = "001_S_0001", shift_vox=(2, -1, 3),
                    native_shape=(20, 20, 18)) -> Dict[str, object]:
    """Tiny synthetic layout: processed T1 + labels, T1-MNI pipeline output (meta, .mat, image), native PET =
    linear intensity field g.p + b plus hot extracerebral signal (> HOT_MM from the brain centre, far enough that
    every interpolation inside the brain mask only sees the linear field), and PETproc built like the
    adni_tau_pet pipeline: native x PET brain mask (a box that misses the outer brain rim, like a PET
    SynthStrip mask vs the T1 mask), linear resampling with the centroid translation C_pet onto a 1 mm grid,
    p99.5 normalisation, clip to [0, 1], zero outside the resampled mask. Returns the known matrices and the
    field."""
    t1p_root, t1m_root, petp_root = (os.path.join(root, n) for n in ("t1", "t1_mni", "pet"))
    tshape = (14, 16, 12)
    taff = _grid_affine(tshape, 1.0)
    # processed T1 on a 1 mm grid; A_T1 = integer voxel translation (labels must shift exactly)
    pshape = (18, 20, 16)
    paff = _grid_affine(pshape, 1.0)
    A_T1 = _trans(np.asarray(shift_vox, float))
    lab = np.zeros(pshape, np.int32)
    lab[4:14, 4:16, 3:13] = 2          # WM
    lab[6:12, 7:13, 5:11] = 3          # cortex
    lab[8:10, 9:11, 7:9] = 4           # ventricle
    lab[4:6, 4:8, 3:6] = 1017          # a DK parcel (train18 cortex)
    rng = np.random.RandomState(0)
    t1 = (lab > 0) * (0.5 + 0.1 * lab.clip(0, 4)) + 0.05 * rng.rand(*pshape)
    t1 = t1.astype(np.float32)
    d = os.path.join(t1p_root, pid + T1_SUFFIX)
    os.makedirs(d)
    save_like(t1, paff, os.path.join(d, "image.nii.gz"), np.float32)
    save_like(lab, paff, os.path.join(d, "labels_synthseg.nii.gz"), np.uint16)
    _write_json({"status": "completed", "row": {"subject": pid}}, os.path.join(d, "meta.json"))
    # T1-MNI pipeline output: image = pull of T1proc with A_T1
    m = os.path.join(t1m_root, pid + T1_SUFFIX)
    os.makedirs(m)
    C.write_itk_affine(A_T1, os.path.join(m, "affine_to_template.mat"))
    mni = resample_world(t1, np.linalg.inv(A_T1) @ paff, tshape, taff, 1)
    save_like(mni, taff, os.path.join(m, "image.nii.gz"), np.float32)
    _write_json({"status": "completed", "row": {"subject": pid}}, os.path.join(m, "meta.json"))
    # native PET: oblique 2 mm grid, linear field f(p) = g.p + b, hot signal far outside the brain
    nshape = tuple(int(n) for n in native_shape)
    naff = _grid_affine(nshape, 2.0, _rot(2, 10.0) @ _rot(0, 6.0))
    g, b = np.array([0.03, -0.02, 0.015]), 2.0
    C_pet = _trans([1.5, -0.7, 0.9])
    R = _trans([0.8, -1.1, 0.4]) @ _rot(1, 4.0)
    brain_t1 = (paff @ np.r_[np.argwhere(lab > 0).mean(0), 1.0])
    brain_n = (np.linalg.inv(C_pet) @ R @ brain_t1)[:3]          # brain centre in native world
    pn = _world(nshape, naff)
    native = pn @ g + b
    dist = np.linalg.norm(pn - brain_n, axis=-1)
    native[dist > HOT_MM] += 5.0
    native = native.astype(np.float32)
    ndir = os.path.join(root, "static", pid)
    os.makedirs(ndir)
    native_path = os.path.join(ndir, "pet_bl.nii.gz")
    save_like(native, naff, native_path, np.float32)
    # PETproc like preprocessing/pipeline.py (step_strip, _centroid_apply, normalize_intensity)
    pet_mask = (np.abs(pn - brain_n).max(-1) <= 4.5).astype(np.float32)
    stripped = native * pet_mask
    gshape = (24, 24, 22)
    gaff = _grid_affine(gshape, 1.0)
    moved_aff = C_pet @ naff
    petp = resample_world(stripped, moved_aff, gshape, gaff, order=1)
    pmask = resample_labels_nearest(pet_mask, moved_aff, gshape, gaff) > 0
    petp, _ = normalize_intensity(petp, pmask, 99.5, None)
    pp = os.path.join(petp_root, "%s_bl%s" % (pid, PET_SUFFIX))
    os.makedirs(pp)
    save_like(petp, gaff, os.path.join(pp, "image.nii.gz"), np.float32)
    write_matrix_txt(C_pet, os.path.join(pp, "affine_to_template_world.txt"))
    _write_json({"status": "completed", "row": {"subject": pid + "_bl", "image_path": native_path},
                 "registration": {"backend": "centroid", "transform": "translation"}}, os.path.join(pp, "meta.json"))
    return {"t1_processed": t1p_root, "t1_mni": t1m_root, "pet_processed": petp_root, "pid": pid,
            "A_T1": A_T1, "R": R, "C_pet": C_pet, "g": g, "b": b, "labels": lab, "shift": shift_vox,
            "native_path": native_path}


def legacy_check_ncc(pid: str, a, apply: Callable = None) -> float:
    """The QC_VERSION 1 check (e), kept only so the selftest / tests can show that it fails on a realistic PETproc:
    antsApplyTransforms of the masked, clipped PETproc onto T1proc vs our pull of the RAW native PET, NCC inside
    T1proc > 0. It measures intensity content (masks, clipping), and uses the same R on both sides."""
    apply = apply or ants_apply
    t1p_path = os.path.join(a.t1_processed, pid + T1_SUFFIX, "image.nii.gz")
    petp_dir = os.path.join(a.pet_processed, "%s_%s%s" % (pid, a.timepoint, PET_SUFFIX))
    out_dir = os.path.join(a.out_dir, pid + PET_SUFFIX)
    mat = os.path.join(out_dir, "pet_to_t1_0GenericAffine.mat")
    R = C.read_itk_affine(mat)
    C_pet = read_matrix_txt(os.path.join(petp_dir, "affine_to_template_world.txt"))
    native, nimg = load_data(_read_json(os.path.join(petp_dir, "meta.json"))["row"]["image_path"], np.float32)
    t1p, t1p_img = load_data(t1p_path, np.float32)
    work = tempfile.mkdtemp(prefix="adni_mni_legacy_")
    try:
        tmp = os.path.join(work, "ants_check.nii.gz")
        apply(os.path.join(petp_dir, "image.nii.gz"), t1p_path, mat, tmp, 1, "")
        ants_img, _ = load_data(tmp, np.float32)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    ours = resample_world(native, np.linalg.inv(np.linalg.inv(C_pet) @ R) @ np.asarray(nimg.affine, float),
                          t1p.shape, t1p_img.affine, order=1)
    return ncc(ants_img, ours, t1p > 0)


def pet_args(t1_processed, t1_mni, pet_processed, out_dir, **kw) -> argparse.Namespace:
    a = build_parser().parse_args(["pet", "--pet-processed", pet_processed, "--t1-processed", t1_processed,
                                   "--t1-mni", t1_mni, "--out-dir", out_dir, "--ants-bin", ""])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def check_composition(tmp: str) -> float:
    """(i) max |out - f(M x)| inside the mask before normalisation."""
    s = build_synthetic(tmp)
    finish_t1(s["pid"], s["t1_processed"], s["t1_mni"])
    a = pet_args(s["t1_processed"], s["t1_mni"], s["pet_processed"], os.path.join(tmp, "pet_mni"))
    rec = process_pet(s["pid"], a, register=fake_register(s["R"]), apply=fake_apply, residual=fake_residual(),
                      return_arrays=True)
    M = pull_map(s["C_pet"], s["R"], s["A_T1"])
    if not np.allclose(M, rec["M"], atol=1e-9):
        return float("inf")
    x = _world(rec["shape"], rec["target_affine"])
    p = x @ M[:3, :3].T + M[:3, 3]
    want = p @ s["g"] + s["b"]
    mask = rec["mask"]
    return float(np.abs(rec["res"][mask] - want[mask]).max())


def check_labels_shift(tmp: str) -> bool:
    """(ii) t1-finish labels for an integer-translation A are an exact shift."""
    s = build_synthetic(tmp)
    finish_t1(s["pid"], s["t1_processed"], s["t1_mni"])
    out, img = load_data(os.path.join(s["t1_mni"], s["pid"] + T1_SUFFIX, "labels_synthseg.nii.gz"), np.int32)
    lab = s["labels"]
    # target voxel v (world x = taff v) <- processed voxel of world x + shift; both grids 1 mm, centred
    tshape, pshape = out.shape, lab.shape
    off = (np.asarray(pshape) - np.asarray(tshape)) // 2 + np.asarray(s["shift"])
    want = np.zeros(tshape, np.int32)
    sl_t, sl_p = [], []
    for ax in range(3):
        lo = max(0, -off[ax])
        hi = min(tshape[ax], pshape[ax] - off[ax])
        sl_t.append(slice(lo, hi))
        sl_p.append(slice(lo + off[ax], hi + off[ax]))
    want[tuple(sl_t)] = lab[tuple(sl_p)]
    return bool(np.array_equal(out, want)) and img.get_data_dtype() == np.uint16


def check_qc_realistic(tmp: str):
    """(iv) on the realistic synthetic PETproc: (new end-to-end NCC, legacy check NCC)."""
    s = build_synthetic(tmp)
    finish_t1(s["pid"], s["t1_processed"], s["t1_mni"])
    a = pet_args(s["t1_processed"], s["t1_mni"], s["pet_processed"], os.path.join(tmp, "pet_mni"))
    rec = process_pet(s["pid"], a, register=fake_register(s["R"]), apply=fake_apply, residual=fake_residual())
    return rec["qc"]["ants_e2e_ncc"], legacy_check_ncc(s["pid"], a, apply=fake_apply)


def check_itk_roundtrip(tmp: str) -> float:
    """(iii) read_itk_affine(write_itk_affine(X)) == X."""
    X = _trans([3.0, -2.0, 7.5]) @ _rot(0, 12.0) @ _rot(2, -7.0)
    X[:3, :3] = X[:3, :3] @ np.array([[1.05, 0.02, 0.0], [0.0, 0.97, 0.01], [0.03, 0.0, 1.02]])
    p = os.path.join(tmp, "x.mat")
    C.write_itk_affine(X, p)
    return float(np.abs(C.read_itk_affine(p) - X).max())


def cmd_selftest(a) -> int:
    ok = True
    tmp = tempfile.mkdtemp(prefix="adni_mni_selftest_")
    try:
        err = check_composition(os.path.join(tmp, "i"))
        good = err < 1e-4
        ok &= good
        print("%s (i) composition: max |out - f(M x)| = %.3g (< 1e-4)" % ("PASS" if good else "FAIL", err))
        good = check_labels_shift(os.path.join(tmp, "ii"))
        ok &= good
        print("%s (ii) t1-finish labels: exact integer shift" % ("PASS" if good else "FAIL"))
        os.makedirs(os.path.join(tmp, "iii"))
        err = check_itk_roundtrip(os.path.join(tmp, "iii"))
        good = err < 1e-9
        ok &= good
        print("%s (iii) ITK .mat round trip: max error %.3g" % ("PASS" if good else "FAIL", err))
        new, old = check_qc_realistic(os.path.join(tmp, "iv"))
        good = new >= FLAG_E2E_NCC and old < LEGACY_FLAG_NCC
        ok &= good
        print("%s (iv) QC on masked + clipped PETproc: end-to-end NCC %.6f (>= %g), legacy check NCC %.3f (< %g)"
              % ("PASS" if good else "FAIL", new, FLAG_E2E_NCC, old, LEGACY_FLAG_NCC))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ------------------------------------------------------------------ CLI
def _chunk(s) -> None:
    s.add_argument("--start", type=int, default=None, help="first patient of the sorted list (inclusive)")
    s.add_argument("--end", type=int, default=None, help="last patient of the sorted list (exclusive)")
    s.add_argument("--patients", nargs="*", default=None, help="patient ids (space or comma list)")
    s.add_argument("--overwrite", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("t1-manifest", help="manifest of the processed centroid T1s")
    s.add_argument("--t1-processed", required=True, help="data/processed/adni_tau_t1")
    s.add_argument("--out", required=True, help="manifest CSV")
    s.add_argument("--dataset", default="adni_tau_t1_mni")
    s.add_argument("--exclude", nargs="*", default=[DEFAULT_EXCLUDE],
                   help="patient ids to leave out (space or comma list; default %s)" % DEFAULT_EXCLUDE)
    s.set_defaults(func=cmd_t1_manifest)
    s = sub.add_parser("t1-finish", help="labels NN + train18 + .mat check in the T1-MNI folders")
    s.add_argument("--t1-processed", required=True)
    s.add_argument("--t1-mni", required=True, help="data/processed/adni_tau_t1_mni")
    _chunk(s)
    s.set_defaults(func=cmd_t1_finish)
    s = sub.add_parser("pet", help="PET rigid to T1 + one resampling to the MNI grid")
    s.add_argument("--pet-processed", required=True, help="data/processed/adni_tau_pet")
    s.add_argument("--t1-processed", required=True)
    s.add_argument("--t1-mni", required=True)
    s.add_argument("--out-dir", required=True, help="data/processed/adni_tau_pet_mni")
    s.add_argument("--timepoint", default="bl")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--ants-bin", default=None, help="ANTs bin folder (default: Martinos ANTs 2.4.4 or $ANTS_BIN)")
    s.add_argument("--no-ants-check", action="store_true",
                   help="skip the ANTs QC (end-to-end check and residual registration; their qc.json values are null)")
    s.add_argument("--check-only", action="store_true",
                   help="QC only for completed patients: recompute qc.json from the meta.json matrices, write nothing "
                        "else; patients whose qc.json already has qc_version %d are kept unless --overwrite"
                        % QC_VERSION)
    _chunk(s)
    s.set_defaults(func=cmd_pet)
    s = sub.add_parser("qc", help="QC table, flags and PNG overlays of the PET-MNI folders")
    s.add_argument("--pet-mni", required=True)
    s.add_argument("--t1-mni", default=None, help="T1-MNI folder (adds mat_check_ncc)")
    s.add_argument("--out", default=None, help="default <pet-mni>/_qc")
    s.add_argument("--n-worst", type=int, default=6)
    s.add_argument("--n-random", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--patients", nargs="*", default=None, help="extra patients to render")
    s.add_argument("--no-png", action="store_true", help="tables only")
    s.set_defaults(func=cmd_qc)
    s = sub.add_parser("selftest", help="synthetic exactness checks (no ANTs)")
    s.set_defaults(func=cmd_selftest)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
