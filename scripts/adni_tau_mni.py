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
               normalisation, label copies, ANTs-vs-ours check, qc.json, meta.json (written LAST = done marker)
               -> data/processed/adni_tau_pet_mni/<pid>_PET/.
  qc           qc_summary.csv + summary.json with flags, PNG overlays (worst / random / named patients) and
               an axial montage of every patient -> <pet_mni>/_qc/.
  selftest     synthetic exactness checks without ANTs (composition, NN labels, ITK .mat round trip).

    P=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg; D=$P/data/processed
    python scripts/adni_tau_mni.py t1-manifest --t1-processed $D/adni_tau_t1 --out $P/data/manifests/adni_tau_t1_mni.csv
    python -m preprocessing run --config preprocessing/config_adni_tau_t1_mni.yaml \
        --manifest $P/data/manifests/adni_tau_t1_mni.csv --out-root $D --threads 6     (preprocessing/slurm/run_array.sh)
    python -m preprocessing qc-summary --out-root $D --dataset adni_tau_t1_mni \
        --config preprocessing/config_adni_tau_t1_mni.yaml --png flagged
    python scripts/adni_tau_mni.py t1-finish --t1-processed $D/adni_tau_t1 --t1-mni $D/adni_tau_t1_mni
    python scripts/adni_tau_mni.py pet --pet-processed $D/adni_tau_pet --t1-processed $D/adni_tau_t1 \
        --t1-mni $D/adni_tau_t1_mni --out-dir $D/adni_tau_pet_mni --threads 4 [--start 0 --end 51]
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
# qc flag thresholds
FLAG_ANTS_NCC = 0.95
FLAG_ROT_DEG = 20.0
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


def ants_apply(inp: str, ref: str, transform: str, out: str, threads: int, ants_bin: str,
               runner: Callable = None) -> None:
    """antsApplyTransforms -n Linear of inp onto ref with transform (fixed = ref)."""
    runner = runner or C.run
    tool = os.path.join(ants_bin, "antsApplyTransforms") if ants_bin else "antsApplyTransforms"
    runner([tool, "-d", "3", "-i", inp, "-r", ref, "-t", transform, "-n", "Linear", "-o", out, "--float", "1"],
           out + ".log", threads)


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


def fov_lost_fraction(mask: np.ndarray, target_affine, M, native_affine, native_shape) -> float:
    """Fraction of mask voxels whose native voxel coordinate lies outside [0, n-1] on any axis."""
    idx = np.argwhere(np.asarray(mask, bool))
    if not len(idx):
        return 0.0
    v2v = np.linalg.inv(native_affine) @ M @ np.asarray(target_affine, float)
    c = idx @ v2v[:3, :3].T + v2v[:3, 3]
    n = np.asarray(native_shape[:3], float)
    out = np.any((c < -1e-6) | (c > n - 1 + 1e-6), axis=1)
    return float(out.mean())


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


def process_pet(pid: str, a, register: Callable = None, apply: Callable = None,
                return_arrays: bool = False) -> Dict[str, object]:
    """One patient of the `pet` step (see the module docstring). Writes meta.json LAST."""
    register = register or register_rigid
    apply = apply or ants_apply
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
        steps.append({"step": "resample", "finished": _now(), "antialias_sigma_vox": np.asarray(sig).tolist(),
                      "antialias_applied": bool(applied), "interp": "linear"})
        # (d) normalise inside the T1 SynthSeg mask, write image + label copies
        y, stats = normalize_intensity(res, mask, 99.5, None)
        save_like(y, taff, os.path.join(out_dir, "image.nii.gz"), np.float32)
        for name in ("labels_synthseg.nii.gz", "labels_train18.nii.gz"):
            shutil.copyfile(os.path.join(t1m_dir, name), os.path.join(out_dir, name))
        steps.append({"step": "normalize", "finished": _now(), "stats": stats})
        # (e) ANTs check: antsApplyTransforms of PETproc onto T1proc vs our pull of the native PET
        ants_ncc = None
        if not a.no_ants_check:
            t1p, t1p_img = load_data(t1p_path, np.float32)
            tmp = os.path.join(work, "ants_check.nii.gz")
            apply(petp_path, t1p_path, mat, tmp, a.threads, a.ants_bin)
            ants_img, _ = load_data(tmp, np.float32)
            ours = resample_world(native, np.linalg.inv(np.linalg.inv(C_pet) @ R) @ naff, t1p.shape,
                                  t1p_img.affine, order=1)
            ants_ncc = ncc(ants_img, ours, t1p > 0)
            steps.append({"step": "ants_check", "finished": _now(), "ncc": ants_ncc})
        # (f) qc.json
        from scipy import ndimage
        idx = np.argwhere(mask)
        cen_world = (taff @ np.r_[idx.mean(0), 1.0])[:3]
        cen_t1 = (A_T1 @ np.r_[cen_world, 1.0])[:3]
        sub = idx[::max(1, len(idx) // 20000)]
        pts_t1 = (A_T1 @ (taff @ np.c_[sub, np.ones(len(sub))].T))[:3].T
        disp = C.displacement_stats(R, pts_t1)
        dil = ndimage.binary_dilation(mask, iterations=5)
        tot = float(res[dil].sum())
        wm = y[t18 == 1]
        ctx = y[t18 == 2]
        qc = OrderedDict([
            ("patient", pid), ("rotation_deg", _rotation_deg(R)),
            ("translation_mm", C.displacement_stats(R, cen_t1[None])["mean_mm"]),
            ("displacement_mask_mean_mm", disp["mean_mm"]), ("displacement_mask_max_mm", disp["max_mm"]),
            ("rigid_deviation", dev),
            ("frac_inside", float(res[mask].sum()) / tot if tot > 0 else float("nan")),
            ("cortex_wm_ratio", float(ctx.mean() / wm.mean()) if wm.size and ctx.size and wm.mean() > 0
             else float("nan")),
            ("p_hi", stats["p_hi"]), ("frac_clipped_high", stats["frac_clipped_high"]),
            ("fov_lost_frac", fov_lost), ("ants_vs_ours_ncc", ants_ncc),
            ("antialias_sigma_vox", np.asarray(sig).tolist()), ("native_spacing_mm", voxel_sizes(naff).tolist()),
        ])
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
            rec.update(res=res, mask=mask, M=M, shape=shape, target_affine=taff)
        return rec
    finally:
        logs = sorted(glob.glob(os.path.join(work, "*.log")))
        if logs:                                   # keep the ANTs logs (also of failed patients)
            os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
            for lg in logs:
                shutil.copyfile(lg, os.path.join(out_dir, "logs", os.path.basename(lg)))
        shutil.rmtree(work, ignore_errors=True)


def cmd_pet(a) -> int:
    if a.ants_bin is None:
        a.ants_bin = C.default_ants_bin()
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
            print("%s: rot %.2f deg, trans %.2f mm, frac_inside %.4f, ants_ncc %s, fov_lost %.4f"
                  % (pid, q["rotation_deg"], q["translation_mm"], q["frac_inside"], q["ants_vs_ours_ncc"],
                     q["fov_lost_frac"]))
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
QC_COLUMNS = ["patient", "flags", "rotation_deg", "translation_mm", "frac_inside", "cortex_wm_ratio", "p_hi",
              "fov_lost_frac", "ants_vs_ours_ncc", "mat_check_ncc"]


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
        v = val(r, "ants_vs_ours_ncc")
        if v is not None and not v >= FLAG_ANTS_NCC:
            f.append("ants_vs_ours_ncc")
        v = val(r, "frac_inside")
        if v is None or not np.isfinite(v) or (np.isfinite(lo) and v < lo):
            f.append("frac_inside")
        if (val(r, "rotation_deg") or 0.0) > FLAG_ROT_DEG:
            f.append("rotation_deg")
        if (val(r, "translation_mm") or 0.0) > FLAG_TRANS_MM:
            f.append("translation_mm")
        if (val(r, "fov_lost_frac") or 0.0) > FLAG_FOV_LOST:
            f.append("fov_lost_frac")
        v = val(r, "mat_check_ncc")
        if v is not None and not v >= MAT_CHECK_MIN:
            f.append("mat_check_ncc")
        r["flags"] = f
    return {"ants_vs_ours_ncc_min": FLAG_ANTS_NCC, "frac_inside_median": med, "frac_inside_mad": mad,
            "frac_inside_min": lo, "rotation_deg_max": FLAG_ROT_DEG, "translation_mm_max": FLAG_TRANS_MM,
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
    for k in ("rotation_deg", "translation_mm", "frac_inside", "cortex_wm_ratio", "fov_lost_frac",
              "ants_vs_ours_ncc", "mat_check_ncc"):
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


def fake_apply(inp, ref, transform, out, threads, ants_bin) -> None:
    """antsApplyTransforms stand-in (linear): out(x) = inp(T x), T = fixed(ref) -> moving(inp)."""
    T = C.read_itk_affine(transform)
    d, img = load_data(inp, np.float32)
    _, rimg = load_data(ref, np.float32)
    save_like(resample_world(d, np.linalg.inv(T) @ img.affine, rimg.shape[:3], rimg.affine, 1), rimg.affine,
              out, np.float32)


def build_synthetic(root: str, pid: str = "001_S_0001", shift_vox=(2, -1, 3)) -> Dict[str, object]:
    """Tiny synthetic layout: processed T1 + labels, T1-MNI pipeline output (meta, .mat, image), processed
    + native PET with a linear intensity field. Returns the known matrices and the field."""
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
    # native PET: oblique 2 mm grid, linear field f(p) = g.p + b
    nshape = (20, 20, 18)
    naff = _grid_affine(nshape, 2.0, _rot(2, 10.0) @ _rot(0, 6.0))
    g, b = np.array([0.03, -0.02, 0.015]), 2.0
    native = (_world(nshape, naff) @ g + b).astype(np.float32)
    ndir = os.path.join(root, "static", pid)
    os.makedirs(ndir)
    native_path = os.path.join(ndir, "pet_bl.nii.gz")
    save_like(native, naff, native_path, np.float32)
    C_pet = _trans([1.5, -0.7, 0.9])
    R = _trans([0.8, -1.1, 0.4]) @ _rot(1, 4.0)
    pp = os.path.join(petp_root, "%s_bl%s" % (pid, PET_SUFFIX))
    os.makedirs(pp)
    save_like(native, C_pet @ naff, os.path.join(pp, "image.nii.gz"), np.float32)  # PETproc = native moved by C_pet
    write_matrix_txt(C_pet, os.path.join(pp, "affine_to_template_world.txt"))
    _write_json({"status": "completed", "row": {"subject": pid + "_bl", "image_path": native_path},
                 "registration": {"backend": "centroid", "transform": "translation"}}, os.path.join(pp, "meta.json"))
    return {"t1_processed": t1p_root, "t1_mni": t1m_root, "pet_processed": petp_root, "pid": pid,
            "A_T1": A_T1, "R": R, "C_pet": C_pet, "g": g, "b": b, "labels": lab, "shift": shift_vox}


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
    rec = process_pet(s["pid"], a, register=fake_register(s["R"]), apply=fake_apply, return_arrays=True)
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
    s.add_argument("--no-ants-check", action="store_true", help="skip the antsApplyTransforms comparison")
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
