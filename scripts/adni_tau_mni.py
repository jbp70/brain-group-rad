#!/usr/bin/env python
"""ADNI tau PET population-template experiment: MNI-affine preprocessing of the baseline T1s and
baseline PETs onto ONE 160x224x192 1 mm grid (LUMIR grid, MNI world). Jay runs these steps (data handling).

Geometry. Every matrix is a 4x4 POINT map in world RAS mm (nibabel convention); image(x) = data at
inv(affine) @ x. ANTs / ITK .mat files map FIXED points to MOVING points (adni_tau_common.read_itk_affine
returns them as RAS point maps).
    A_T1  = read_itk_affine(<t1_mni>/<pid>_T1w/affine_to_template.mat)
            MNI / target world -> processed centroid T1 world (T1proc); T1_mni(x) = T1proc(A_T1 x)
    R     = read_itk_affine(<pet_mni>/<pid>_PET/pet_to_t1_0GenericAffine.mat)
            T1proc world -> processed centroid PET world (PETproc), ANTs rigid MI (recipe 2: fixed T1proc / raw
            whole-head T1 with header C_t1, moving native PET with header C_pet; see `pet`)
    C_t1  = read_matrix_txt(<t1_processed>/<pid>_T1w/affine_to_template_world.txt)
            raw whole-head T1 world (T1proc meta.json row.image_path) -> T1proc world (centroid translation)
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
  pet          per patient: PET -> T1 rigid R with RECIPE 2 (register_pet_to_t1: whole-head raw T1 <-> whole-head
               native PET MI without masks from 2 starts, refinement of the unmasked PET against T1proc inside its
               SynthSeg mask eroded 3 vox from 4 starts, gated lowest-MI selection, 5 mm FWHM smoothing of < 1.5 mm
               recons; no SynthStrip PET mask), one resampling of the native PET with M (unchanged), normalisation,
               label copies, QC, qc.json, meta.json (written LAST = done marker; 'recipe' = version 2)
               -> <out-dir>/<pid>_PET/. Refuses an --out-dir that holds recipe-1 outputs (no 'recipe' in
               meta.json): the recipe-1 dataset data/processed/adni_tau_pet_mni is never overwritten; write
               recipe 2 to a new folder (e.g. adni_tau_pet_mni_v2). --reference-dir (read only) adds the change of
               R and the reference R's CR residual to qc.json.
  pet --check-only
               QC only, for patients the `pet` step already completed: reads the meta.json matrices (checked
               against the .mat / .txt files), recomputes the QC and rewrites qc.json. Never writes image.nii.gz,
               label files, meta.json, .mat files or logs. Reports max |recomputed - stored image|.
  pet-copy     option 'flagged only': copies the completed patients of --reference-dir (read only) that are not
               completed in --out-dir and not in --exclude unchanged (image, labels, .mat, qc.json, logs; meta.json
               last with recipe {version 1, copied_from}); run `pet --check-only` on the new folder afterwards.
  qc           qc_summary.csv + summary.json with flags, recipe versions, the reference comparison (R changed
               > 2 mm, CR residual worse than the reference), PNG overlays (worst / random / named patients) and
               an axial montage of every patient -> <pet_mni>/_qc/.
  selftest     synthetic checks without ANTs (composition, NN labels, ITK .mat round trip, QC check on a realistic
               masked + clipped PETproc, recipe 1 vs recipe 2 on a head phantom with a misplaced PET mask using a
               numpy registration stand-in, CR residual); --ants adds the real ANTs calls on the phantom (recipe 2
               at 2.5 mm and at a noisy 1.25 mm, and the whole `pet` step incl. end-to-end check and residual).

Recipe 1 (c6daf71, datasets without 'recipe' in meta.json): ANTs rigid MI of the SynthStrip-masked PETproc to the
skull-stripped T1proc, image-centre init; a silhouette-dominated cost (residual-flag-investigation.md: 4 of 202
patients 3.5-12 mm off).

QC (qc.json, QC_VERSION 3; recipe_version = the recipe of the R being checked):
  ants_e2e_ncc      antsApplyTransforms of the native PET (the same array and affine as our input, written to a
                    temporary NIfTI; anti-aliased first if `pet` smoothed it) onto the T1-MNI grid with
                    -t affine_to_template.mat -t pet_to_t1_0GenericAffine.mat -t inv(C_pet) vs our unnormalised
                    resample with M, NCC inside the T1 SynthSeg mask restricted to voxels whose native coordinate
                    lies inside the native field of view. Tests the .mat conventions, the composition and the
                    resampling (identical inputs on both sides). Flag below FLAG_E2E_NCC.
  residual_*_mm     residual ANTs rigid MI of the unmasked composed PET (moving) to the T1-MNI image (fixed),
                    fixed mask = SynthSeg mask ERODED by ERODE_VOX (QC_VERSION 2: dilated by 5, rim-biased), init
                    identity (same grid); displacement over the brain mask. Flag mean above FLAG_RESIDUAL_MM (3 mm).
                    For recipe 2 this is close to R's own refinement cost: it detects optimiser failures.
  residual_cr_*     independent residual (cr_residual): correlation ratio of the composed PET given the train18
                    classes over the eroded mask, Powell, no MI / ANTs / PET mask. Flag mean above
                    FLAG_RESIDUAL_CR_MM (3 mm).
  mask_dice, mask_inferior_shortfall_mm
                    PET SynthStrip mask (PETproc > 0) after R vs the T1 SynthSeg mask. Flags below FLAG_MASK_DICE
                    (0.85) / above FLAG_MASK_SHORTFALL_MM (20 mm). Recipe 2 does not use the PET mask, so a flag marks
                    a bad PET mask (check the PNG), not necessarily a bad R.
  frac_inside       fraction of PET signal inside the dilated brain mask: informational only (it measures
                    extracerebral / off-target signal, not alignment), flagged only when missing or not finite.
  reference_*       with --reference-dir: change of R vs the reference R (mean / max over the brain) and the CR
                    residual of the reference R (same measure, same PET): no flag, listed in the qc summary.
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
        --t1-mni $D/adni_tau_t1_mni --out-dir $D/adni_tau_pet_mni_v2 --reference-dir $D/adni_tau_pet_mni \
        --threads 8 [--start 0 --end 51 | --patients ...]
    python scripts/adni_tau_mni.py pet --check-only <same arguments as pet>     (QC_VERSION 3 for existing outputs)
    python scripts/adni_tau_mni.py pet-copy --reference-dir $D/adni_tau_pet_mni --out-dir $D/adni_tau_pet_mni_v2 \
        --exclude <re-registered ids>
    python scripts/adni_tau_mni.py qc --pet-mni $D/adni_tau_pet_mni_v2 --t1-mni $D/adni_tau_t1_mni
    python scripts/adni_tau_mni.py selftest [--ants]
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
QC_VERSION = 3
DILATION_VOX = 5                 # brain mask dilation for frac_inside only (QC_VERSION 2 also used it for the residual)
# PET -> T1 registration recipe (choices: .agents/tasks/pet-template/reg-fix-report.md)
RECIPE_VERSION = 2               # 1 = c6daf71 (SynthStrip-masked PETproc -> T1proc, image-centre init)
RECIPE_NAME = "headmi_eroded_multistart"
ERODE_VOX = 3                    # T1 SynthSeg mask erosion: refinement fixed mask, residual and CR masks
SMOOTH_TRIGGER_MM = 1.5          # smooth the native PET for registration when its finest spacing is below this
SMOOTH_FWHM_MM = 5.0             # ... with this Gaussian FWHM (registration input only)
HEAD_SCHEDULE = OrderedDict([("levels", "8x4x2"), ("sigmas", "3x2x1vox"), ("iters", "1000x500x250")])
REFINE_SCHEDULE = OrderedDict([("levels", "4x2x1"), ("sigmas", "2x1x0vox"), ("iters", "1000x500x250")])
HEAD_STARTS = ("identity", "com")
REFINE_STARTS = ("identity", "com", "head_identity", "head_com")
GATE_MM = 3.0                    # identity / com refinements count only within this of the best head-start one
COST_BINS = 32
COST_SAMPLE_MM = 2.0             # sample lattice of the selection cost and of the CR residual
CR_SIGMA_VOX = 1.5
CR_BOUND_DEG = 15.0
CR_BOUND_MM = 15.0
# qc flag thresholds (choices: qc-fix-report.md, reg-fix-report.md)
FLAG_E2E_NCC = 0.999             # identical inputs on both sides: only float32 rounding differs
FLAG_RESIDUAL_MM = 3.0           # ANTs residual (eroded fixed mask), mean displacement over the brain
FLAG_RESIDUAL_CR_MM = 3.0        # correlation-ratio residual, mean displacement over the brain
FLAG_MASK_DICE = 0.85            # PET SynthStrip mask vs T1 SynthSeg mask after R. v2 data (202): median 0.958,
                                 # p5 0.930; 0.93 flagged 12 well-aligned patients (CR residual <= 2.5 mm). Only
                                 # the truncated 023_S_6399 mask (0.818) is far below the rest (next 0.886).
FLAG_MASK_SHORTFALL_MM = 20.0    # inferior end of the PET mask above the T1 mask's
WORSE_TOL_MM = 0.5               # qc summary: CR residual worse than the reference dataset's by more than this
FLAG_IMAGE_RECOMPUTE = 1e-5      # check-only: max |recomputed - stored image| (images in [0, 1])
FLAG_TRANS_MM = 15.0
FLAG_FOV_LOST = 0.01
# frac_inside is informational (no median - 4 MAD flag since the v2 recalibration): on v2 its 2 flags (016_S_4951
# 0.796, 027_S_5093 0.800) were well aligned (CR residual 0.70 / 0.90 mm), and on the recipe-1 data the 12 mm
# misregistered 023_S_6399 had an ordinary 0.855. It still orders the PNG selection.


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


def dataset_name(a) -> str:
    """meta.json row.dataset of the pet outputs: --dataset, default the --out-dir folder name."""
    return getattr(a, "dataset", None) or os.path.basename(os.path.normpath(a.out_dir))


def _same_dir(p: Optional[str], q: Optional[str]) -> bool:
    return bool(p and q) and os.path.realpath(p) == os.path.realpath(q)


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
    """RECIPE 1 (legacy, c6daf71; kept only for the selftest / test comparison): ANTs rigid MI of the SynthStrip-
    masked PETproc to the skull-stripped T1proc, init 0 (image centres); writes <prefix>0GenericAffine.mat and
    returns it as the RAS point map fixed (T1proc) -> moving (PETproc). runner(argv, log_path, threads) defaults
    to C.run."""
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


# ------------------------------------------------------------------ recipe 2: PET -> T1 rigid registration
def _rotvec_matrix(rv_deg) -> np.ndarray:
    """3x3 rotation of a rotation vector in degrees (Rodrigues)."""
    rv = np.radians(np.asarray(rv_deg, float))
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _matrix_rotvec(r: np.ndarray) -> np.ndarray:
    """Rotation vector in degrees of a 3x3 rotation (angles < 180 deg)."""
    r = np.asarray(r, float)
    th = float(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2.0 * np.sin(th))
    return np.degrees(th) * w


def rigid_about(p, centre) -> np.ndarray:
    """4x4 point map x -> Rot (x - c) + c + t; p = (rotation vector deg [3], translation mm [3])."""
    p = np.asarray(p, float)
    c = np.asarray(centre, float)
    m = np.eye(4)
    m[:3, :3] = _rotvec_matrix(p[:3])
    m[:3, 3] = c - m[:3, :3] @ c + p[3:]
    return m


def rigid_params(Q: np.ndarray, centre) -> np.ndarray:
    """Inverse of rigid_about for a rigid Q."""
    Q = np.asarray(Q, float)
    c = np.asarray(centre, float)
    return np.r_[_matrix_rotvec(Q[:3, :3]), Q[:3, 3] - (c - Q[:3, :3] @ c)]


def registration_smoothing(native_affine) -> Optional[np.ndarray]:
    """Gaussian sigma (voxels, per native axis) applied to the native PET before the recipe-2 registration: FWHM
    SMOOTH_FWHM_MM when the finest native spacing is below SMOOTH_TRIGGER_MM (the noisy ~1 mm site-023 recons),
    else None. Registration input only; the output image is resampled from the unsmoothed native PET."""
    sp = voxel_sizes(native_affine)
    if not float(sp.min()) < SMOOTH_TRIGGER_MM:
        return None
    return SMOOTH_FWHM_MM / (2.0 * np.sqrt(2.0 * np.log(2.0))) / sp


def _sample_stride(affine, sample_mm: float) -> int:
    return max(1, int(round(sample_mm / float(voxel_sizes(affine).min()))))


def _lattice(mask: np.ndarray, stride: int) -> np.ndarray:
    """Voxel indices of mask on a stride lattice; every mask voxel if the lattice holds fewer than 1000."""
    idx = np.argwhere(mask[::stride, ::stride, ::stride]) * stride
    return idx if (stride == 1 or len(idx) >= 1000) else np.argwhere(mask)


def _bins(v: np.ndarray, lo: float, hi: float, bins: int) -> np.ndarray:
    if not hi > lo:
        hi = lo + 1e-6
    return np.clip(np.floor((np.asarray(v, np.float64) - lo) / (hi - lo) * bins), 0, bins - 1).astype(np.int64)


class MICost:
    """Selection cost of recipe 2: -MI (natural log, COST_BINS x COST_BINS hard joint histogram) between the fixed
    image on a fixed sample set (mask voxels on a ~COST_SAMPLE_MM lattice) and the moving image (linear
    interpolation) at R x, R = fixed world -> moving world. Sample set and both bin ranges (fixed: p0.5-p99.5 of the
    samples, moving: p0.5-p99.5 of the whole moving image) do not depend on R, so costs of different R are
    comparable. Samples mapped outside the moving image are left out; below 50 % inside the cost is 0 (MI 0).
    hist_sigma > 0 smooths the joint histogram (used only by the numpy registration stand-in)."""

    def __init__(self, fixed, fixed_affine, mask, moving, moving_affine, bins: int = COST_BINS,
                 sample_mm: float = COST_SAMPLE_MM, hist_sigma: float = 0.0):
        fixed = np.asarray(fixed, np.float32)
        faff = np.asarray(fixed_affine, float)
        m = np.ones(fixed.shape, bool) if mask is None else np.asarray(mask, bool)
        idx = _lattice(m, _sample_stride(faff, sample_mm))
        if len(idx) < 50:
            raise RuntimeError("MICost: only %d fixed samples (mask too small)" % len(idx))
        self.pts = idx @ faff[:3, :3].T + faff[:3, 3]
        fv = fixed[tuple(idx.T)].astype(np.float64)
        lo, hi = np.percentile(fv, [0.5, 99.5])
        self.bins = int(bins)
        self.fb = _bins(fv, lo, hi, self.bins)
        self.moving = np.asarray(moving, np.float32)
        mv = self.moving[np.isfinite(self.moving)]
        self.mlo, self.mhi = (float(x) for x in np.percentile(mv, [0.5, 99.5]))
        self.minv = np.linalg.inv(np.asarray(moving_affine, float))
        self.hist_sigma = float(hist_sigma)
        self.n_samples = int(len(idx))

    def __call__(self, R: np.ndarray) -> float:
        from scipy import ndimage
        T = self.minv @ np.asarray(R, float)
        c = self.pts @ T[:3, :3].T + T[:3, 3]
        n = np.asarray(self.moving.shape, float)
        ok = np.all((c >= 0) & (c <= n - 1), axis=1)
        if ok.mean() < 0.5:
            return 0.0
        mv = ndimage.map_coordinates(self.moving, c[ok].T, order=1)
        j = np.bincount(self.fb[ok] * self.bins + _bins(mv, self.mlo, self.mhi, self.bins),
                        minlength=self.bins * self.bins).reshape(self.bins, self.bins).astype(np.float64)
        if self.hist_sigma > 0:
            j = ndimage.gaussian_filter(j, self.hist_sigma, mode="constant")
        p = j / j.sum()
        q = np.outer(p.sum(1), p.sum(0))
        nz = p > 0
        return -float((p[nz] * np.log(p[nz] / q[nz])).sum())


def ants_register(spec: Dict[str, object], threads: int, ants_bin: str, runner: Callable = None) -> np.ndarray:
    """One antsRegistration rigid MI call of recipe 2. spec: fixed, moving, prefix, init (0 | 1 | .mat path),
    fixed_mask (path or None), levels, sigmas, iters (+ patient, stage, start: labels only). Writes
    <prefix>0GenericAffine.mat and returns it as the RAS point map fixed world -> moving world."""
    runner = runner or C.run
    prefix = str(spec["prefix"])
    runner(C.ants_rigid_cmd(ants_bin, str(spec["fixed"]), str(spec["moving"]), prefix, init=spec["init"],
                            levels=str(spec["levels"]), sigmas=str(spec["sigmas"]), iters=str(spec["iters"]),
                            threads=threads, fixed_mask=spec.get("fixed_mask")), prefix + "ants.log", threads)
    return C.read_itk_affine(prefix + "0GenericAffine.mat")


def _brain_points(mask: np.ndarray, affine, n: int = 20000) -> np.ndarray:
    idx = np.argwhere(np.asarray(mask, bool))
    sub = idx[::max(1, len(idx) // n)]
    return sub @ np.asarray(affine, float)[:3, :3].T + np.asarray(affine, float)[:3, 3]


def register_pet_to_t1(pid: str, t1p_dir: str, native: np.ndarray, native_affine, C_pet: np.ndarray, work: str,
                       threads: int, ants_bin: str, ants: Callable = None):
    """Recipe 2 (RECIPE_VERSION): rigid R T1proc world -> PETproc world without any SynthStrip mask.
      inputs   whole-head raw T1 (T1proc meta.json row.image_path) with header C_t1 @ affine (T1proc world, no
               resampling); native static PET, Gaussian FWHM SMOOTH_FWHM_MM if its finest spacing is below
               SMOOTH_TRIGGER_MM (registration_smoothing), with header C_pet @ affine (PETproc world); T1proc
               image + its SynthSeg mask eroded by ERODE_VOX voxels (refinement fixed mask).
      head     whole-head T1 <-> whole-head PET MI, no masks, HEAD_SCHEDULE, from each of HEAD_STARTS (identity =
               brain-mask centroids aligned, i.e. the recipe-1 start; com = centres of mass).
      refine   T1proc (fixed, eroded brain mask) <-> unmasked PET, REFINE_SCHEDULE, from each of REFINE_STARTS
               (identity, com, and both head results as initial transforms).
      select   cost = MICost (fixed T1proc inside the eroded mask, moving PET; identical samples and bins for
               every candidate). Anchor = the lowest-cost refinement of a head-MI start; the identity / com
               refinements are admissible only within GATE_MM (mean over the brain) of the anchor (an interior-only
               cost can score a far-off wrong optimum higher); the admissible result with the lowest cost wins,
               ties keep the earlier start.
    ants(spec, threads, ants_bin) defaults to ants_register (tests inject stand-ins). Returns (path of the chosen
    0GenericAffine.mat, R, record for meta.json)."""
    from scipy import ndimage
    ants = ants or ants_register
    t1meta = _read_json(os.path.join(t1p_dir, "meta.json"))
    raw_path = (t1meta.get("row") or {}).get("image_path")
    if not raw_path or not os.path.isfile(raw_path):
        raise RuntimeError("whole-head raw T1 not found (%s meta.json row.image_path): %s" % (t1p_dir, raw_path))
    C_t1 = read_matrix_txt(os.path.join(t1p_dir, "affine_to_template_world.txt"))
    raw, rimg = load_data(raw_path, np.float32)
    raw = np.squeeze(raw)
    if raw.ndim != 3:
        raise RuntimeError("raw T1 is not 3D: shape %s" % (raw.shape,))
    head_t1 = os.path.join(work, "head_t1.nii.gz")
    save_like(raw, C_t1 @ np.asarray(rimg.affine, float), head_t1, np.float32)
    naff = np.asarray(native_affine, float)
    sig = registration_smoothing(naff)
    pet = np.asarray(native, np.float32)
    if sig is not None:
        pet = ndimage.gaussian_filter(pet, sig, mode="nearest").astype(np.float32)
    pet_aff = C_pet @ naff
    pet_path = os.path.join(work, "pet_reg.nii.gz")
    save_like(pet, pet_aff, pet_path, np.float32)
    t1p_path = os.path.join(t1p_dir, "image.nii.gz")
    t1p, t1img = load_data(t1p_path, np.float32)
    lab, _ = load_data(os.path.join(t1p_dir, "labels_synthseg.nii.gz"), np.int32)
    ero = ndimage.binary_erosion(lab > 0, iterations=ERODE_VOX)
    if not ero.any():
        raise RuntimeError("eroded T1proc brain mask is empty")
    mask_path = os.path.join(work, "refine_fixed_mask.nii.gz")
    save_like(ero.astype(np.uint8), t1img.affine, mask_path, np.uint8)
    ident = os.path.join(work, "identity.mat")
    C.write_itk_affine(np.eye(4), ident)

    def run(stage, start, fixed, init, fmask, sched):
        prefix = os.path.join(work, "%s_%s_" % (stage, start))
        spec = OrderedDict([("patient", pid), ("stage", stage), ("start", start), ("fixed", fixed),
                            ("moving", pet_path), ("prefix", prefix), ("init", init), ("fixed_mask", fmask)])
        spec.update(sched)
        R = np.asarray(ants(spec, threads, ants_bin), float)
        return R, prefix + "0GenericAffine.mat"

    head = OrderedDict()
    for st in HEAD_STARTS:
        head[st] = run("head", st, head_t1, ident if st == "identity" else 1, None, HEAD_SCHEDULE)
    cost = MICost(t1p, t1img.affine, ero, pet, pet_aff)
    cands = []
    for st in REFINE_STARTS:
        init = head[st[len("head_"):]][1] if st.startswith("head_") else (ident if st == "identity" else 1)
        R, mat = run("refine", st, t1p_path, init, mask_path, REFINE_SCHEDULE)
        dev = C.rigid_deviation(R)
        cands.append({"start": st, "R": R, "mat": mat, "rigid_deviation": dev,
                      "cost": cost(R) if dev < 1e-3 else float("inf")})
    pts = _brain_points(lab > 0, t1img.affine)
    rigid = [c for c in cands if c["rigid_deviation"] < 1e-3]
    anchors = [c for c in rigid if c["start"].startswith("head_")]
    if not anchors:
        raise RuntimeError("no rigid refinement of a head-MI start (deviations %s)"
                           % [c["rigid_deviation"] for c in cands])
    anchor = min(anchors, key=lambda c: c["cost"])
    ainv = np.linalg.inv(anchor["R"])
    for c in cands:
        c["vs_anchor_mm"] = C.displacement_stats(ainv @ c["R"], pts)["mean_mm"]
        c["admissible"] = bool(c["rigid_deviation"] < 1e-3
                               and (c["start"].startswith("head_") or c["vs_anchor_mm"] <= GATE_MM))
    best = min([c for c in cands if c["admissible"]], key=lambda c: c["cost"])
    binv = np.linalg.inv(best["R"])

    def vs_best(R):
        return C.displacement_stats(binv @ R, pts)

    rec = OrderedDict([
        ("recipe_version", RECIPE_VERSION), ("chosen_start", best["start"]), ("chosen_cost", best["cost"]),
        ("cost", "-MI %d bins, T1proc inside the SynthSeg mask eroded %d vox (%d samples) vs PET" %
         (COST_BINS, ERODE_VOX, cost.n_samples)),
        ("raw_t1", raw_path), ("C_t1", C_t1.tolist()),
        ("pet_smoothing_sigma_vox", None if sig is None else np.asarray(sig).tolist()),
        ("head", OrderedDict((st, OrderedDict([("R", R.tolist()), ("cost", cost(R)),
                                               ("vs_chosen_mean_mm", vs_best(R)["mean_mm"])]))
                             for st, (R, _) in head.items())),
        ("anchor_start", anchor["start"]), ("gate_mm", GATE_MM),
        ("candidates", [OrderedDict([("start", c["start"]), ("cost", c["cost"]), ("admissible", c["admissible"]),
                                     ("vs_anchor_mean_mm", c["vs_anchor_mm"]),
                                     ("rigid_deviation", c["rigid_deviation"]), ("R", c["R"].tolist()),
                                     ("vs_chosen_mean_mm", vs_best(c["R"])["mean_mm"]),
                                     ("vs_chosen_max_mm", vs_best(c["R"])["max_mm"])]) for c in cands]),
    ])
    return best["mat"], best["R"], rec


def recipe_record() -> Dict[str, object]:
    """meta.json 'recipe' of RECIPE_VERSION (parameters; per-patient details are in meta.json 'registration')."""
    return OrderedDict([
        ("version", RECIPE_VERSION), ("name", RECIPE_NAME),
        ("description", "PET -> T1 rigid: whole-head T1 <-> whole-head PET MI init (no masks), refinement of the "
                        "unmasked PET against T1proc inside its SynthSeg mask eroded %d vox, multi-start, lowest MI "
                        "cost; no SynthStrip PET mask" % ERODE_VOX),
        ("smooth_trigger_mm", SMOOTH_TRIGGER_MM), ("smooth_fwhm_mm", SMOOTH_FWHM_MM), ("erode_vox", ERODE_VOX),
        ("head_schedule", dict(HEAD_SCHEDULE)), ("refine_schedule", dict(REFINE_SCHEDULE)),
        ("head_starts", list(HEAD_STARTS)), ("refine_starts", list(REFINE_STARTS)), ("cost_bins", COST_BINS),
        ("cost_sample_mm", COST_SAMPLE_MM),
    ])


def _recipe_version(meta: Dict[str, object]) -> int:
    """Recipe of a pet output's meta.json (no 'recipe' key = recipe 1, written by the c6daf71 code)."""
    r = meta.get("recipe")
    return int(r.get("version", 1)) if isinstance(r, dict) else 1


# ------------------------------------------------------------------ QC v3 helpers
def cr_residual(res: np.ndarray, taff, t18: np.ndarray, mask: np.ndarray, starts=()) -> Dict[str, object]:
    """Independent residual measure (QC_VERSION 3): rigid Q (T1-MNI world -> composed-PET world, PET sampled at
    Q x) maximising the correlation ratio of the composed PET (Gaussian CR_SIGMA_VOX, clipped at its p99.5 inside
    the mask) given the 18 train18 classes, over the SynthSeg mask eroded by ERODE_VOX voxels (~COST_SAMPLE_MM
    lattice). No MI, no ANTs, no PET mask. Powell over rotation vector (deg) + translation (mm) about the brain
    centroid, bounded +-CR_BOUND_DEG / +-CR_BOUND_MM (clipping + penalty: scipy 1.4 Powell has no bounds); starts
    identity and `starts` (matrices); the highest CR wins."""
    from scipy import ndimage, optimize
    m = np.asarray(mask, bool)
    v = ndimage.gaussian_filter(np.asarray(res, np.float32), CR_SIGMA_VOX, mode="nearest")
    v = np.minimum(v, float(np.percentile(v[m], 99.5)))
    ero = ndimage.binary_erosion(m, iterations=ERODE_VOX)
    idx = _lattice(ero, _sample_stride(taff, COST_SAMPLE_MM))
    lab = np.asarray(t18)[tuple(idx.T)]
    idx, lab = idx[lab > 0], lab[lab > 0]
    if len(idx) < 50 or len(np.unique(lab)) < 2:
        return {"Q": None, "cr": None, "cr_identity": None, "at_bound": None}
    taff = np.asarray(taff, float)
    pts = idx @ taff[:3, :3].T + taff[:3, 3]
    centre = pts.mean(0)
    _, cls = np.unique(lab, return_inverse=True)
    vinv = np.linalg.inv(taff)

    def cr_of(Q):
        T = vinv @ Q
        x = ndimage.map_coordinates(v, (pts @ T[:3, :3].T + T[:3, 3]).T, order=1, mode="nearest").astype(np.float64)
        n = np.bincount(cls)
        s1 = np.bincount(cls, x)
        within = float((np.bincount(cls, x * x) - s1 * s1 / np.maximum(n, 1)).sum())
        tot = float((x * x).sum() - x.sum() ** 2 / len(x))
        return 1.0 - within / tot if tot > 0 else 0.0

    b = np.r_[np.full(3, CR_BOUND_DEG), np.full(3, CR_BOUND_MM)]

    def obj(p):
        q = np.clip(p, -b, b)
        return -cr_of(rigid_about(q, centre)) + 1e-3 * float(((p - q) ** 2).sum())

    best = None
    for p0 in [np.zeros(6)] + [rigid_params(Q, centre) for Q in starts if Q is not None]:
        r = optimize.minimize(obj, np.clip(p0, -b, b), method="Powell",
                              options={"xtol": 1e-2, "ftol": 1e-7, "maxfev": 6000})
        q = np.clip(np.asarray(r.x, float), -b, b)
        val = cr_of(rigid_about(q, centre))
        if best is None or val > best[1]:
            best = (q, val)
    return {"Q": rigid_about(best[0], centre), "cr": float(best[1]), "cr_identity": cr_of(np.eye(4)),
            "at_bound": bool(np.any(np.abs(best[0]) >= b - 1e-6))}


def mask_agreement(petp_image: str, R: np.ndarray, A_T1: np.ndarray, mask: np.ndarray, taff) -> Dict[str, float]:
    """PET SynthStrip mask (PETproc image > 0, the mask the adni_tau_pet pipeline applied) pulled onto the T1-MNI
    grid with R (nearest neighbour) vs the T1 SynthSeg mask: Dice and the inferior shortfall (mm) = how far the
    PET mask's inferior end (0.5th percentile of world z) lies above the T1 mask's."""
    pm, pimg = load_data(petp_image, np.float32)
    t = np.asarray(mask, bool)
    pet = resample_labels_nearest((pm > 0).astype(np.uint8), np.linalg.inv(R @ A_T1) @ np.asarray(pimg.affine, float),
                                  t.shape, taff) > 0
    den = int(pet.sum()) + int(t.sum())
    dice = 2.0 * float((pet & t).sum()) / den if den else float("nan")
    taff = np.asarray(taff, float)

    def zlo(m):
        idx = np.argwhere(m)
        return float(np.percentile(idx @ taff[2, :3] + taff[2, 3], 0.5)) if len(idx) else float("nan")

    short = zlo(pet) - zlo(t)
    return {"dice": dice, "inferior_shortfall_mm": float(max(0.0, short)) if np.isfinite(short) else float("nan")}


def reference_record(ref_dir: str, pid: str) -> Optional[Dict[str, object]]:
    """R and recipe version of the same patient in a reference dataset (read only), or None."""
    p = os.path.join(ref_dir, pid + PET_SUFFIX, "meta.json")
    try:
        meta = _read_json(p)
    except (OSError, ValueError):
        return None
    if meta.get("status") != "completed":
        return None
    return {"R": np.asarray((meta.get("matrices") or {})["R"], float), "recipe_version": _recipe_version(meta),
            "dir": os.path.dirname(p)}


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
           mode: str = "pet", petp_dir: Optional[str] = None, recipe_version: int = RECIPE_VERSION
           ) -> Dict[str, object]:
    """qc.json record (QC_VERSION 3, see the module docstring). d = compose_and_resample(...); y, stats = the
    normalised image; r_mat = the PET -> T1 .mat; y_stored = the image on disk (check-only) or None; petp_dir =
    the PETproc folder (mask agreement); recipe_version of the R being checked."""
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
    ero = ndimage.binary_erosion(mask, iterations=ERODE_VOX)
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
        save_like(ero.astype(np.uint8), taff, fmask, np.uint8)
        Q = residual(t1m_image, mov, fmask, os.path.join(work, "residual_"), a.threads, a.ants_bin)
        resid = C.displacement_stats(Q, pts_mni)
    # (3) independent residual: correlation ratio of the composed PET given the train18 labels (numpy only)
    cr = cr_residual(res, taff, t18, mask, starts=[Q])
    cr_d = C.displacement_stats(cr["Q"], pts_mni) if cr["Q"] is not None else {"mean_mm": None, "max_mm": None}
    # (4) PET SynthStrip mask vs T1 SynthSeg mask after R
    ma = {"dice": None, "inferior_shortfall_mm": None}
    if petp_dir:
        ma = mask_agreement(os.path.join(petp_dir, "image.nii.gz"), R, A_T1, mask, taff)
    # (5) the same patient in a reference dataset (read only): change of R, CR residual of the reference R
    ref = reference_record(a.reference_dir, pid) if getattr(a, "reference_dir", None) else None
    ref_keys = OrderedDict([("reference_dir", None), ("reference_recipe_version", None),
                            ("reference_change_mean_mm", None), ("reference_change_max_mm", None),
                            ("reference_residual_cr_mean_mm", None)])
    if ref is not None:
        ch = C.displacement_stats(np.linalg.inv(ref["R"]) @ R, pts_t1)
        ref_res, _, _ = resample_native(d["native"], naff, pull_map(d["C_pet"], ref["R"], A_T1), d["shape"], taff)
        rcr = cr_residual(ref_res, taff, t18, mask)
        ref_keys.update(reference_dir=ref["dir"], reference_recipe_version=ref["recipe_version"],
                        reference_change_mean_mm=ch["mean_mm"], reference_change_max_mm=ch["max_mm"],
                        reference_residual_cr_mean_mm=(C.displacement_stats(rcr["Q"], pts_mni)["mean_mm"]
                                                       if rcr["Q"] is not None else None))
    diff = None
    if y_stored is not None:
        if y_stored.shape != y.shape:
            raise RuntimeError("stored image shape %s != %s" % (y_stored.shape, y.shape))
        diff = float(np.abs(np.asarray(y_stored, np.float64) - np.asarray(y, np.float64)).max())
    rec = OrderedDict([
        ("patient", pid), ("qc_version", QC_VERSION), ("recipe_version", int(recipe_version)), ("mode", mode),
        ("created", _now()),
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
        ("residual_cr_mean_mm", cr_d["mean_mm"]), ("residual_cr_max_mm", cr_d["max_mm"]),
        ("residual_cr_value", cr["cr"]), ("residual_cr_identity", cr["cr_identity"]),
        ("residual_cr_at_bound", cr["at_bound"]),
        ("residual_cr_matrix", None if cr["Q"] is None else np.asarray(cr["Q"]).tolist()),
        ("mask_dice", ma["dice"]), ("mask_inferior_shortfall_mm", ma["inferior_shortfall_mm"]),
        ("image_recompute_max_abs", diff),
        ("antialias_sigma_vox", np.asarray(d["sig"]).tolist()), ("native_spacing_mm", voxel_sizes(naff).tolist()),
    ])
    rec.update(ref_keys)
    return rec


def process_pet(pid: str, a, register: Callable = None, apply: Callable = None, residual: Callable = None,
                return_arrays: bool = False) -> Dict[str, object]:
    """One patient of the `pet` step (see the module docstring). Writes meta.json LAST."""
    register = register or register_pet_to_t1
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
        # (a) the processed PET must be a plain centroid translation of the native static PET
        pmeta = _read_json(os.path.join(petp_dir, "meta.json"))
        reg = pmeta.get("registration") or {}
        if reg.get("backend") != "centroid" or "perturbation" in reg:
            raise RuntimeError("%s: registration must be the centroid backend without perturbation (got %s%s)"
                               % (petp_dir, reg.get("backend"), ", perturbed" if "perturbation" in reg else ""))
        C_pet = read_matrix_txt(os.path.join(petp_dir, "affine_to_template_world.txt"))
        native_path = (pmeta.get("row") or {}).get("image_path")
        if not native_path or not os.path.isfile(native_path):
            raise RuntimeError("native static PET not found: %s" % native_path)
        # (b) recipe 2 PET -> T1 rigid registration (register_pet_to_t1)
        native, nimg = load_data(native_path, np.float32)
        if native.ndim != 3:
            raise RuntimeError("native PET is not 3D: shape %s" % (native.shape,))
        src_mat, _, reg_rec = register(pid, t1p_dir, native, np.asarray(nimg.affine, float), C_pet, work, a.threads,
                                       a.ants_bin)
        del native
        mat = os.path.join(out_dir, "pet_to_t1_0GenericAffine.mat")
        shutil.copyfile(src_mat, mat)
        R = C.read_itk_affine(mat)
        dev = C.rigid_deviation(R)
        if not dev < 1e-3:
            raise RuntimeError("PET -> T1 transform is not rigid (deviation %g)" % dev)
        steps.append({"step": "register", "finished": _now(), "recipe_version": RECIPE_VERSION,
                      "chosen_start": reg_rec.get("chosen_start"), "raw_t1": reg_rec.get("raw_t1"),
                      "fixed": os.path.join(t1p_dir, "image.nii.gz"), "moving": native_path})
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
        qc = pet_qc(pid, a, work, d, y, stats, mat, apply, residual, petp_dir=petp_dir)
        if not a.no_ants_check:
            steps.append({"step": "ants_check", "finished": _now(), "qc_version": QC_VERSION,
                          "ants_e2e_ncc": qc["ants_e2e_ncc"], "residual_mean_mm": qc["residual_mean_mm"]})
        _write_json(qc, os.path.join(out_dir, "qc.json"))
        # (g) meta.json LAST (done marker)
        meta = OrderedDict([
            ("row", OrderedDict([("dataset", dataset_name(a)), ("subject", pid), ("contrast", "PET"),
                                 ("image_path", native_path)])),
            ("status", "completed"), ("created", _now()),
            ("recipe", recipe_record()),
            ("registration", reg_rec),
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
        qc = pet_qc(pid, a, work, d, y, stats, r_mat, apply, residual, y_stored=y_stored, mode="check-only",
                    petp_dir=petp_dir, recipe_version=_recipe_version(meta))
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
            print("%s: recipe %s, e2e NCC %s (%s voxels), residual mean %s / max %s mm, CR residual %s mm, "
                  "mask Dice %s, rot %.2f deg, image recompute max |diff| %s%s"
                  % (pid, q["recipe_version"], _f(q["ants_e2e_ncc"], 6), q["ants_e2e_voxels"],
                     _f(q["residual_mean_mm"]), _f(q["residual_max_mm"]), _f(q["residual_cr_mean_mm"]),
                     _f(q["mask_dice"]), q["rotation_deg"], _f(q["image_recompute_max_abs"], 3, "g"), _ref_txt(q)))
        except Exception as e:  # noqa: BLE001 (per-patient failure: log and continue; qc.json left unchanged)
            failed.append(pid)
            print("%s: FAILED: %s" % (pid, e), file=sys.stderr)
            traceback.print_exc()
    print("pet --check-only: %d patients selected, %d rechecked, %d already qc_version %d kept, "
          "%d without completed output, %d failed%s"
          % (len(pids), done, kept, QC_VERSION, len(missing), len(failed),
             (" (%s)" % " ".join(failed)) if failed else ""))
    return 1 if failed else 0


def _f(v, nd: int = 3, kind: str = "f") -> str:
    return "-" if v is None else ("%%.%d%s" % (nd, kind)) % float(v)


def _ref_txt(q) -> str:
    if q.get("reference_change_mean_mm") is None:
        return ""
    return ", vs reference R change %s mm, reference CR residual %s mm" % (
        _f(q["reference_change_mean_mm"]), _f(q["reference_residual_cr_mean_mm"]))


def legacy_outputs(out_dir: str) -> List[str]:
    """Patients in out_dir whose completed meta.json has no 'recipe' (written by the recipe-1 code, c6daf71)."""
    out = []
    for pid in _pids(out_dir, PET_SUFFIX) if os.path.isdir(out_dir) else []:
        try:
            meta = _read_json(os.path.join(out_dir, pid + PET_SUFFIX, "meta.json"))
        except (OSError, ValueError):
            continue
        if meta.get("status") == "completed" and "recipe" not in meta:
            out.append(pid)
    return out


def _check_dirs(a, writes_images: bool) -> Optional[str]:
    """Error text if the output folder must not be written (else None)."""
    ref = getattr(a, "reference_dir", None)
    if ref and _same_dir(ref, a.out_dir):
        return "--reference-dir and --out-dir are the same folder (%s); the reference is read only" % a.out_dir
    if ref and not os.path.isdir(ref):
        return "--reference-dir %s does not exist" % ref
    if writes_images:
        old = legacy_outputs(a.out_dir)
        if old:
            return ("%s holds %d completed patients written by the recipe-1 code (no 'recipe' in meta.json, e.g. %s); "
                    "it is never overwritten: write recipe %d to a NEW --out-dir (e.g. %s_v2)"
                    % (a.out_dir, len(old), old[0], RECIPE_VERSION, os.path.normpath(a.out_dir)))
    return None


def cmd_pet(a) -> int:
    if a.ants_bin is None:
        a.ants_bin = C.default_ants_bin()
    if a.check_only:
        if a.no_ants_check:
            print("--check-only needs the ANTs QC; drop --no-ants-check", file=sys.stderr)
            return 2
        err = _check_dirs(a, writes_images=False)
        if err:
            print(err, file=sys.stderr)
            return 2
        return cmd_pet_check(a)
    err = _check_dirs(a, writes_images=True)
    if err:
        print(err, file=sys.stderr)
        return 2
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
            print("%s: start %s, rot %.2f deg, trans %.2f mm, frac_inside %.4f, e2e NCC %s, residual mean %s mm, "
                  "CR residual %s mm, mask Dice %s, fov_lost %.4f%s"
                  % (pid, rec["meta"]["registration"].get("chosen_start"), q["rotation_deg"], q["translation_mm"],
                     q["frac_inside"], _f(q["ants_e2e_ncc"], 6), _f(q["residual_mean_mm"]),
                     _f(q["residual_cr_mean_mm"]), _f(q["mask_dice"]), q["fov_lost_frac"], _ref_txt(q)))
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


# ------------------------------------------------------------------ pet-copy
COPY_FILES = ("image.nii.gz", "labels_synthseg.nii.gz", "labels_train18.nii.gz", "pet_to_t1_0GenericAffine.mat",
              "qc.json")


def copy_patient(pid: str, ref_dir: str, out_dir: str, dataset: str) -> None:
    """Unchanged copy of one completed patient of the reference dataset (image, labels, .mat, qc.json, logs);
    meta.json written LAST with 'recipe' = the source's recipe version + copied_from. Reads ref_dir only."""
    src = os.path.join(ref_dir, pid + PET_SUFFIX)
    dst = os.path.join(out_dir, pid + PET_SUFFIX)
    meta = _read_json(os.path.join(src, "meta.json"))
    os.makedirs(dst, exist_ok=True)
    for f in COPY_FILES:
        if os.path.isfile(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        elif f != "qc.json":
            raise RuntimeError("%s missing in %s" % (f, src))
    if os.path.isdir(os.path.join(src, "logs")):
        os.makedirs(os.path.join(dst, "logs"), exist_ok=True)
        for lg in sorted(glob.glob(os.path.join(src, "logs", "*"))):
            if os.path.isfile(lg):
                shutil.copyfile(lg, os.path.join(dst, "logs", os.path.basename(lg)))
    old = meta.get("recipe") if isinstance(meta.get("recipe"), dict) else {}
    rec = OrderedDict(old)
    rec.update(version=_recipe_version(meta), copied_from=os.path.abspath(src), copied=_now(),
               note="unchanged copy (pet-copy): image and R are the reference dataset's")
    meta["recipe"] = rec
    meta.setdefault("row", {})["dataset"] = dataset
    _write_json(meta, os.path.join(dst, "meta.json"))


def cmd_pet_copy(a) -> int:
    """Option 'flagged only': copy every completed patient of --reference-dir that is not completed in --out-dir
    (and not in --exclude) unchanged into --out-dir. Never writes into --reference-dir."""
    if _same_dir(a.reference_dir, a.out_dir):
        print("--reference-dir and --out-dir are the same folder (%s)" % a.out_dir, file=sys.stderr)
        return 2
    if not os.path.isdir(a.reference_dir):
        print("--reference-dir %s does not exist" % a.reference_dir, file=sys.stderr)
        return 2
    if legacy_outputs(a.out_dir):
        print("%s holds patients written by the recipe-1 code; copy into a NEW --out-dir" % a.out_dir, file=sys.stderr)
        return 2
    exclude = set(_id_list(a.exclude))
    pids = _select(_pids(a.reference_dir, PET_SUFFIX), a)
    copied, kept, excluded, missing, failed = 0, 0, 0, [], []
    ds = dataset_name(a)
    for pid in pids:
        if pid in exclude:
            excluded += 1
            continue
        if not _meta_completed(os.path.join(a.reference_dir, pid + PET_SUFFIX, "meta.json")):
            missing.append(pid)
            continue
        if _meta_completed(os.path.join(a.out_dir, pid + PET_SUFFIX, "meta.json")) and not a.overwrite:
            kept += 1
            continue
        try:
            copy_patient(pid, a.reference_dir, a.out_dir, ds)
            copied += 1
        except Exception as e:  # noqa: BLE001 (per-patient failure: report and continue)
            failed.append(pid)
            print("%s: FAILED: %s" % (pid, e), file=sys.stderr)
    print("pet-copy: %d patients in the reference selection, %d copied, %d already completed in the output kept, "
          "%d excluded, %d not completed in the reference%s, %d failed%s"
          % (len(pids), copied, kept, excluded, len(missing), (" (%s)" % " ".join(missing)) if missing else "",
             len(failed), (" (%s)" % " ".join(failed)) if failed else ""))
    return 1 if failed else 0


# ------------------------------------------------------------------ qc
QC_COLUMNS = ["patient", "flags", "qc_version", "recipe_version", "rotation_deg", "translation_mm", "frac_inside",
              "cortex_wm_ratio", "p_hi", "fov_lost_frac", "ants_e2e_ncc", "residual_mean_mm", "residual_max_mm",
              "residual_rotation_deg", "residual_cr_mean_mm", "residual_cr_max_mm", "residual_cr_at_bound",
              "mask_dice", "mask_inferior_shortfall_mm", "reference_change_mean_mm", "reference_change_max_mm",
              "reference_residual_cr_mean_mm", "image_recompute_max_abs", "mat_check_ncc"]
QC_STAT_KEYS = ["rotation_deg", "translation_mm", "frac_inside", "cortex_wm_ratio", "fov_lost_frac", "ants_e2e_ncc",
                "residual_mean_mm", "residual_max_mm", "residual_rotation_deg", "residual_cr_mean_mm",
                "residual_cr_max_mm", "mask_dice", "mask_inferior_shortfall_mm", "reference_change_mean_mm",
                "reference_change_max_mm", "reference_residual_cr_mean_mm", "image_recompute_max_abs",
                "mat_check_ncc"]


def qc_flags(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Adds row['flags'] (list of names); returns the thresholds used."""
    fi = np.array([float(r["frac_inside"]) for r in rows if r.get("frac_inside") is not None
                   and np.isfinite(float(r["frac_inside"]))], float)
    med = float(np.median(fi)) if fi.size else float("nan")
    mad = float(np.median(np.abs(fi - med))) if fi.size else float("nan")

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
        v = val(r, "residual_cr_mean_mm")
        if v is not None and not v <= FLAG_RESIDUAL_CR_MM:
            f.append("residual_cr_mean_mm")
        v = val(r, "mask_dice")
        if v is not None and not v >= FLAG_MASK_DICE:
            f.append("mask_dice")
        v = val(r, "mask_inferior_shortfall_mm")
        if v is not None and not v <= FLAG_MASK_SHORTFALL_MM:
            f.append("mask_inferior_shortfall")
        v = val(r, "image_recompute_max_abs")
        if v is not None and not v <= FLAG_IMAGE_RECOMPUTE:
            f.append("image_recompute")
        v = val(r, "frac_inside")
        if v is None or not np.isfinite(v):                  # informational; only a broken output is flagged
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
            "residual_cr_mean_mm_max": FLAG_RESIDUAL_CR_MM, "mask_dice_min": FLAG_MASK_DICE,
            "mask_inferior_shortfall_mm_max": FLAG_MASK_SHORTFALL_MM,
            "image_recompute_max_abs_max": FLAG_IMAGE_RECOMPUTE, "frac_inside_median": med, "frac_inside_mad": mad,
            "frac_inside": "informational (flag only if missing / not finite)",
            "rotation_deg": "informational (no flag)", "translation_mm_max": FLAG_TRANS_MM,
            "fov_lost_frac_max": FLAG_FOV_LOST, "mat_check_ncc_min": MAT_CHECK_MIN}


def reference_summary(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Comparison with the reference dataset (qc.json reference_* keys, `pet --reference-dir`): patients whose R
    moved by more than 2 mm, and patients whose CR residual got worse than the reference R's by more than
    WORSE_TOL_MM (same measure, same PET, only R differs). Informational, no flag."""
    have = [r for r in rows if r.get("reference_change_mean_mm") is not None]
    moved = sorted(((str(r["patient"]), float(r["reference_change_mean_mm"])) for r in have
                    if float(r["reference_change_mean_mm"]) > 2.0), key=lambda t: -t[1])
    worse = []
    for r in have:
        a, b = r.get("residual_cr_mean_mm"), r.get("reference_residual_cr_mean_mm")
        if a is not None and b is not None and float(a) > float(b) + WORSE_TOL_MM:
            worse.append((str(r["patient"]), float(a), float(b)))
    return OrderedDict([("n_compared", len(have)), ("changed_gt_2mm", OrderedDict(moved)),
                        ("worse_tol_mm", WORSE_TOL_MM),
                        ("cr_residual_worse_than_reference", OrderedDict(
                            (p, {"residual_cr_mean_mm": a, "reference_residual_cr_mean_mm": b}) for p, a, b in worse))])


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
    versions = OrderedDict()
    for r in rows:
        k = str(r.get("recipe_version") if r.get("recipe_version") is not None else "unknown")
        versions[k] = versions.get(k, 0) + 1
    summary = OrderedDict([("n_patients", len(rows)), ("n_flagged", len(flagged)), ("recipe_versions", versions),
                           ("thresholds", thr),
                           ("flagged", OrderedDict((str(r["patient"]), r["flags"]) for r in flagged)),
                           ("reference", reference_summary(rows))])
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
    print("qc: %d patients, %d flagged, recipe versions %s -> %s"
          % (len(rows), len(flagged), dict(versions), out))
    for r in flagged:
        print("  FLAG %s: %s" % (r["patient"], ", ".join(r["flags"])))
    ref = summary["reference"]
    if ref["n_compared"]:
        print("reference: %d compared, %d with R change > 2 mm, %d with CR residual worse by > %.1f mm"
              % (ref["n_compared"], len(ref["changed_gt_2mm"]), len(ref["cr_residual_worse_than_reference"]),
                 WORSE_TOL_MM))
        for p, v in ref["changed_gt_2mm"].items():
            print("  CHANGED %s: %.2f mm" % (p, v))
        for p, v in ref["cr_residual_worse_than_reference"].items():
            print("  WORSE %s: CR residual %.2f mm vs reference %.2f mm"
                  % (p, v["residual_cr_mean_mm"], v["reference_residual_cr_mean_mm"]))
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


def fake_ants(R) -> Callable:
    """ants_register(spec, ...) stand-in: every call (head and refinement, any start) returns R (a matrix, or a
    callable spec -> matrix) and writes it as <prefix>0GenericAffine.mat (for tests / selftest)."""
    def ants(spec, threads, ants_bin):
        m = R(spec) if callable(R) else R
        C.write_itk_affine(np.asarray(m, float), str(spec["prefix"]) + "0GenericAffine.mat")
        return C.read_itk_affine(str(spec["prefix"]) + "0GenericAffine.mat")
    return ants


def recipe_with(ants: Callable) -> Callable:
    """process_pet register= argument: register_pet_to_t1 with an injected ants_register stand-in."""
    def register(pid, t1p_dir, native, naff, C_pet, work, threads, ants_bin):
        return register_pet_to_t1(pid, t1p_dir, native, naff, C_pet, work, threads, ants_bin, ants=ants)
    return register


def _com_world(data: np.ndarray, affine) -> np.ndarray:
    w = np.clip(np.asarray(data, np.float64), 0, None)
    idx = np.argwhere(w > 0)
    c = (idx * w[tuple(idx.T)][:, None]).sum(0) / w[tuple(idx.T)].sum()
    return (np.asarray(affine, float) @ np.r_[c, 1.0])[:3]


def _centre_world(shape, affine) -> np.ndarray:
    return (np.asarray(affine, float) @ np.r_[(np.asarray(shape[:3], float) - 1) / 2.0, 1.0])[:3]


def numpy_register(spec: Dict[str, object], threads: int = 1, ants_bin: str = "") -> np.ndarray:
    """ants_register stand-in without ANTs (tests / local selftest): rigid MI (MICost with a smoothed joint
    histogram) between the spec's fixed (inside fixed_mask if given) and moving images, Powell from the spec's init
    (0 image centres, 1 centres of mass, or a .mat), two smoothing levels (4 and 2 mm). Same inputs and output
    convention as ants_register (fixed world -> moving world, <prefix>0GenericAffine.mat)."""
    from scipy import ndimage, optimize
    f, fimg = load_data(str(spec["fixed"]), np.float32)
    m, mimg = load_data(str(spec["moving"]), np.float32)
    faff, maff = np.asarray(fimg.affine, float), np.asarray(mimg.affine, float)
    fm = load_data(str(spec["fixed_mask"]), np.float32)[0] > 0 if spec.get("fixed_mask") else None
    init = spec["init"]
    if isinstance(init, str):
        R0 = C.read_itk_affine(init)
    elif int(init) == 1:
        R0 = _trans(_com_world(m, maff) - _com_world(f, faff))
    else:
        R0 = _trans(_centre_world(m.shape, maff) - _centre_world(f.shape, faff))
    centre = _brain_points(np.ones(f.shape, bool) if fm is None else fm, faff).mean(0)
    p = np.zeros(6)
    for smm, sample in ((4.0, 4.0), (2.0, 3.0)):
        fs = ndimage.gaussian_filter(f, smm / voxel_sizes(faff), mode="nearest")
        ms = ndimage.gaussian_filter(m, smm / voxel_sizes(maff), mode="nearest")
        cost = MICost(fs, faff, fm, ms, maff, sample_mm=sample, hist_sigma=1.0)
        r = optimize.minimize(lambda q: cost(R0 @ rigid_about(q, centre)), p, method="Powell",
                              options={"xtol": 0.05, "ftol": 1e-5, "maxfev": 1500})
        p = np.asarray(r.x, float)
    R = R0 @ rigid_about(p, centre)
    C.write_itk_affine(R, str(spec["prefix"]) + "0GenericAffine.mat")
    return C.read_itk_affine(str(spec["prefix"]) + "0GenericAffine.mat")


def _ell(a: np.ndarray, c, s) -> np.ndarray:
    return (((a - np.asarray(c, float)) / np.asarray(s, float)) ** 2).sum(-1) <= 1.0


PHANTOM_T1 = {2: 1.0, 3: 0.55, 4: 0.15, 43: 0.15, 7: 0.95, 8: 0.65, 10: 0.8, 49: 0.8, 11: 0.7, 16: 0.9, 17: 0.6}
PHANTOM_PET = {2: 0.45, 3: 1.0, 4: 0.1, 43: 0.1, 7: 0.4, 8: 0.7, 10: 0.9, 49: 0.9, 11: 0.8, 16: 0.55, 17: 1.1}
PHANTOM_BRAIN_ZMIN = -46.0       # inferior end of the phantom brain (brainstem), anatomy mm


def phantom(a: np.ndarray):
    """Analytic head phantom at anatomy points a [..., 3] (mm, z superior): SynthSeg-like labels (cerebral WM /
    cortex, ventricles, thalami, caudate, hippocampus, cerebellum, brainstem), whole-head T1 (brain, CSF, skull,
    bright scalp, neck) and tau-like PET (cortex hot, WM low, hot extracerebral signal at the skull base and the
    right temporal meninges). Left/right asymmetric so that every rotation is observable."""
    lab = np.zeros(a.shape[:-1], np.int32)
    cer = _ell(a, (0, 0, 0), (36, 44, 32))
    cbl = _ell(a, (0, -30, -24), (24, 12, 10))
    lab[_ell(a, (0, -12, -30), (7, 8, 16))] = 16
    lab[cbl] = 8
    lab[cbl & _ell(a, (0, -30, -24), (12, 6, 5))] = 7
    lab[cer] = 3
    lab[cer & _ell(a, (0, 0, 2), (29, 36, 24))] = 2
    for lid, c, s in ((10, (-10, -4, 0), (6, 7, 5)), (49, (11, -3, 1), (5, 6, 5)), (11, (-9, 10, 8), (3, 6, 4)),
                      (4, (-6, 4, 8), (4, 13, 6)), (43, (6, 6, 7), (3, 10, 5)), (17, (-22, -12, -12), (4, 9, 4))):
        lab[_ell(a, c, s)] = lid
    brain = lab > 0
    csf = _ell(a, (0, -6, -6), (41, 51, 42)) & ~brain
    skull = _ell(a, (0, -6, -6), (45, 55, 46)) & ~brain & ~csf
    scalp = _ell(a, (0, -6, -6), (50, 60, 51)) & ~brain & ~csf & ~skull
    neck = ((np.hypot(a[..., 0], a[..., 1] + 12) <= 28) & (a[..., 2] < -40) & (a[..., 2] > -95)
            & ~brain & ~csf & ~skull & ~scalp)
    t1 = np.zeros(lab.shape, np.float32)
    pet = np.zeros(lab.shape, np.float32)
    for k, v in PHANTOM_T1.items():
        t1[lab == k] = v
    for k, v in PHANTOM_PET.items():
        pet[lab == k] = v
    for m, vt, vp in ((csf, 0.1, 0.15), (skull, 0.05, 0.3), (scalp, 0.85, 0.35), (neck, 0.6, 0.4)):
        t1[m] = vt
        pet[m] = vp
    pet[(_ell(a, (0, -5, -38), (26, 22, 7)) | _ell(a, (40, -8, -14), (7, 12, 9))) & ~brain] = 2.2
    return lab, t1, pet


def build_phantom(root: str, pid: str = "900_S_0001", spacing: float = 2.0, pet_spacing=(2.5, 2.5, 2.5),
                  pet_noise: float = 0.04, truncate_mm: float = 25.0, rot_deg=(-7.0, 4.0, 9.0),
                  t_pet=(-12.0, 25.0, -30.0), pet_sigma_mm: float = 2.5, mask_shift_mm: float = 0.0,
                  seed: int = 0) -> Dict[str, object]:
    """Synthetic patient for the registration recipes, same file layout as build_synthetic: whole-head raw T1
    (raw world = anatomy + t_raw), T1proc (skull-stripped, centroid world, `spacing` grid) + SynthSeg labels,
    T1-MNI pipeline output (A_T1 = integer voxel shift), native static PET (scanner world = Rot(rot_deg) anatomy +
    t_pet, `pet_spacing` grid, Gaussian PET resolution sigma pet_sigma_mm, noise sd pet_noise) and PETproc built
    like the adni_tau_pet pipeline from a PET brain mask that misses the inferior `truncate_mm` of the brain and is
    displaced `mask_shift_mm` superiorly (a misplaced SynthStrip mask, cf. 023_S_6399: inferior 25 mm missing).
    Returns the layout, the true R (T1proc world -> PETproc world) and brain points."""
    from scipy import ndimage
    rng = np.random.RandomState(seed)
    t1p_root, t1m_root, petp_root = (os.path.join(root, n) for n in ("t1", "t1_mni", "pet"))
    # whole-head raw T1; brain centroid in anatomy coordinates = the pipeline's SynthStrip-mask centroid
    t_raw = np.array([6.0, -14.0, 22.0])
    lo_a, hi_a = np.array([-54.0, -70.0, -98.0]), np.array([54.0, 56.0, 54.0])
    rshape = tuple(int(n) for n in np.floor((hi_a - lo_a) / spacing) + 1)
    aff_a = np.diag([spacing, spacing, spacing, 1.0])
    aff_a[:3, 3] = lo_a
    raw_aff = _trans(t_raw) @ aff_a
    a_raw = _world(rshape, aff_a)
    lab_raw, t1_raw, _ = phantom(a_raw)
    c_a = a_raw[lab_raw > 0].mean(0)
    t1_raw = t1_raw + 0.02 * rng.randn(*rshape).astype(np.float32)
    C_t1 = _trans(-(c_a + t_raw))
    raw_path = os.path.join(root, "raw", pid, "t1_raw.nii.gz")
    save_like(t1_raw, raw_aff, raw_path, np.float32)
    # T1proc on the target grid (T1proc world x = anatomy - c_a)
    pshape = (int(round(96 / spacing)), int(round(112 / spacing)), int(round(104 / spacing)))
    paff = _grid_affine(pshape, spacing)
    lab, t1, _ = phantom(_world(pshape, paff) + c_a)
    t1 = (t1 * (lab > 0) + 0.01 * rng.rand(*pshape) * (lab > 0)).astype(np.float32)
    d = os.path.join(t1p_root, pid + T1_SUFFIX)
    os.makedirs(d)
    save_like(t1, paff, os.path.join(d, "image.nii.gz"), np.float32)
    save_like(lab, paff, os.path.join(d, "labels_synthseg.nii.gz"), np.uint16)
    write_matrix_txt(C_t1, os.path.join(d, "affine_to_template_world.txt"))
    _write_json({"status": "completed", "row": {"subject": pid, "image_path": raw_path},
                 "registration": {"backend": "centroid", "transform": "translation"}}, os.path.join(d, "meta.json"))
    # T1-MNI pipeline output
    tshape = tuple(int(n) - 4 for n in pshape)
    taff = _grid_affine(tshape, spacing)
    A_T1 = _trans([spacing, -spacing, 2 * spacing])
    m = os.path.join(t1m_root, pid + T1_SUFFIX)
    os.makedirs(m)
    C.write_itk_affine(A_T1, os.path.join(m, "affine_to_template.mat"))
    save_like(resample_world(t1, np.linalg.inv(A_T1) @ paff, tshape, taff, 1), taff, os.path.join(m, "image.nii.gz"),
              np.float32)
    _write_json({"status": "completed", "row": {"subject": pid}}, os.path.join(m, "meta.json"))
    # native PET: scanner world p = Rot a + t_pet, axis-aligned grid around the head
    Rp = _rot(2, rot_deg[2]) @ _rot(1, rot_deg[1]) @ _rot(0, rot_deg[0])
    t_pet = np.asarray(t_pet, float)
    sp = np.asarray(pet_spacing, float)
    hc = (Rp @ np.r_[0.0, -6.0, -20.0, 1.0])[:3] + t_pet
    half = np.array([66.0, 66.0, 82.0])
    nshape = tuple(int(n) for n in np.floor(2 * half / sp) + 1)
    naff = np.diag(np.r_[sp, 1.0])
    naff[:3, 3] = hc - half
    pn = _world(nshape, naff)
    Rinv = np.linalg.inv(Rp)
    a_n = (pn - t_pet) @ Rinv[:3, :3].T
    lab_n, _, pet = phantom(a_n)
    pet = ndimage.gaussian_filter(pet, pet_sigma_mm / sp, mode="nearest")
    native = (pet + pet_noise * rng.randn(*nshape)).astype(np.float32)
    ndir = os.path.join(root, "static", pid)
    os.makedirs(ndir)
    native_path = os.path.join(ndir, "pet_bl.nii.gz")
    save_like(native, naff, native_path, np.float32)
    # PETproc: truncated PET brain mask (inferior truncate_mm missing), centroid translation, p99.5, mask
    if mask_shift_mm:
        lab_m, _, _ = phantom(a_n - np.array([0.0, 0.0, mask_shift_mm]))
    else:
        lab_m = lab_n
    pmask = (lab_m > 0) & (a_n[..., 2] > PHANTOM_BRAIN_ZMIN + truncate_mm)
    C_pet = _trans(-pn[pmask].mean(0))
    moved_aff = C_pet @ naff
    petp = resample_world(native * pmask, moved_aff, pshape, paff, order=1)
    pm = resample_labels_nearest(pmask.astype(np.float32), moved_aff, pshape, paff) > 0
    petp, _ = normalize_intensity(petp, pm, 99.5, None)
    pp = os.path.join(petp_root, "%s_bl%s" % (pid, PET_SUFFIX))
    os.makedirs(pp)
    save_like(petp, paff, os.path.join(pp, "image.nii.gz"), np.float32)
    write_matrix_txt(C_pet, os.path.join(pp, "affine_to_template_world.txt"))
    _write_json({"status": "completed", "row": {"subject": pid + "_bl", "image_path": native_path},
                 "registration": {"backend": "centroid", "transform": "translation"}}, os.path.join(pp, "meta.json"))
    R = C_pet @ _trans(t_pet) @ Rp @ _trans(c_a)
    return {"t1_processed": t1p_root, "t1_mni": t1m_root, "pet_processed": petp_root, "pid": pid, "A_T1": A_T1,
            "R": R, "C_pet": C_pet, "C_t1": C_t1, "native_path": native_path, "raw_t1": raw_path,
            "brain_points": _brain_points(lab > 0, paff, 5000)}


def registration_error_mm(R_est: np.ndarray, s: Dict[str, object]) -> float:
    """Mean displacement (mm) over the phantom brain between an estimated and the true R."""
    return C.displacement_stats(np.linalg.inv(s["R"]) @ np.asarray(R_est, float), s["brain_points"])["mean_mm"]


def legacy_spec(s: Dict[str, object], work: str) -> Dict[str, object]:
    """Recipe-1 registration of a phantom as an ants_register / numpy_register spec (T1proc vs SynthStrip-masked
    PETproc, no masks, init image centres = identity on the shared grid, recipe-1 schedule)."""
    spec = OrderedDict([("patient", s["pid"]), ("stage", "legacy"), ("start", "centres"),
                        ("fixed", os.path.join(s["t1_processed"], s["pid"] + T1_SUFFIX, "image.nii.gz")),
                        ("moving", os.path.join(s["pet_processed"], "%s_bl%s" % (s["pid"], PET_SUFFIX),
                                                "image.nii.gz")),
                        ("prefix", os.path.join(work, "legacy_")), ("init", 0), ("fixed_mask", None)])
    spec.update(REFINE_SCHEDULE)
    return spec


def phantom_recipe_errors(tmp: str, ants: Callable, **kw) -> Dict[str, object]:
    """Recipe 1 and recipe 2 on one phantom with the given ants_register (real or stand-in): errors (mm) of the
    legacy R, the recipe-2 R and of every recipe-2 candidate, plus the chosen start."""
    s = build_phantom(tmp, **kw)
    work = os.path.join(tmp, "work")
    os.makedirs(work)
    legacy = ants(legacy_spec(s, work), 1, "")
    t1p_dir = os.path.join(s["t1_processed"], s["pid"] + T1_SUFFIX)
    native, nimg = load_data(s["native_path"], np.float32)
    _, R, rec = register_pet_to_t1(s["pid"], t1p_dir, native, nimg.affine, s["C_pet"], work, 1, "", ants=ants)
    return {"layout": s, "legacy_mm": registration_error_mm(legacy, s), "recipe_mm": registration_error_mm(R, s),
            "identity_mm": registration_error_mm(np.eye(4), s), "chosen_start": rec["chosen_start"],
            "candidates_mm": OrderedDict((c["start"], registration_error_mm(np.asarray(c["R"]), s))
                                         for c in rec["candidates"]),
            "head_mm": OrderedDict((k, registration_error_mm(np.asarray(v["R"]), s)) for k, v in rec["head"].items()),
            "record": rec}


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
    # "raw" whole-head T1 (recipe 2 head stage): same array, raw world = inv(C_t1) T1proc world
    C_t1 = _trans([-2.0, 1.5, 0.5])
    raw_path = os.path.join(root, "raw", pid, "t1_raw.nii.gz")
    save_like(t1, np.linalg.inv(C_t1) @ paff, raw_path, np.float32)
    write_matrix_txt(C_t1, os.path.join(d, "affine_to_template_world.txt"))
    _write_json({"status": "completed", "row": {"subject": pid, "image_path": raw_path}}, os.path.join(d, "meta.json"))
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
    rec = process_pet(s["pid"], a, register=recipe_with(fake_ants(s["R"])), apply=fake_apply,
                      residual=fake_residual(), return_arrays=True)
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
    rec = process_pet(s["pid"], a, register=recipe_with(fake_ants(s["R"])), apply=fake_apply,
                      residual=fake_residual())
    return rec["qc"]["ants_e2e_ncc"], legacy_check_ncc(s["pid"], a, apply=fake_apply)


def check_itk_roundtrip(tmp: str) -> float:
    """(iii) read_itk_affine(write_itk_affine(X)) == X."""
    X = _trans([3.0, -2.0, 7.5]) @ _rot(0, 12.0) @ _rot(2, -7.0)
    X[:3, :3] = X[:3, :3] @ np.array([[1.05, 0.02, 0.0], [0.0, 0.97, 0.01], [0.03, 0.0, 1.02]])
    p = os.path.join(tmp, "x.mat")
    C.write_itk_affine(X, p)
    return float(np.abs(C.read_itk_affine(p) - X).max())


PHANTOM_FAIL_KW = {"mask_shift_mm": 8.0, "truncate_mm": 25.0}   # PET mask 8 mm too high + inferior 25 mm missing
LEGACY_FAIL_MM = 4.0      # selftest / tests: the recipe-1 error on that phantom must exceed this
RECIPE_TOL_MM = 1.5       # ... and the recipe-2 error must stay below this (phantom: mean over the brain)


def check_recipe_phantom(tmp: str, ants: Callable = None, **kw) -> Dict[str, object]:
    """(v) / (A1): recipe 1 vs recipe 2 on the failing phantom (PHANTOM_FAIL_KW + kw), errors in mm."""
    args = dict(PHANTOM_FAIL_KW)
    args.update(kw)
    return phantom_recipe_errors(tmp, ants or numpy_register, **args)


def check_cr_residual(tmp: str) -> Dict[str, float]:
    """(vi): CR residual of the phantom PET composed with the true R (expected ~0) and with R x E (E = 3 deg + 4 mm
    error in T1proc space; expected Q = inv(A_T1) inv(E) A_T1): mean errors over the T1-MNI brain (mm)."""
    s = build_phantom(tmp)
    finish_t1(s["pid"], s["t1_processed"], s["t1_mni"])
    t1m_dir = os.path.join(s["t1_mni"], s["pid"] + T1_SUFFIX)
    E = _trans([1.0, -2.5, 3.0]) @ _rot(0, 3.0)
    out = {}
    for name, R, want in (("true", s["R"], np.eye(4)),
                          ("offset", s["R"] @ E, np.linalg.inv(s["A_T1"]) @ np.linalg.inv(E) @ s["A_T1"])):
        d = compose_and_resample(s["native_path"], t1m_dir, s["A_T1"], R, s["C_pet"])
        cr = cr_residual(d["res"], d["taff"], d["t18"], d["mask"])
        pts = _brain_points(d["mask"], d["taff"], 5000)
        out[name] = C.displacement_stats(np.linalg.inv(want) @ cr["Q"], pts)["mean_mm"]
        out[name + "_offset_mm"] = C.displacement_stats(want, pts)["mean_mm"]
    return out


def check_ants_pipeline(tmp: str, ants_bin: str, threads: int) -> Dict[str, object]:
    """(A2): the whole `pet` step with the real ANTs (recipe 2, end-to-end check, residual) on the failing phantom."""
    s = build_phantom(tmp, spacing=1.5, **PHANTOM_FAIL_KW)
    finish_t1(s["pid"], s["t1_processed"], s["t1_mni"])
    a = pet_args(s["t1_processed"], s["t1_mni"], s["pet_processed"], os.path.join(tmp, "pet_mni"), threads=threads,
                 ants_bin=ants_bin)
    rec = process_pet(s["pid"], a)
    return {"qc": rec["qc"], "meta": rec["meta"], "error_mm": registration_error_mm(
        np.asarray(rec["meta"]["matrices"]["R"]), s)}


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
        r = check_recipe_phantom(os.path.join(tmp, "v"))
        good = r["legacy_mm"] > LEGACY_FAIL_MM and r["recipe_mm"] < RECIPE_TOL_MM
        ok &= good
        print("%s (v) phantom with a misplaced PET mask, numpy registration stand-in: recipe 1 error %.2f mm "
              "(> %g), recipe 2 error %.2f mm (< %g; start %s)"
              % ("PASS" if good else "FAIL", r["legacy_mm"], LEGACY_FAIL_MM, r["recipe_mm"], RECIPE_TOL_MM,
                 r["chosen_start"]))
        e = check_cr_residual(os.path.join(tmp, "vi"))
        good = e["true"] < 0.7 and e["offset"] < 1.0 and e["offset_offset_mm"] > 3.0
        ok &= good
        print("%s (vi) CR residual on the phantom: error %.2f mm with the true R (< 0.7), %.2f mm for a known "
              "%.2f mm offset (< 1.0)" % ("PASS" if good else "FAIL", e["true"], e["offset"], e["offset_offset_mm"]))
        if a.ants:
            ants_bin = C.default_ants_bin() if a.ants_bin is None else a.ants_bin
            print("ANTs parts (ants bin '%s', %d threads):" % (ants_bin or "PATH", a.threads), flush=True)

            def real(spec, threads, _bin):
                return ants_register(spec, a.threads, ants_bin)

            for name, kw in (("2.5 mm PET", {}), ("1.25 mm noisy PET (smoothing)",
                                                  {"pet_spacing": (1.25, 1.25, 2.5), "pet_noise": 0.35})):
                r = check_recipe_phantom(os.path.join(tmp, "A1_%d" % len(name)), ants=real, spacing=1.5, **kw)
                heads = max(r["head_mm"].values())
                hstarts = max(v for k, v in r["candidates_mm"].items() if k.startswith("head_"))
                smooth = r["record"]["pet_smoothing_sigma_vox"] is not None
                good = (r["recipe_mm"] < RECIPE_TOL_MM and heads < 2.0 and hstarts < 2.0
                        and smooth == ("pet_spacing" in kw))
                ok &= good
                print("%s (A1) ANTs recipe 2, %s: error %.2f mm (< %g), head results max %.2f mm (< 2), refinements "
                      "of head starts max %.2f mm (< 2: .mat init collapsed into the output), smoothing %s; "
                      "recipe 1 error %.2f mm (info), start %s, all candidates %s"
                      % ("PASS" if good else "FAIL", name, r["recipe_mm"], RECIPE_TOL_MM, heads, hstarts,
                         "on" if smooth else "off", r["legacy_mm"], r["chosen_start"],
                         {k: round(v, 2) for k, v in r["candidates_mm"].items()}), flush=True)
            p = check_ants_pipeline(os.path.join(tmp, "A2"), ants_bin, a.threads)
            q = p["qc"]
            good = (p["error_mm"] < RECIPE_TOL_MM and q["ants_e2e_ncc"] >= FLAG_E2E_NCC
                    and q["residual_mean_mm"] < RECIPE_TOL_MM and q["residual_cr_mean_mm"] is not None
                    and q["residual_cr_mean_mm"] < RECIPE_TOL_MM and q["recipe_version"] == RECIPE_VERSION
                    and p["meta"]["recipe"]["version"] == RECIPE_VERSION)
            ok &= good
            print("%s (A2) ANTs pet step on the phantom: R error %.2f mm, e2e NCC %.6f (>= %g), ANTs residual %.2f mm, "
                  "CR residual %.2f mm (each < %g), mask Dice %.3f, recipe %s"
                  % ("PASS" if good else "FAIL", p["error_mm"], q["ants_e2e_ncc"], FLAG_E2E_NCC,
                     q["residual_mean_mm"], q["residual_cr_mean_mm"] or float("nan"), RECIPE_TOL_MM, q["mask_dice"],
                     q["recipe_version"]), flush=True)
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
    s.add_argument("--reference-dir", default=None,
                   help="READ-ONLY earlier PET-MNI dataset (e.g. data/processed/adni_tau_pet_mni): qc.json gets the "
                        "change of R vs its R and the CR residual of its R; must differ from --out-dir")
    s.add_argument("--dataset", default=None, help="meta.json row.dataset (default: the --out-dir folder name)")
    _chunk(s)
    s.set_defaults(func=cmd_pet)
    s = sub.add_parser("pet-copy", help="copy completed patients of a reference PET-MNI dataset unchanged into a new "
                                        "output folder (option 'flagged only')")
    s.add_argument("--reference-dir", required=True,
                   help="READ-ONLY source dataset, e.g. data/processed/adni_tau_pet_mni")
    s.add_argument("--out-dir", required=True, help="new dataset, e.g. data/processed/adni_tau_pet_mni_v2")
    s.add_argument("--exclude", nargs="*", default=None,
                   help="patient ids never copied (space or comma list): the ones re-registered with recipe %d"
                        % RECIPE_VERSION)
    s.add_argument("--dataset", default=None, help="meta.json row.dataset (default: the --out-dir folder name)")
    _chunk(s)
    s.set_defaults(func=cmd_pet_copy)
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
    s = sub.add_parser("selftest", help="synthetic checks: local parts without ANTs; --ants adds the real ANTs calls")
    s.add_argument("--ants", action="store_true",
                   help="also run the recipe-2 registration, the end-to-end check and the residual with the real "
                        "ANTs on a synthetic head phantom (cluster; needs ANTs 2.4.4)")
    s.add_argument("--ants-bin", default=None, help="ANTs bin folder (default: Martinos ANTs 2.4.4 or $ANTS_BIN)")
    s.add_argument("--threads", type=int, default=2)
    s.set_defaults(func=cmd_selftest)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
