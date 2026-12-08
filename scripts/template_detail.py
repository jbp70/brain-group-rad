#!/usr/bin/env python3
"""Sharpness and fake-sharpness monitors of group templates (learned-template design 10, D6).

  python scripts/template_detail.py --processed-dir P --atlas-seg S --atlas NAME=PATH [...]
                                    [--eval-summary NAME=SUMMARY_JSON ...] [--stats template_stats.npz]
                                    [--spectrum-subjects 20] [--label-name dkt31aseg] --out O

All atlases of one call share the segmentation S (they must live in the same atlas space, e.g.
an arm's atlas_mean / atlas_jacw / atlas_learned; run one call per method for methods with their
own space, e.g. ANTs, MultiMorph). --eval-summary NAME=PATH adds the atlas of an
`evaluation run` summary.json (its 'atlas' entry) and, if --atlas-seg is not given, takes S from
its 'atlas_seg' entry. Per atlas T:

* mean |grad T| (np.gradient magnitude) per region of scripts/atlas_sharpness_decomp.py (all,
  edge3, wm, cortex, deep_gm, ventricles, cerebellum; coarse classes of S);
* radial power spectrum of T relative to the mean native spectrum (the first --spectrum-subjects
  processed images of P, sorted) in the bands 0.10-0.20 and 0.20-0.30 cycles/mm
  (atlas_sharpness_decomp.radial_power / band_power; 1 mm grid);
* atlas sulcal-CSF fraction with scripts/moved_detail.py's definitions (cortical labels 1000-2999
  dilated 2 voxels, restricted to T > 0; CSF = T < 0.3) and its ratio to the mean native fraction
  of the same native subjects (their own labels, image > 0);
* with --stats (a predict.py template_stats.npz in T's space): the fraction of atlas-mask voxels
  (support >= 0.5) with T outside [M - 2.5 SD, M + 2.5 SD] (overshoot_frac), the number of
  negative voxels of T, and once per call Delta RMS / RMS relative to s / max |Delta| from the
  atlas_delta.nii.gz next to the stats file (if present);
* contrast (rec['contrast']): wm_cortex = |mean T over the wm region - mean T over the cortex
  region| (the coarse regions above, edge3 excluded; atlas-sharpness notes section 8) and
  p90_p10 = 90th - 10th percentile of T inside S > 0; contrast-normalised sharpness
  rec['grad_norm'][<contrast>] = {all, cortex: mean |grad T| of the region / contrast} (NaN when
  the contrast is <= 0). p90_p10 is the modality-agnostic contrast used for PET (tau PET
  cortex-WM contrast is small and pathology dependent); wm_cortex is reported alongside.

Outputs in O: summary.json and table.csv (one row per atlas; the contrast columns
contrast_wm_cortex, contrast_p90_p10, gradn_wmc_all, gradn_wmc_cortex, gradn_p9010_all,
gradn_p9010_cortex come after the earlier columns). Exit 1 with the path when a file is
missing, 2 for a bad argument (NAME=PATH syntax, shape mismatch). Python 3.8, numpy / scipy /
nibabel; the region and spectrum helpers are loaded from the two scripts with importlib.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from evaluation import atlas_stats as AS  # noqa: E402
from evaluation.evaluate import find_subjects  # noqa: E402

BANDS = ((0.10, 0.20), (0.20, 0.30))
CSF_THR = 0.3
CSF_DILATE = 2
OVERSHOOT_SD = 2.5


def _load_script(name):
    spec = importlib.util.spec_from_file_location("_lt_" + name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ASD = _load_script("atlas_sharpness_decomp")
MD = _load_script("moved_detail")


def load_volume(path, dtype=np.float32):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    a = np.asanyarray(nib.load(path).dataobj, dtype=dtype)
    return a.reshape(a.shape[:3])


def grad_mag(vol):
    g = np.gradient(np.asarray(vol, np.float32))
    return np.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])


def csf_fraction(img, lab):
    """moved_detail.py definition: cortex labels dilated 2 voxels within img > 0, CSF = img < 0.3."""
    cm = MD.cortex_mask(np.asarray(lab).astype(np.int32), CSF_DILATE) & (img > 0)
    n = int(cm.sum())
    return float(np.sum(cm & (img < CSF_THR)) / n) if n else float("nan")


def contrast(T, regions, seg):
    """{wm_cortex, p90_p10} of atlas T (module docstring); NaN for an empty region."""
    flat = np.asarray(T, np.float64).ravel()
    wm, cx = regions["wm"], regions["cortex"]
    wmc = float(abs(flat[wm].mean() - flat[cx].mean())) if wm.size and cx.size else float("nan")
    v = np.asarray(T, np.float64)[np.asarray(seg) > 0]
    p = float(np.percentile(v, 90) - np.percentile(v, 10)) if v.size else float("nan")
    return {"wm_cortex": wmc, "p90_p10": p}


def grad_normalised(grad, con):
    """{contrast: {all, cortex: grad / contrast}}; NaN when the contrast is <= 0 or not finite."""
    out = {}
    for k, c in con.items():
        ok = np.isfinite(c) and c > 0
        out[k] = {r: (grad[r] / c if ok else float("nan")) for r in ("all", "cortex")}
    return out


def band_key(b):
    return "%.2f-%.2f" % b


def parse_named(items, what):
    out = []
    for it in items or []:
        if "=" not in it:
            raise ValueError("--%s needs NAME=PATH, got %r" % (what, it))
        name, path = it.split("=", 1)
        if not name or not path:
            raise ValueError("--%s needs NAME=PATH, got %r" % (what, it))
        out.append((name, path))
    return out


def native_reference(subs, shape, k):
    """Mean native radial spectrum and sulcal-CSF fraction of the first k subjects."""
    spec, csf = None, []
    used = subs[:max(1, k)]
    for s in used:
        img = load_volume(s["image"])
        if img.shape != shape:
            raise ValueError("%s: image shape %s != atlas grid %s" % (s["image"], img.shape, shape))
        lab = load_volume(s["labels"], np.int32)
        p = ASD.radial_power(img)
        spec = p if spec is None else spec + p
        csf.append(csf_fraction(img, lab))
    return spec / float(len(used)), float(np.nanmean(csf)), [s["subject"] for s in used]


def run(a):
    atlases = parse_named(a.atlas, "atlas")
    seg_path = a.atlas_seg
    for name, sp in parse_named(a.eval_summary, "eval-summary"):
        if not os.path.isfile(sp):
            raise FileNotFoundError(sp)
        with open(sp) as f:
            s = json.load(f)
        atlases.append((name, s.get("atlas") or ""))
        if not seg_path:
            seg_path = s.get("atlas_seg")
    if not atlases:
        raise ValueError("no atlas given (--atlas / --eval-summary)")
    if not seg_path:
        raise ValueError("no atlas segmentation (--atlas-seg or an --eval-summary with atlas_seg)")
    seg = load_volume(seg_path, np.int32)
    shape = seg.shape
    regions = ASD.region_index(ASD.coarse(seg))
    ASD.G["spec"] = ASD.spectrum_setup(shape)
    subs = find_subjects(a.processed_dir, a.label_name, a.subjects_file)
    nspec, ncsf, nsubs = native_reference(subs, shape, a.spectrum_subjects)
    stats, delta = None, None
    if a.stats:
        if not os.path.isfile(a.stats):
            raise FileNotFoundError(a.stats)
        with np.load(a.stats) as z:
            sums = {k: np.asarray(z[k], np.float64) for k in AS.SUM_KEYS}
            n = int(z["n"])
            s_scale = float(z["s"]) if "s" in z.files else None
        stats = AS.stats_from_sums(sums["S_wW"], sums["S_w"], sums["S_W"], sums["S_WW"], sums["S_l"], sums["S_c"], n)
        if stats["M"].shape != shape:
            raise ValueError("--stats grid %s != atlas segmentation grid %s" % (stats["M"].shape, shape))
        dpath = os.path.join(os.path.dirname(os.path.abspath(a.stats)), "atlas_delta.nii.gz")
        if os.path.isfile(dpath):
            D = load_volume(dpath)
            m = stats["mask"]
            rms = float(np.sqrt(np.mean(np.square(D[m])))) if m.any() else 0.0
            delta = {"path": dpath, "rms": rms, "rms_rel": rms / s_scale if s_scale else None,
                     "max_abs": float(np.max(np.abs(D)))}
    res = {"processed_dir": os.path.abspath(a.processed_dir), "atlas_seg": os.path.abspath(seg_path),
           "regions": list(regions), "bands_cyc_per_mm": [list(b) for b in BANDS],
           "native": {"subjects": nsubs, "csf_frac": ncsf,
                      "band_power": {band_key(b): ASD.band_power(nspec, *b) for b in BANDS}},
           "stats": os.path.abspath(a.stats) if a.stats else None, "delta": delta, "atlases": {}}
    rows = []
    for name, path in atlases:
        T = load_volume(path)
        if T.shape != shape:
            raise ValueError("%s: atlas shape %s != atlas segmentation grid %s" % (path, T.shape, shape))
        g = grad_mag(T)
        grad = {r: (float(g.ravel()[idx].mean()) if idx.size else float("nan")) for r, idx in regions.items()}
        p = ASD.radial_power(T)
        band = {band_key(b): ASD.band_power(p, *b) / max(ASD.band_power(nspec, *b), 1e-30) for b in BANDS}
        csf = csf_fraction(T, seg)
        rec = {"path": os.path.abspath(path), "grad": grad, "band_ratio_vs_native": band, "csf_frac": csf,
               "csf_frac_ratio_vs_native": csf / ncsf if ncsf > 0 else float("nan"),
               "negative_voxels": int(np.count_nonzero(T < 0))}
        if stats is not None:
            m = stats["mask"]
            lo, hi = stats["M"] - OVERSHOOT_SD * stats["SD"], stats["M"] + OVERSHOOT_SD * stats["SD"]
            out = (T < lo) | (T > hi)
            rec["overshoot_frac"] = float(np.mean(out[m])) if m.any() else float("nan")
        con = contrast(T, regions, seg)
        gn = grad_normalised(grad, con)
        rec["contrast"] = con
        rec["grad_norm"] = gn
        res["atlases"][name] = rec
        row = {"name": name}
        row.update({"grad_%s" % r: v for r, v in grad.items()})
        row.update({"band_%s" % k: v for k, v in band.items()})
        row.update(csf_frac=csf, csf_frac_ratio=rec["csf_frac_ratio_vs_native"],
                   negative_voxels=rec["negative_voxels"], overshoot_frac=rec.get("overshoot_frac", ""))
        row.update(contrast_wm_cortex=con["wm_cortex"], contrast_p90_p10=con["p90_p10"],
                   gradn_wmc_all=gn["wm_cortex"]["all"], gradn_wmc_cortex=gn["wm_cortex"]["cortex"],
                   gradn_p9010_all=gn["p90_p10"]["all"], gradn_p9010_cortex=gn["p90_p10"]["cortex"])
        rows.append(row)
        print("%-28s cortex |grad| %.4f  band %s  csf %.3f (x%.2f native)%s" % (
            name, grad.get("cortex", float("nan")), " ".join("%s %.3f" % kv for kv in band.items()), csf,
            rec["csf_frac_ratio_vs_native"],
            "  overshoot %.4f" % rec["overshoot_frac"] if "overshoot_frac" in rec else ""), flush=True)
        print("%-28s contrast wm-cortex %.4f p90-p10 %.4f  cortex |grad| / contrast %.4f / %.4f" % (
            "", con["wm_cortex"], con["p90_p10"], gn["wm_cortex"]["cortex"], gn["p90_p10"]["cortex"]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if delta:
        print("delta: rms %.4g (rel %s), max %.4g" % (delta["rms"], delta["rms_rel"], delta["max_abs"]))
    print("wrote %s" % a.out)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--processed-dir", required=True)
    p.add_argument("--atlas-seg", default=None, help="atlas segmentation (regions) of the atlases' space")
    p.add_argument("--atlas", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--eval-summary", action="append", default=[], metavar="NAME=SUMMARY_JSON",
                   help="add the atlas of an evaluation summary.json (and its atlas_seg if --atlas-seg is unset)")
    p.add_argument("--stats", default=None, help="template_stats.npz of the atlases' group (fake-sharpness monitors)")
    p.add_argument("--spectrum-subjects", type=int, default=20, help="native subjects of the reference (default 20)")
    p.add_argument("--subjects-file", default=None)
    p.add_argument("--label-name", default="dkt31aseg")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        return run(a)
    except FileNotFoundError as e:
        msg = str(e.args[0]) if e.args else str(e)
        print("ERROR: %s" % (msg if msg.startswith("missing") else "missing file " + msg), file=sys.stderr)
        return 1
    except ValueError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
