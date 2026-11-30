"""Why does a groupwise atlas look blurry? Decompose its sharpness per method (CPU, numpy/scipy).

Every atlas here is the voxelwise mean of the subjects warped into the method's central space
(linear interpolation). Its edge strength is the product of

    native sharpness  x  volume weighting  x  stretch  x  interpolation  x  agreement

measured per subject i on the atlas grid (phi_i(x) = x + fwd_i(x): atlas -> subject):

  native   S_i  = mean |grad I_i| over subject i's own brain mask (subject grid, no warp)
  g_s(x)        = (grad I_i)(phi_i(x))           subject gradient sampled at the matching point
                                                 (cubic B-spline, so ~no interpolation loss)
  g_t(x)        = D phi_i(x)^T g_s(x)            chain rule: the gradient I_i o phi_i would have
                                                 without any resampling blur
  M1, M3        = I_i o phi_i with trilinear / cubic B-spline interpolation

  volume   V = mean|g_s| / S_i      which anatomy fills the atlas (an atlas that gives more voxels
                                    to flat tissue has a lower mean gradient)
  stretch  T = mean|g_t| / mean|g_s|  local expansion (det D phi < 1) spreads edges out
  interp   B = mean|grad M1| / mean|g_t|  trilinear resampling at fractional offsets (low-pass)
  agree    R = mean|grad atlas| / mean_i mean|grad M1_i|  edge alignment across subjects

so mean|grad M1_i| = S_i V T B (exact, per region) and mean|grad atlas| = <S V T B> R.
Also: edge-orientation coherence |sum_i g_t,i| / sum_i |g_t,i| (alignment of edges, free of
interpolation), log-Jacobian statistics (incl. the |g_s|-weighted mean: do we expand edges?),
tissue volumes of the atlas vs the mean native volume, the atlas rebuilt with cubic
interpolation (A3), and radial power spectra (atlas, mean single warped image, mean native image).

Usage (inside tf10_nv.sif, repo root as cwd):
  python scripts/atlas_sharpness_decomp.py run --processed-dir <mindboggle> --name ours \
      --eval-summary results/eval_mindboggle/<method>/summary.json --out <dir> --workers 16
  python scripts/atlas_sharpness_decomp.py run ... --name identity --identity
  python scripts/atlas_sharpness_decomp.py report --out <dir>
  python scripts/atlas_sharpness_decomp.py selftest
Outputs per method in <out>/<name>/: summary.json, atlas_lin.nii.gz (rebuilt, = method atlas up to
float error), atlas_cubic.nii.gz, sd_lin.nii.gz, coherence.nii.gz, interp_factor.nii.gz,
mean_logjac.nii.gz. `report` writes <out>/compare.md and <out>/spectra.png.
Python 3.8 / numpy 1.21 / scipy 1.4 compatible.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from collections import OrderedDict

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import fields as F  # noqa: E402

DEEP_GM = [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]
CLASSES = OrderedDict([("wm", 1), ("cortex", 2), ("deep_gm", 3), ("ventricles", 4), ("cerebellum", 5),
                       ("other", 6)])
REGIONS = ["all", "edge3", "wm", "cortex", "deep_gm", "ventricles", "cerebellum"]
SPEC_BIN = 0.01  # cycles / voxel (1 mm grid -> cycles / mm)
BANDS = [(0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.50)]
G = {}  # per-method state shared with forked workers


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ regions
def coarse(seg):
    """FreeSurfer aseg / DKT label map -> coarse classes (CLASSES; 0 = background)."""
    seg = np.asarray(seg).astype(np.int32)
    c = np.zeros(seg.shape, np.int8)
    c[seg > 0] = CLASSES["other"]
    c[np.isin(seg, [2, 41])] = CLASSES["wm"]
    c[(seg >= 1000) | np.isin(seg, [3, 42])] = CLASSES["cortex"]
    c[np.isin(seg, DEEP_GM)] = CLASSES["deep_gm"]
    c[np.isin(seg, [4, 43])] = CLASSES["ventricles"]
    c[np.isin(seg, [7, 8, 46, 47])] = CLASSES["cerebellum"]
    return c


def region_index(cls):
    """Coarse class map -> {region: flat indices}; edge3 = brain within 3 voxels of background,
    tissue regions exclude edge3 (as in the Figure 4 analysis), deep GM / ventricles keep it."""
    mask = cls > 0
    edge = mask & ~ndimage.binary_erosion(mask, iterations=3)
    out = OrderedDict()
    out["all"] = np.flatnonzero(mask)
    out["edge3"] = np.flatnonzero(edge)
    for name in ("wm", "cortex", "cerebellum"):
        out[name] = np.flatnonzero((cls == CLASSES[name]) & ~edge)
    for name in ("deep_gm", "ventricles"):
        out[name] = np.flatnonzero(cls == CLASSES[name])
    return out


def rsum(arr, idx):
    return float(np.sum(arr.ravel()[idx], dtype=np.float64))


# ------------------------------------------------------------------ spectra
def spectrum_setup(shape):
    fr = [np.fft.fftfreq(n) for n in shape[:2]] + [np.fft.rfftfreq(shape[2])]
    kx, ky, kz = np.meshgrid(*fr, indexing="ij")
    kr = np.sqrt(kx * kx + ky * ky + kz * kz)
    b = np.floor(kr / SPEC_BIN).astype(np.int32)
    w = np.full(kz.shape, 2.0, np.float32)
    w[..., 0] = 1.0
    if shape[2] % 2 == 0:
        w[..., -1] = 1.0
    return b, w, int(b.max()) + 1


def radial_power(vol):
    b, w, nb = G["spec"]
    p = np.abs(np.fft.rfftn(vol.astype(np.float32))) ** 2 * w
    return np.bincount(b.ravel(), weights=p.ravel(), minlength=nb)


# ------------------------------------------------------------------ per subject
def grad3(v):
    return [g.astype(np.float32, copy=False) for g in np.gradient(v)]


def mag(gs):
    return np.sqrt(gs[0] * gs[0] + gs[1] * gs[1] + gs[2] * gs[2])


def cubic_sample(vol, coords):
    c = ndimage.spline_filter(vol.astype(np.float64), order=3).astype(np.float32)
    return ndimage.map_coordinates(c, coords, order=3, mode="nearest", prefilter=False, output=np.float32)


def load_subject(sd):
    P = G["processed"]
    I = np.asarray(nib.load(os.path.join(P, sd, "image.nii.gz")).dataobj, np.float32)
    lp = os.path.join(P, sd, G["label_name"])
    labs = np.asarray(nib.load(lp).dataobj).astype(np.int32) if os.path.isfile(lp) else None
    return I, labs


def one_subject(k, sd, acc):
    shape = G["shape"]
    I, labs = load_subject(sd)
    if I.shape != shape:
        raise ValueError("%s: image shape %s != atlas grid %s" % (sd, I.shape, shape))
    if G["identity"]:
        u = np.zeros(shape + (3,), np.float32)
    else:
        p = G["fwd"].format(subject=sd, subject_dir=sd)
        u = F.load_field(p, shape, G["spacing"], G["conv"])
    coords = F._coords(u)
    M1 = ndimage.map_coordinates(I, coords, order=1, mode="constant", cval=0.0, prefilter=False,
                                 output=np.float32)
    M3 = cubic_sample(I, coords)
    gI = grad3(I)
    gs = [cubic_sample(g, coords) for g in gI]
    del coords
    Du = [[np.gradient(u[..., a], axis=c).astype(np.float32) for c in range(3)] for a in range(3)]
    gt = [gs[c] + Du[0][c] * gs[0] + Du[1][c] * gs[1] + Du[2][c] * gs[2] for c in range(3)]
    J = F.jacobian_det(u)
    del Du, u
    logJ = np.log(np.maximum(J, 1e-6)).astype(np.float32)
    a_gs, a_gt = mag(gs), mag(gt)
    a_m1, a_m3 = mag(grad3(M1)), mag(grad3(M3))

    rec = {"subject": sd, "regions": {}}
    for r, idx in G["regions"].items():
        n = float(idx.size)
        if n == 0:
            continue
        rec["regions"][r] = {
            "n": n, "gs": rsum(a_gs, idx) / n, "gt": rsum(a_gt, idx) / n, "m1": rsum(a_m1, idx) / n,
            "m3": rsum(a_m3, idx) / n, "logj": rsum(logJ, idx) / n, "logj2": rsum(logJ * logJ, idx) / n,
            "logj_edge": rsum(a_gs * logJ, idx) / max(rsum(a_gs, idx), 1e-12),
            "nonpos": float(np.sum(J.ravel()[idx] <= 0)),
            "intensity": rsum(M1, idx) / n}
    # native sharpness and tissue volumes (subject grid, own labels)
    a_I = mag(gI)
    if labs is not None:
        ncls = coarse(labs)
        rec["native_cls"] = {name: int(np.sum(ncls == v)) for name, v in CLASSES.items()}
        nidx = region_index(ncls)
        rec["native"] = {r: {"n": float(i.size), "g": rsum(a_I, i) / max(i.size, 1)} for r, i in nidx.items()}
    else:
        m = np.flatnonzero(I > 0)
        rec["native"] = {"all": {"n": float(m.size), "g": rsum(a_I, m) / max(m.size, 1)}}
    if k < G["spec_n"]:
        rec["spec_m1"] = radial_power(M1).tolist()
        rec["spec_native"] = radial_power(I).tolist()

    acc["m1"] += M1
    acc["m1sq"] += M1.astype(np.float64) ** 2
    acc["m3"] += M3
    for c in range(3):
        acc["gt"][c] += gt[c]
    acc["agt"] += a_gt
    acc["am1"] += a_m1
    acc["logj"] += logJ
    Jc = np.maximum(J, 0.0)
    acc["jm1"] += Jc * M1
    acc["j"] += Jc
    return rec


def worker(chunk):
    import faulthandler
    faulthandler.enable()
    shape = G["shape"]
    acc = {"m1": np.zeros(shape, np.float64), "m1sq": np.zeros(shape, np.float64),
           "m3": np.zeros(shape, np.float64), "gt": np.zeros((3,) + shape, np.float32),
           "agt": np.zeros(shape, np.float32), "am1": np.zeros(shape, np.float32),
           "logj": np.zeros(shape, np.float32), "jm1": np.zeros(shape, np.float64),
           "j": np.zeros(shape, np.float64)}
    recs = []
    for k, sd in chunk:
        t = time.time()
        recs.append(one_subject(k, sd, acc))
        log("  %s done (%.0f s)" % (sd, time.time() - t))
    return acc, recs


def moved_lin(sd):
    I, _ = load_subject(sd)
    if G["identity"]:
        return I
    u = F.load_field(G["fwd"].format(subject=sd, subject_dir=sd), G["shape"], G["spacing"], G["conv"])
    return ndimage.map_coordinates(I, F._coords(u), order=1, mode="constant", cval=0.0, prefilter=False,
                                   output=np.float32)


def worker_sharpmean(chunk):
    """SharpMean-style (Wu et al. 2010/2011) voxelwise weights for a FIXED set of warps:
    w_s(x) = exp(-D_s(x) / r), D_s = local patch mean of (M_s - mean)^2 (patch G['sm_patch'])."""
    shape, A1, rs = G["shape"], G["A1"], G["sm_r"]
    num = np.zeros((len(rs),) + shape, np.float64)
    den = np.zeros((len(rs),) + shape, np.float64)
    for _, sd in chunk:
        M = moved_lin(sd)
        D = ndimage.uniform_filter((M - A1) ** 2, size=G["sm_patch"])
        for j, r in enumerate(rs):
            w = np.exp(-D / r)
            num[j] += w * M
            den[j] += w
    return num, den


# ------------------------------------------------------------------ run one method
def subjects_of(processed, limit=0, subjects_file=None):
    if subjects_file:
        subs = [l.strip() for l in open(subjects_file) if l.strip()]
    else:
        subs = sorted(d for d in os.listdir(processed) if os.path.isfile(os.path.join(processed, d, "image.nii.gz")))
    return subs[:limit] if limit else subs


def identity_classes(subs):
    """Atlas regions of the no-registration reference: voxelwise majority of the coarse classes."""
    counts = None
    for sd in subs:
        _, labs = load_subject(sd)
        c = coarse(labs)
        if counts is None:
            counts = np.zeros((len(CLASSES) + 1,) + c.shape, np.uint16)
        for v in range(len(CLASSES) + 1):
            counts[v] += (c == v)
    return np.argmax(counts, axis=0).astype(np.int8)


def save(vol, affine, path):
    nib.save(nib.Nifti1Image(np.asarray(vol, np.float32), affine), path)


def cmd_run(a):
    out = os.path.join(a.out, a.name)
    if os.path.isfile(os.path.join(out, "summary.json")) and not a.force:
        log("%s: summary.json exists, skipping (use --force)" % a.name)
        return 0
    os.makedirs(out, exist_ok=True)
    fwd, atlas, atlas_seg, conv = a.fwd, a.atlas, a.atlas_seg, F.Convention(a.components, a.signs, a.units)
    if a.eval_summary:
        s = json.load(open(a.eval_summary))
        fwd = fwd or s["fwd"]
        atlas = atlas or s.get("atlas")
        atlas_seg = atlas_seg or s.get("atlas_seg")
        c = s.get("convention") or {}
        conv = F.Convention(c.get("components", "xyz"), c.get("signs", "+++"), c.get("units", "mm"),
                            c.get("swap_roles", False))
        if conv.swap_roles:
            fwd = s["inv"]  # the method's 'inv' file holds the canonical fwd field
            conv = F.Convention(conv.components, conv.signs, conv.units, False)
    if not a.identity and not fwd:
        raise SystemExit("need --fwd or --eval-summary (or --identity)")
    subs = subjects_of(a.processed_dir, a.limit, a.subjects_file)
    ref = nib.load(os.path.join(a.processed_dir, subs[0], "image.nii.gz"))
    shape, affine = tuple(int(x) for x in ref.shape[:3]), ref.affine
    G.clear()
    G.update(processed=a.processed_dir, label_name=a.label_name, shape=shape,
             spacing=tuple(float(z) for z in ref.header.get_zooms()[:3]), identity=a.identity, fwd=fwd,
             conv=conv, spec_n=a.spectrum_subjects, spec=spectrum_setup(shape))
    log("%s: %d subjects, grid %s, fwd %s, conv %s" % (a.name, len(subs), shape, "identity" if a.identity else fwd,
                                                    conv.describe()))
    if atlas_seg and os.path.isfile(atlas_seg):
        cls = coarse(np.asarray(nib.load(atlas_seg).dataobj))
    elif a.identity:
        cls = identity_classes(subs)
        log("identity: regions from the voxelwise majority of the coarse native classes")
    else:
        raise SystemExit("need the method's atlas_seg (--atlas-seg or in the eval summary)")
    G["regions"] = region_index(cls)

    t0 = time.time()
    W = max(1, min(a.workers, len(subs)))
    chunks = [[(k, sd) for k, sd in enumerate(subs) if k % W == w] for w in range(W)]
    if W == 1:
        results = [worker(chunks[0])]
    else:
        with mp.get_context("fork").Pool(W) as pool:
            results = pool.map(worker, chunks, chunksize=1)
    acc, recs = None, []
    for ac, rc in results:
        recs += rc
        if acc is None:
            acc = ac
        else:
            for key in acc:
                acc[key] += ac[key]
    recs.sort(key=lambda r: r["subject"])
    n = len(recs)
    log("%s: %d subjects in %.0f s" % (a.name, n, time.time() - t0))

    A1 = (acc["m1"] / n).astype(np.float32)
    SD = np.sqrt(np.maximum(acc["m1sq"] / n - acc["m1"].astype(np.float64) ** 2 / n ** 2, 0)).astype(np.float32)
    A3 = (acc["m3"] / n).astype(np.float32)
    # forward-model (generative) L2 template in the continuum limit: Jacobian-weighted mean
    AJ = np.where(acc["j"] > 1e-6, acc["jm1"] / np.maximum(acc["j"], 1e-6), A1).astype(np.float32)
    g_A1, g_A3, g_AJ = mag(grad3(A1)), mag(grad3(A3)), mag(grad3(AJ))
    coh_num = np.sqrt(np.sum(acc["gt"].astype(np.float64) ** 2, axis=0)).astype(np.float32)
    coh = np.where(acc["agt"] > 1e-6, coh_num / np.maximum(acc["agt"], 1e-6), 0).astype(np.float32)
    interp = np.where(acc["agt"] > 1e-3, acc["am1"] / np.maximum(acc["agt"], 1e-3), 0).astype(np.float32)
    save(A1, affine, os.path.join(out, "atlas_lin.nii.gz"))
    save(A3, affine, os.path.join(out, "atlas_cubic.nii.gz"))
    save(AJ, affine, os.path.join(out, "atlas_jacw.nii.gz"))
    save(SD, affine, os.path.join(out, "sd_lin.nii.gz"))
    save(coh, affine, os.path.join(out, "coherence.nii.gz"))
    save(interp, affine, os.path.join(out, "interp_factor.nii.gz"))
    save(acc["logj"] / n, affine, os.path.join(out, "mean_logjac.nii.gz"))

    # optional second pass: SharpMean-style weighted atlases from the same warps
    sm_atlases = OrderedDict()
    mult = [float(x) for x in a.sharpmean.split(",") if x.strip()] if a.sharpmean else []
    if mult:
        var0 = float(np.mean((SD.ravel()[G["regions"]["all"]]) ** 2))
        G.update(A1=A1, sm_r=[m * var0 for m in mult], sm_patch=a.sharpmean_patch)
        t1 = time.time()
        if W == 1:
            res2 = [worker_sharpmean(chunks[0])]
        else:
            with mp.get_context("fork").Pool(W) as pool:
                res2 = pool.map(worker_sharpmean, chunks, chunksize=1)
        num = sum(x[0] for x in res2)
        den = sum(x[1] for x in res2)
        for j, m in enumerate(mult):
            Aw = np.where(den[j] > 1e-12, num[j] / np.maximum(den[j], 1e-12), A1).astype(np.float32)
            sm_atlases["sharpmean_r%g" % m] = Aw
            save(Aw, affine, os.path.join(out, "atlas_sharpmean_r%g.nii.gz" % m))
        log("sharpmean pass (r = %s x mean voxel variance %.4g, patch %d): %.0f s"
            % (a.sharpmean, var0, a.sharpmean_patch, time.time() - t1))
    g_sm = OrderedDict((k, mag(grad3(v))) for k, v in sm_atlases.items())

    reg = OrderedDict()
    native_all = np.array([r["native"]["all"]["g"] for r in recs])
    for r, idx in G["regions"].items():
        if idx.size == 0:
            continue
        rows = [x["regions"][r] for x in recs]
        mean = lambda key: float(np.mean([x[key] for x in rows]))
        gs, gt, m1, m3 = mean("gs"), mean("gt"), mean("m1"), mean("m3")
        ga1, ga3 = rsum(g_A1, idx) / idx.size, rsum(g_A3, idx) / idx.size
        lj, lj2 = mean("logj"), mean("logj2")
        nat = [x["native"].get(r, {}).get("g") for x in recs]
        nat = [v for v in nat if v is not None]
        reg[r] = OrderedDict([
            ("voxels", int(idx.size)),
            ("native_grad_region", float(np.mean(nat)) if nat else None),
            ("grad_sampled", gs), ("grad_transported", gt), ("grad_moved_lin", m1), ("grad_moved_cubic", m3),
            ("grad_atlas_lin", ga1), ("grad_atlas_cubic", ga3), ("grad_atlas_jacw", rsum(g_AJ, idx) / idx.size),
            ("volume_factor", gs / float(np.mean(native_all))), ("stretch_factor", gt / gs),
            ("interp_factor_lin", m1 / gt), ("interp_factor_cubic", m3 / gt),
            ("agreement_lin", ga1 / m1), ("agreement_cubic", ga3 / m3),
            ("coherence", rsum(coh_num, idx) / max(rsum(acc["agt"], idx), 1e-12)),
            ("sd_lin", rsum(SD, idx) / idx.size),
            ("logjac_mean", lj), ("logjac_sd_pooled", float(np.sqrt(max(lj2 - lj * lj, 0.0)))),
            ("logjac_edge_weighted", mean("logj_edge")),
            ("nonpos_jac_frac", float(np.sum([x["nonpos"] for x in rows]) / (idx.size * n))),
            ("intensity_mean", mean("intensity"))])
        for k, gv in g_sm.items():
            reg[r]["grad_atlas_" + k] = rsum(gv, idx) / idx.size
            reg[r]["absdiff_vs_mean_" + k] = rsum(np.abs(sm_atlases[k] - A1), idx) / idx.size
    # tissue volumes: atlas (own atlas_seg) vs mean native
    vol = OrderedDict()
    for name, v in CLASSES.items():
        vol[name] = {"atlas": int(np.sum(cls == v))}
        nat = [x["native_cls"][name] for x in recs if "native_cls" in x]
        if nat:
            m = float(np.mean(nat))
            vol[name]["native_mean"] = m
            vol[name]["atlas_over_native"] = vol[name]["atlas"] / m if m else None
    sanity = {}
    if atlas and os.path.isfile(atlas):
        ref_atlas = np.asarray(nib.load(atlas).dataobj, np.float32)
        if ref_atlas.shape == A1.shape:
            d = np.abs(ref_atlas - A1).ravel()[G["regions"]["all"]]
            sanity = {"method_atlas": atlas, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                      "grad_method_atlas_all": rsum(mag(grad3(ref_atlas)), G["regions"]["all"]) / G["regions"]["all"].size}
    spec = {}
    sm = [np.array(x["spec_m1"]) for x in recs if "spec_m1" in x]
    sn = [np.array(x["spec_native"]) for x in recs if "spec_native" in x]
    if sm:
        spec = {"bin": SPEC_BIN, "atlas_lin": radial_power(A1).tolist(), "atlas_cubic": radial_power(A3).tolist(),
                "atlas_jacw": radial_power(AJ).tolist(),
                "atlas_sharpmean": {k: radial_power(v).tolist() for k, v in sm_atlases.items()},
                "single_moved_lin_mean": np.mean(sm, axis=0).tolist(), "native_mean": np.mean(sn, axis=0).tolist(),
                "n_single": len(sm)}
    summ = OrderedDict([("name", a.name), ("n", n), ("identity", a.identity), ("fwd", fwd), ("atlas", atlas),
                        ("atlas_seg", atlas_seg), ("convention", conv.as_dict()),
                        ("native_grad_all_mean", float(np.mean(native_all))), ("regions", reg),
                        ("volumes", vol), ("sanity", sanity), ("spectrum", spec),
                        ("seconds", time.time() - t0), ("subjects", recs if a.keep_subjects else
                                                        [{"subject": x["subject"], "regions": x["regions"],
                                                          "native": x["native"]} for x in recs])])
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    r = reg["all"]
    log("%s all: moved %.4f = native %.4f x V %.3f x T %.3f x B %.3f; atlas %.4f (R %.3f), cubic atlas %.4f, "
        "coherence %.3f, logJ sd %.3f, edge logJ %.4f" % (
            a.name, r["grad_moved_lin"], summ["native_grad_all_mean"], r["volume_factor"], r["stretch_factor"],
            r["interp_factor_lin"], r["grad_atlas_lin"], r["agreement_lin"], r["grad_atlas_cubic"], r["coherence"],
            r["logjac_sd_pooled"], r["logjac_edge_weighted"]))
    if sanity:
        log("sanity: |rebuilt - method atlas| max %.4g mean %.4g" % (sanity["max_abs_diff"], sanity["mean_abs_diff"]))
    return 0


# ------------------------------------------------------------------ report
def band_power(p, lo, hi):
    p = np.asarray(p)
    k = (np.arange(p.size) + 0.5) * SPEC_BIN
    return float(p[(k >= lo) & (k < hi)].sum())


def cmd_report(a):
    summs = []
    for p in sorted(glob.glob(os.path.join(a.out, "*", "summary.json"))):
        summs.append(json.load(open(p)))
    if a.order:
        order = a.order.split(",")
        summs.sort(key=lambda s: order.index(s["name"]) if s["name"] in order else 99)
    if not summs:
        raise SystemExit("no summaries in %s" % a.out)
    L = ["# Atlas sharpness decomposition", "",
         "mean |grad moved| = native x V (volume) x T (stretch) x B (interp, trilinear); "
         "mean |grad atlas| = mean |grad moved| x R (agreement). Regions from each method's own atlas_seg.", ""]
    cols = [("native_grad_all_mean", None, "native"), ("volume_factor", "V"), ("stretch_factor", "T"),
            ("interp_factor_lin", "B lin"), ("interp_factor_cubic", "B cubic"), ("grad_moved_lin", "moved"),
            ("agreement_lin", "R"), ("grad_atlas_lin", "atlas"), ("grad_atlas_cubic", "atlas cubic"),
            ("grad_atlas_jacw", "atlas Jac-w"), ("coherence", "coherence"), ("sd_lin", "SD"), ("logjac_sd_pooled", "logJ SD"),
            ("logjac_edge_weighted", "edge logJ")]
    for reg in REGIONS:
        rows = [s for s in summs if reg in s["regions"]]
        if not rows:
            continue
        L += ["## %s" % reg, "", "| method | " + " | ".join(c[-1] for c in cols) + " |",
              "|---" * (len(cols) + 1) + "|"]
        for s in rows:
            r = s["regions"][reg]
            vals = []
            for c in cols:
                if c[0] == "native_grad_all_mean":
                    v = r.get("native_grad_region") if reg != "all" else s["native_grad_all_mean"]
                else:
                    v = r.get(c[0])
                vals.append("n/a" if v is None else "%.4f" % v)
            L.append("| %s | %s |" % (s["name"], " | ".join(vals)))
        L.append("")
    L += ["## SharpMean-weighted atlases from the same warps (mean |grad|; in brackets mean |A_w - mean atlas|)", ""]
    for reg in ("all", "cortex", "cerebellum", "wm"):
        L.append("- %s: " % reg + "; ".join(
            "%s: mean %.4f, %s" % (s["name"], s["regions"][reg]["grad_atlas_lin"], ", ".join(
                "%s %.4f (%.4f)" % (k[len("grad_atlas_sharpmean_"):], v, s["regions"][reg]["absdiff_vs_mean_" + k[len("grad_atlas_"):]])
                for k, v in s["regions"][reg].items() if k.startswith("grad_atlas_sharpmean_")))
            for s in summs if reg in s["regions"]))
    L.append("")
    L += ["## Tissue volume of the central space (atlas_seg voxels / mean native voxels)", "",
          "| method | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for s in summs:
        L.append("| %s | %s |" % (s["name"], " | ".join(
            "%.3f" % s["volumes"][c]["atlas_over_native"] if s["volumes"][c].get("atlas_over_native") else "n/a"
            for c in CLASSES)))
    L += ["", "## Spectral power ratio per band (cycles/mm): atlas / mean single warped image, "
              "single warped / native", "",
          "| method | " + " | ".join("%.2f-%.2f atlas/single" % b for b in BANDS) + " | "
          + " | ".join("%.2f-%.2f single/native" % b for b in BANDS) + " |", "|---" * (2 * len(BANDS) + 1) + "|"]
    for s in summs:
        sp = s.get("spectrum") or {}
        if not sp:
            continue
        r1 = [band_power(sp["atlas_lin"], *b) / band_power(sp["single_moved_lin_mean"], *b) for b in BANDS]
        r2 = [band_power(sp["single_moved_lin_mean"], *b) / band_power(sp["native_mean"], *b) for b in BANDS]
        L.append("| %s | %s | %s |" % (s["name"], " | ".join("%.3f" % v for v in r1), " | ".join("%.3f" % v for v in r2)))
    L += ["", "## Sanity (rebuilt trilinear atlas vs the method's atlas.nii.gz)", ""]
    for s in summs:
        sa = s.get("sanity") or {}
        L.append("- %s: %s" % (s["name"], "max %.3g, mean %.3g" % (sa["max_abs_diff"], sa["mean_abs_diff"]) if sa
                               else "no method atlas"))
    with open(os.path.join(a.out, "compare.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for s in summs:
            sp = s.get("spectrum") or {}
            if not sp:
                continue
            k = (np.arange(len(sp["atlas_lin"])) + 0.5) * SPEC_BIN
            axs[0].semilogy(k, sp["atlas_lin"], label=s["name"])
            axs[1].plot(k, np.asarray(sp["atlas_lin"]) / np.maximum(sp["single_moved_lin_mean"], 1e-12),
                        label=s["name"])
        axs[0].set_xlabel("cycles / mm"); axs[0].set_title("atlas radial power")
        axs[1].set_xlabel("cycles / mm"); axs[1].set_title("atlas / mean single warped image")
        axs[1].set_ylim(0, 1.05)
        for ax in axs:
            ax.set_xlim(0, 0.5); ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "spectra.png"), dpi=120)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    return 0


# ------------------------------------------------------------------ self-test
def cmd_selftest(a):
    """Synthetic group: identity, half-voxel shift and a 1.25x expansion of the anatomy into the
    atlas (phi(x) = c + (x - c) / 1.25). Expected per subject: identity T = B = 1; shift T = 1,
    B lin < B cubic <= ~1; expansion T = 0.8."""
    rng = np.random.RandomState(0)
    shape = (40, 48, 44)
    tmp = tempfile.mkdtemp(prefix="atlas_sharp_")
    try:
        P = os.path.join(tmp, "processed")
        fd = os.path.join(tmp, "fields")
        os.makedirs(fd)
        g = np.indices(shape).astype(np.float32)
        c = (np.array(shape, np.float32) - 1) / 2
        r = np.sqrt(sum((g[i] - c[i]) ** 2 for i in range(3)))
        lab = np.zeros(shape, np.int32)
        lab[r < 15] = 1002
        lab[r < 11] = 2
        img = ndimage.gaussian_filter(rng.rand(*shape).astype(np.float32), 1.5) * 0.4
        img = (img + (r < 11) * 0.6 + (r < 15) * 0.3) * (r < 15)
        eye = np.eye(4)
        fields = {"s0_id": np.zeros(shape + (3,), np.float32),
                  "s1_shift": np.zeros(shape + (3,), np.float32),
                  "s2_expand": np.moveaxis((c[:, None, None, None] + (g - c[:, None, None, None]) / 1.25) - g, 0, -1)}
        fields["s1_shift"][..., 0] = 0.5
        for sd, u in fields.items():
            os.makedirs(os.path.join(P, sd))
            nib.save(nib.Nifti1Image(img.astype(np.float32), eye), os.path.join(P, sd, "image.nii.gz"))
            nib.save(nib.Nifti1Image(lab, eye), os.path.join(P, sd, "labels_dkt31aseg.nii.gz"))
            nib.save(nib.Nifti1Image(u.astype(np.float32), eye), os.path.join(fd, sd + "_fwd.nii.gz"))
        nib.save(nib.Nifti1Image(lab, eye), os.path.join(fd, "atlas_seg.nii.gz"))
        out = os.path.join(tmp, "out")
        ns = argparse.Namespace(out=out, name="synthetic", force=True, fwd=os.path.join(fd, "{subject_dir}_fwd.nii.gz"),
                                atlas=None, atlas_seg=os.path.join(fd, "atlas_seg.nii.gz"), components="xyz",
                                signs="+++", units="mm", eval_summary=None, identity=False, processed_dir=P,
                                limit=0, subjects_file=None, label_name="labels_dkt31aseg.nii.gz",
                                spectrum_subjects=3, workers=a.workers, keep_subjects=False,
                                sharpmean="0.25,4", sharpmean_patch=3)
        cmd_run(ns)
        s = json.load(open(os.path.join(out, "synthetic", "summary.json")))
        by = {x["subject"]: x["regions"]["all"] for x in s["subjects"]}
        ok = True

        def check(name, cond, val):
            nonlocal ok
            ok &= bool(cond)
            print("%-48s %s  %s" % (name, "PASS" if cond else "FAIL", val))
        i0, i1, i2 = by["s0_id"], by["s1_shift"], by["s2_expand"]
        check("identity: T == 1", abs(i0["gt"] / i0["gs"] - 1) < 1e-6, i0["gt"] / i0["gs"])
        check("identity: B lin == 1", abs(i0["m1"] / i0["gt"] - 1) < 1e-5, i0["m1"] / i0["gt"])
        check("shift: T == 1", abs(i1["gt"] / i1["gs"] - 1) < 1e-6, i1["gt"] / i1["gs"])
        check("shift: B lin < 0.97", i1["m1"] / i1["gt"] < 0.97, i1["m1"] / i1["gt"])
        check("shift: B cubic > B lin", i1["m3"] > i1["m1"], (i1["m3"] / i1["gt"], i1["m1"] / i1["gt"]))
        check("expand: T == 0.8", abs(i2["gt"] / i2["gs"] - 0.8) < 0.01, i2["gt"] / i2["gs"])
        check("expand: mean logJ == 3 ln 0.8", abs(i2["logj"] - 3 * np.log(0.8)) < 0.01, i2["logj"])
        # rebuilt atlas == mean of evaluation.fields.warp (the evaluation's moved images)
        ref = np.mean([F.warp(img, u, order=1) for u in fields.values()], axis=0)
        A1 = np.asarray(nib.load(os.path.join(out, "synthetic", "atlas_lin.nii.gz")).dataobj)
        check("atlas_lin == mean of evaluation warps", np.abs(A1 - ref).max() < 1e-5, np.abs(A1 - ref).max())
        ra_ = s["regions"]["all"]
        check("sharpmean atlases written", all(os.path.isfile(os.path.join(out, "synthetic", "atlas_sharpmean_r%s.nii.gz" % m))
                                                for m in ("0.25", "4")), "")
        check("sharpmean r large -> mean atlas", ra_["absdiff_vs_mean_sharpmean_r4"] < ra_["absdiff_vs_mean_sharpmean_r0.25"],
              (ra_["absdiff_vs_mean_sharpmean_r4"], ra_["absdiff_vs_mean_sharpmean_r0.25"]))
        ra = argparse.Namespace(out=out, order=None)
        cmd_report(ra)
        check("report written", os.path.isfile(os.path.join(out, "compare.md")), "")
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd")
    r = sp.add_parser("run", help="decompose one method")
    r.add_argument("--processed-dir", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--eval-summary", help="evaluation summary.json: fwd template, atlas, atlas_seg, convention")
    r.add_argument("--fwd", help="fwd field template with {subject_dir}")
    r.add_argument("--atlas")
    r.add_argument("--atlas-seg")
    r.add_argument("--components", default="xyz")
    r.add_argument("--signs", default="+++")
    r.add_argument("--units", default="mm")
    r.add_argument("--identity", action="store_true", help="no registration (affine-aligned inputs)")
    r.add_argument("--label-name", default="labels_dkt31aseg.nii.gz")
    r.add_argument("--subjects-file")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--spectrum-subjects", type=int, default=20)
    r.add_argument("--keep-subjects", action="store_true", help="keep per-subject spectra in summary.json")
    r.add_argument("--sharpmean", default="0.25,1,4",
                   help="SharpMean temperatures r as multiples of the mean voxel variance ('' = off)")
    r.add_argument("--sharpmean-patch", type=int, default=5)
    r.add_argument("--force", action="store_true")
    q = sp.add_parser("report")
    q.add_argument("--out", required=True)
    q.add_argument("--order", help="comma-separated method order")
    t = sp.add_parser("selftest")
    t.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "report":
        return cmd_report(a)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
