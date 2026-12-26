#!/usr/bin/env python
"""Stand-in for FreeSurfer's mri_robust_template in unit tests (numpy / scipy / nibabel only).

Parses the same command line (--mov, --template, --lta, --mapmov, --mapmovhdr, --iscaleout, --sat /
--satit, --average, --affine, --iscale, --vox2vox, ...; unknown options fail like the real tool)
and writes the same files with FreeSurfer's conventions, implemented here independently of
baselines/robust_template/run_robust_template.py:

  LTA       type 1 LINEAR_RAS_TO_RAS (input scanner RAS -> template RAS; --vox2vox: type 0, input
            voxel -> template voxel) with src / dst volume info (c_ras = RAS of voxel dims / 2)
  template  median (--average 1, default) or mean (0) of the mapped inputs on a grid with the
            inputs' cosines and voxel size, re-centred at the first input's intensity centroid
  mapmov    input resampled into the template grid (cubic B-spline), times its intensity scale
  mapmovhdr input voxels with vox2ras' = M vox2ras

The "registration" is exact: the true map of every input (input world -> common base world) is read
from <input folder>/selftest_truth_world.txt (written by the self-test; identity if missing), and
the template space is the mean of the inverse maps (rigid: projected onto a rotation), so no input
keeps its own frame.

Initialisation, as observed with FreeSurfer 7.4.1 / dev-20260312 on our scans and in the source:
  default / --inittp k > 0   the tool registers to a time point first (MultiRegistration::
            initialXforms); with --affine that fails: 2 inputs exit 252 ("LTAgetV2V"), more exit 1
            ("MatrixLog Error"). Rigid: as above (template grid centred at input 1's centroid).
  --inittp 0   no initial registration (MultiRegistration::initialAverageSet): the inputs' RAS
            centroids (CostFunctions::centroid: intensity-weighted, 1-based voxel indices) are averaged
            to cbar and mapped through the vox2ras once more, ncenter = V cbar, which becomes the
            template's c_ras, while every map translates its input's centroid to ncenter instead of
            cbar. So the template frame (template header and every LTA) is offset by D = ncenter - cbar
            (the RAS of voxel 0 on an identity-cosine 1 mm grid) plus INITTP0_DRIFT_MM, the drift of
            the template iterations; the scan-to-scan maps stay exact. The tool's 2-input path does no
            registration with --inittp 0: not modelled (exit 1). The log prints the tool's messages and
            4 iteration headers (3 low-resolution passes of iteration 1, then 2).

Grid size, as the tool's Gaussian pyramid (pyramid_levels; FreeSurfer 7.4.1 and dev):
  every registration   Registration::getGPLimits exits 1 when an axis has < 16 voxels
  --inittp 0, > 2 inputs   without initial transforms MultiRegistration::computeTemplate registers
            the first global iterations only down to pyramid level 3, and
            Registration::computeMultiresRegistration exits 251 ("Input images have insufficient
            resoltuion", sic) when the pyramid has fewer than 4 levels, i.e. when an axis has < 136
            voxels. The default path (and --inittp k > 0) registers down to level 0: no such limit.
  MOCK_RT_ANY_SIZE=1 (environment) skips both, for the small grids of fast unit tests.

MOCK_RT_BUG (environment) injects one error for negative tests:
  inverse          the LTAs hold M^-1 (mapmov / mapmovhdr stay correct)
  vox2vox_as_ras   the LTAs hold the vox2vox matrix but say RAS2RAS
  geom             the LTA source geometry is shifted by 2 mm
  fixtp            the template is the frame of input 1 (a fixed reference time point)
  fail             exit status 1
MOCK_RT_ARGV_LOG=<file> appends every command line to <file>.
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

LIST_OPTS = ("mov", "lta", "mapmov", "warp", "mapmovhdr", "iscaleout", "iscalein", "ixforms", "masks", "weights")
VALUE_OPTS = ("template", "average", "inittp", "sat", "maxit", "highit", "epsit", "pairmaxit", "pairepsit",
              "subsample", "seed", "threads", "res-thresh", "frobnorm-thresh", "conform")
FLAG_OPTS = ("affine", "iscale", "satit", "vox2vox", "fixtp", "noit", "nomulti", "floattype", "doubleprec",
             "leastsquares", "debug", "cras", "finalnearest", "iscaleonly", "transonly", "oneminusw",
             "allow-diff-vox-size")


def parse(argv):
    opts, i = {}, 0
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("-"):
            raise SystemExit("ERROR: unexpected argument %s" % tok)
        name = tok.lstrip("-").lower()
        if name in LIST_OPTS:
            vals = []
            while i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                vals.append(argv[i])
            opts["mapmov" if name == "warp" else name] = vals
        elif name in VALUE_OPTS:
            i += 1
            opts[name] = argv[i]
        elif name in FLAG_OPTS:
            opts[name] = True
        else:
            print("ERROR: Option %s unknown !!! " % tok)
            sys.exit(1)
        i += 1
    return opts


def geometry(shape, affine):
    a = np.asarray(affine, float)
    vs = np.linalg.norm(a[:3, :3], axis=0)
    cos = a[:3, :3] / vs
    cras = a[:3, :3] @ (np.asarray(shape[:3], float) / 2.0) + a[:3, 3]
    return shape[:3], vs, cos, cras


def write_lta(path, m, typ, src, dst, src_name, dst_name):
    def block(title, g, name):
        shape, vs, cos, cras = g
        return [title, "valid = 1  # volume info valid", "filename = " + name,
                "volume = %d %d %d" % tuple(shape),
                "voxelsize = %.15e %.15e %.15e" % tuple(vs),
                "xras   = %.15e %.15e %.15e" % tuple(cos[:, 0]),
                "yras   = %.15e %.15e %.15e" % tuple(cos[:, 1]),
                "zras   = %.15e %.15e %.15e" % tuple(cos[:, 2]),
                "cras   = %.15e %.15e %.15e" % tuple(cras)]
    name = {0: "LINEAR_VOX_TO_VOX", 1: "LINEAR_RAS_TO_RAS"}[typ]
    lines = ["# transform file " + path, "# created by robust_template_mock", "",
             "type      = %d # %s" % (typ, name), "nxforms   = 1", "mean      = 0.0000 0.0000 0.0000",
             "sigma     = 1.0000", "1 4 4"] + ["%.15e %.15e %.15e %.15e" % tuple(r) for r in m]
    lines += block("src volume info", src, src_name) + block("dst volume info", dst, dst_name)
    lines += ["subject subject-unknown", "fscale 0.100000"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def to_rotation(m):
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt
    out = m.copy()
    out[:3, :3] = r
    return out


INITTP0_DRIFT_MM = np.array([0.9, -1.2, 0.5])    # --inittp 0: common drift of the template frame (1.6 mm)
GP_MIN_SIZE = 16          # Registration::computeMultiresRegistration: pyramid minimum size MINS (no --minsize)
INITTP0_STOPRES = 3       # MultiRegistration::computeTemplate without initial transforms: maxres 3 first


def pyramid_levels(shape, min_size=GP_MIN_SIZE):
    """Levels of the Gaussian pyramid the tool builds to register two 1 mm images of this grid
    (Registration::getGPLimits without a maximum size, then buildGPLimits): the full resolution plus
    one level per halving of the smallest axis while the half stays above min_size. None when the
    smallest axis is below min_size (getGPLimits exits)."""
    smallest = min(int(s) for s in shape[:3])
    if smallest < min_size:
        return None
    temp, sub = smallest // 2, 0
    while temp > min_size:
        temp //= 2
        sub += 1
    return sub + 1


def size_error(shape, inittp, n, opts):
    """(exit status, log lines) of the tool's pyramid-size checks for this run, or None (module docstring)."""
    if os.environ.get("MOCK_RT_ANY_SIZE"):
        return None
    levels = pyramid_levels(shape)
    if levels is None:
        return 1, [" Input image is smaller than min dimension: %d < %d" % (min(shape[:3]), GP_MIN_SIZE)]
    if inittp == 0 and n > 2 and not opts.get("nomulti") and not opts.get("iscaleonly") \
            and levels - 1 < INITTP0_STOPRES:
        return 251, [" MultiRegistration::initialAverageSet ", "    -- aligning image centroids (translation)",
                     "Working on global iteration : 1", "  noxformits = 3", "Working on TP 1",
                     " - running multi-resolutional registration on TP 1...",
                     "error: Input images have insufficient resoltuion."]
    return None


def translation(t):
    out = np.eye(4)
    out[:3, 3] = t
    return out


def centroid_1based(vol):
    """CostFunctions::centroid: intensity-weighted voxel centroid with indices w + 1, h + 1, d + 1."""
    w = np.asarray(vol, np.float64)
    tot = w.sum()
    return np.array([(w.sum(axis=tuple(k for k in range(3) if k != a)) * (np.arange(w.shape[a]) + 1.0)).sum() / tot
                     for a in range(3)])


def no_init_frame(data, v):
    """MultiRegistration::initialAverageSet with --inittp 0: (ncenter = the template's c_ras, the offset
    D = ncenter - cbar of the template frame), cbar = mean RAS centroid of the inputs."""
    cbar = np.mean([(v @ np.r_[centroid_1based(x), 1.0])[:3] for x in data], axis=0)
    ncenter = (v @ np.r_[cbar, 1.0])[:3]            # the centroid, already RAS, mapped through vox2ras again
    return ncenter, ncenter - cbar


def cubic_pull(vol, vox_map, shape):
    """vol sampled (cubic B-spline, 0 outside) at vox_map applied to every voxel of a grid of ``shape``."""
    g = np.indices(shape, dtype=np.float64).reshape(3, -1)
    c = vox_map[:3, :3] @ g + vox_map[:3, 3:4]
    return ndimage.map_coordinates(vol.astype(np.float64), c, order=3, mode="constant", cval=0.0).reshape(shape)


def main(argv):
    if os.environ.get("MOCK_RT_ARGV_LOG"):
        with open(os.environ["MOCK_RT_ARGV_LOG"], "a") as f:
            f.write(" ".join(argv) + "\n")
    print("mri_robust_template mock (stand-in for freesurfer-linux-centos7_x86_64-dev)")
    if argv[:1] == ["--version"]:
        return 0
    opts = parse(argv)
    bug = os.environ.get("MOCK_RT_BUG", "")
    if bug == "fail":
        print("ERROR: mock failure")
        return 1
    movs = opts.get("mov", [])
    if len(movs) < 2 or "template" not in opts:
        print("ERROR: Specify at least 2 inputs with --mov and the output with --template !")
        return 1
    if "sat" not in opts and "satit" not in opts:
        print("ERROR: Specify either --satit or set sensitivity manually with --sat <real> !")
        return 1
    n = len(movs)
    for k in ("lta", "mapmov", "mapmovhdr", "iscaleout"):
        if k in opts and len(opts[k]) != n:
            print("ERROR: Number of filenames for --%s should equal number of inputs!" % k)
            return 1
    imgs = [nib.load(p) for p in movs]
    shape, v = imgs[0].shape[:3], np.asarray(imgs[0].affine, float)
    for im in imgs:
        if im.shape[:3] != shape or not np.allclose(im.affine, v, atol=1e-4):
            print("ERROR: MultiRegistration::loadMovables: images have different voxel sizes / grids")
            return 1
    data = [np.asarray(im.dataobj, np.float32) for im in imgs]
    truth = []
    for p in movs:
        t = os.path.join(os.path.dirname(p), "selftest_truth_world.txt")
        truth.append(np.loadtxt(t) if os.path.isfile(t) else np.eye(4))
    rigid = not opts.get("affine", False)
    inittp = int(opts["inittp"]) if "inittp" in opts else -1      # the tool's default -1: random pick
    if inittp == 0:
        print("--inittp 0: No initialization, construct first mean from original TPs")
    elif inittp > 0:
        print("--inittp: Using TP %d as target for initialization" % inittp)
    if inittp == 0 and n == 2:
        print("ERROR: mock: 2 inputs with --inittp 0 are not registered by the tool (not modelled)")
        return 1
    err = size_error(shape, inittp, n, opts)        # the first registration checks its pyramid
    if err is not None:
        print("\n".join(err[1]))
        return err[0]
    if not rigid and inittp != 0:                  # the affine initialisation to a time point fails
        if n == 2:
            print("error: LTAgetV2V: passed volumes did not have the info on i_to_r or r_to_i")
            return 252
        print("vnl_svd<T>::inverse(): zero matrix\nMatrixLog Error: exp(log(A)) = nan")
        return 1
    init_tp = 1 + int(sum(float(x.mean()) for x in data) * 1e6) % n
    if inittp < 0:
        print("Will use TP %d as random initial target (seed %d )." % (init_tp, 12345))
    elif inittp > 0:
        init_tp = inittp
    if bug == "fixtp":
        g = np.linalg.inv(truth[init_tp - 1])
    else:
        g = np.mean([np.linalg.inv(p) for p in truth], axis=0)
    if rigid:
        g = to_rotation(g)
    if inittp == 0:
        ncenter, offset = no_init_frame(data, v)
        g = translation(offset + INITTP0_DRIFT_MM) @ g
    ms = [g @ p for p in truth]                          # input RAS -> template RAS
    if inittp == 0:
        print(" MultiRegistration::initialAverageSet \n    -- aligning image centroids (translation)")
        for it, change in ((1, 2.5), (1, 0.61), (1, 0.11), (2, 0.012)):
            print("Working on global iteration : %d" % it)
            print("Maxchange: %g" % change)
    elif n > 2:
        print("Working on global iteration : 1")
        print("Maxchange: 0.0012")
    if inittp == 0:                                      # template grid: input 1's geometry, c_ras = ncenter
        vt = v.copy()
        vt[:3, 3] = ncenter - v[:3, :3] @ (np.asarray(shape, float) / 2.0)
    else:
        gr = np.indices(shape, dtype=np.float64).reshape(3, -1)
        w = data[0].reshape(-1).astype(np.float64)
        cvox = (gr * w).sum(1) / max(w.sum(), 1e-12)
        ctr = (ms[0] @ v @ np.r_[cvox, 1.0])[:3]
        vt = v.copy()
        vt[:3, 3] = ctr - v[:3, :3] @ (np.asarray(shape, float) / 2.0)
    scales = [1.0 + 0.01 * i for i in range(n)]
    mapped = [cubic_pull(data[i], np.linalg.inv(v) @ np.linalg.inv(ms[i]) @ vt, shape) * scales[i] for i in range(n)]
    avg = np.mean(mapped, axis=0) if opts.get("average", "1") == "0" else np.median(mapped, axis=0)
    nib.save(nib.MGHImage(avg.astype(np.float32), vt), opts["template"])
    for i in range(n):
        if "mapmov" in opts:
            nib.save(nib.MGHImage(mapped[i].astype(np.float32), vt), opts["mapmov"][i])
        if "mapmovhdr" in opts:
            nib.save(nib.MGHImage(data[i], ms[i] @ v), opts["mapmovhdr"][i])
        if "iscaleout" in opts:
            with open(opts["iscaleout"][i], "w") as f:
                f.write("%.6f" % scales[i])
        if "lta" in opts:
            m, typ = ms[i], 1
            if opts.get("vox2vox"):
                m, typ = np.linalg.inv(vt) @ ms[i] @ v, 0
            if bug == "inverse":
                m = np.linalg.inv(m)
            elif bug == "vox2vox_as_ras":
                m = np.linalg.inv(vt) @ ms[i] @ v
            src = geometry(shape, v)
            if bug == "geom":
                src = (src[0], src[1], src[2], src[3] + np.array([2.0, 0.0, 0.0]))
            write_lta(opts["lta"][i], m, typ, src, geometry(shape, vt), movs[i], opts["template"])
    print("registration took 0 minutes and 1 seconds.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
