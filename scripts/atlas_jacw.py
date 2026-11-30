"""Jacobian-weighted atlas from a method's existing fields (no retraining; CPU, numpy/scipy).

For L2 similarity the template of the FORWARD model (template warped into each subject,
compared in subject space) is the Jacobian-weighted mean of the warped subjects
(Ding & Niethammer, Aladdin, CVPR 2022, supplement eq. A.12):

    A_J(x) = sum_i J_i(x) I_i(phi_i(x)) / sum_i J_i(x),   J_i = det D phi_i,  phi_i = x + fwd_i(x)

(phi_i: atlas -> subject). A subject whose anatomy is compressed into few atlas voxels at x
(J_i > 1, so its warped image keeps more detail there) counts more. The label map uses the same
weights: atlas_seg_J(x) = argmax_l sum_i J_i(x) [L_i(phi_i(x)) = l] (nearest-neighbour warped labels,
ties to the smaller label). Folded voxels (J <= 0) get weight 0; where all weights are 0 the plain
mean / majority vote is used. Warping is identical to `python -m evaluation run`
(evaluation.fields.warp, trilinear / nearest), so with all J == 1 the outputs equal the
evaluation's default atlas and majority vote exactly.

    python scripts/atlas_jacw.py --processed-dir P --eval-summary results/eval_mindboggle/<m>/summary.json \
        --out <dir> [--workers 8]
    python scripts/atlas_jacw.py selftest
Writes <out>/atlas.nii.gz, atlas_seg.nii.gz (Jacobian-weighted), atlas_mean.nii.gz,
atlas_seg_vote.nii.gz (plain, for control) and atlas_jacw.json (weight statistics, voxels whose
label changed). Python 3.8 / numpy 1.21 / scipy 1.4.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import fields as F  # noqa: E402
from evaluation.evaluate import find_subjects  # noqa: E402

G = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def one(i):
    s = G["subs"][i]
    img = np.asarray(nib.load(s["image"]).dataobj, np.float32)
    lab = np.asarray(nib.load(s["labels"]).dataobj)
    lab = np.rint(lab).astype(np.int32) if lab.dtype.kind == "f" else lab.astype(np.int32)
    if G["identity"]:
        fwd = np.zeros(img.shape + (3,), np.float32)
    else:
        p = G["fwd"].format(subject=s["subject"], subject_dir=s["dir"])
        fwd = F.load_field(p, img.shape, G["spacing"], G["conv"])
    wimg = F.warp(img, fwd, 1)
    wlab = F.warp(lab, fwd, 0)
    J = F.jacobian_det(fwd)
    return i, wimg, wlab.astype(np.int32), J


def build(a):
    subs = find_subjects(a.processed_dir, a.label_name, a.subjects_file)
    fwd, conv = a.fwd, F.Convention(a.components, a.signs, a.units)
    if a.eval_summary:
        s = json.load(open(a.eval_summary))
        fwd = fwd or s["fwd"]
        c = s.get("convention") or {}
        conv = F.Convention(c.get("components", "xyz"), c.get("signs", "+++"), c.get("units", "mm"),
                            c.get("swap_roles", False))
        if conv.swap_roles:
            fwd = s["inv"]
            conv = F.Convention(conv.components, conv.signs, conv.units, False)
    ref = nib.load(subs[0]["image"])
    shape, aff = tuple(int(x) for x in ref.shape[:3]), ref.affine
    G.update(subs=subs, fwd=fwd, conv=conv, identity=a.identity,
             spacing=tuple(float(z) for z in ref.header.get_zooms()[:3]))
    os.makedirs(a.out, exist_ok=True)
    log("%d subjects, grid %s, fwd %s" % (len(subs), shape, "identity" if a.identity else fwd))

    t0 = time.time()
    num = np.zeros(shape, np.float64)
    den = np.zeros(shape, np.float64)
    msum = np.zeros(shape, np.float64)
    wlabs = np.zeros((len(subs),) + shape, np.int32)
    Js = np.zeros((len(subs),) + shape, np.float32)
    nonpos = 0
    if a.workers > 1:
        pool = mp.get_context("fork").Pool(a.workers)
        it = pool.imap_unordered(one, range(len(subs)))
    else:
        pool, it = None, map(one, range(len(subs)))
    for i, wimg, wlab, J in it:
        w = np.maximum(J, 0.0)
        nonpos += int(np.sum(J <= 0))
        num += w * wimg
        den += w
        msum += wimg
        wlabs[i] = wlab
        Js[i] = w
    if pool is not None:
        pool.close()
        pool.join()
    n = len(subs)
    mean = (msum / n).astype(np.float32)
    ok = den > 1e-6
    atlas = np.where(ok, num / np.maximum(den, 1e-6), mean).astype(np.float32)
    log("images warped and accumulated, %.0f s" % (time.time() - t0))

    labels = np.unique(wlabs)
    vote = np.zeros(shape, np.int32)
    wvote = np.zeros(shape, np.int32)
    best_c = np.full(shape, -1.0, np.float32)
    best_w = np.full(shape, -1.0, np.float64)
    for l in labels:  # ascending: strict '>' keeps the smaller label on ties
        m = wlabs == l
        c = m.sum(axis=0).astype(np.float32)
        wc = np.sum(m * Js, axis=0, dtype=np.float64)
        sel = c > best_c
        vote[sel], best_c[sel] = l, c[sel]
        selw = wc > best_w
        wvote[selw], best_w[selw] = l, wc[selw]
    wvote = np.where(ok, wvote, vote).astype(np.int32)
    log("label votes done (%d labels), %.0f s" % (labels.size, time.time() - t0))

    nib.save(nib.Nifti1Image(atlas, aff), os.path.join(a.out, "atlas.nii.gz"))
    nib.save(nib.Nifti1Image(wvote, aff), os.path.join(a.out, "atlas_seg.nii.gz"))
    nib.save(nib.Nifti1Image(mean, aff), os.path.join(a.out, "atlas_mean.nii.gz"))
    nib.save(nib.Nifti1Image(vote, aff), os.path.join(a.out, "atlas_seg_vote.nii.gz"))
    brain = vote > 0
    rel = Js / np.maximum(Js.mean(axis=0, keepdims=True), 1e-6)
    info = {"n": n, "fwd": fwd, "identity": a.identity, "processed_dir": os.path.abspath(a.processed_dir),
            "nonpositive_jacobian_voxels": nonpos, "zero_weight_voxels": int((~ok).sum()),
            "label_changed_frac_in_brain": float(np.mean((wvote != vote)[brain])),
            "relative_weight_p01_p50_p99_in_brain": [float(q) for q in np.percentile(rel[:, brain], [1, 50, 99])],
            "mean_abs_diff_vs_mean_in_brain": float(np.mean(np.abs(atlas - mean)[brain])),
            "seconds": time.time() - t0}
    with open(os.path.join(a.out, "atlas_jacw.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(json.dumps(info))
    return 0


def selftest(a):
    """J == 1 (identity, pure shift) -> plain mean / vote exactly; with a 1.25x expansion of one
    subject (J = 0.512) its weight drops accordingly."""
    from scipy import ndimage
    rng = np.random.RandomState(0)
    shape = (32, 36, 30)
    tmp = tempfile.mkdtemp(prefix="jacw_")
    try:
        P, fd = os.path.join(tmp, "p"), os.path.join(tmp, "f")
        os.makedirs(fd)
        eye = np.eye(4)
        g = np.indices(shape).astype(np.float32)
        c = (np.array(shape, np.float32) - 1) / 2
        r = np.sqrt(sum((g[k] - c[k]) ** 2 for k in range(3)))
        subs = {}
        for k in range(3):
            img = (ndimage.gaussian_filter(rng.rand(*shape), 1.0) * (r < 12)).astype(np.float32)
            lab = ((r < 12).astype(np.int32) * (2 + (g[0] > c[0] + k - 1)))
            subs["s%d_T1w" % k] = (img, lab)
        ufields = {"s0_T1w": np.zeros(shape + (3,), np.float32), "s1_T1w": np.zeros(shape + (3,), np.float32)}
        ufields["s1_T1w"][..., 1] = 0.5
        ufields["s2_T1w"] = np.moveaxis((c[:, None, None, None] + (g - c[:, None, None, None]) / 1.25) - g, 0, -1)
        for name, (img, lab) in subs.items():
            os.makedirs(os.path.join(P, name))
            nib.save(nib.Nifti1Image(img, eye), os.path.join(P, name, "image.nii.gz"))
            nib.save(nib.Nifti1Image(lab, eye), os.path.join(P, name, "labels_dkt31aseg.nii.gz"))
            nib.save(nib.Nifti1Image(ufields[name].astype(np.float32), eye), os.path.join(fd, name + "_fwd.nii.gz"))
        ok = True

        def check(nm, cond, val):
            nonlocal ok
            ok &= bool(cond)
            print("%-52s %s  %s" % (nm, "PASS" if cond else "FAIL", val))
        base = dict(processed_dir=P, label_name="dkt31aseg", subjects_file=None, fwd=os.path.join(fd, "{subject_dir}_fwd.nii.gz"),
                    components="xyz", signs="+++", units="mm", eval_summary=None, identity=False, workers=a.workers)
        # (1) only J == 1 subjects
        sf = os.path.join(tmp, "two.txt")
        open(sf, "w").write("s0_T1w\ns1_T1w\n")
        o1 = os.path.join(tmp, "o1")
        build(argparse.Namespace(out=o1, **dict(base, subjects_file=sf)))
        A = np.asarray(nib.load(os.path.join(o1, "atlas.nii.gz")).dataobj)
        ref = np.mean([F.warp(subs[k][0], ufields[k], 1) for k in ("s0_T1w", "s1_T1w")], axis=0)
        check("J == 1: atlas == plain mean of evaluation warps", np.abs(A - ref).max() < 1e-6, np.abs(A - ref).max())
        S = np.asarray(nib.load(os.path.join(o1, "atlas_seg.nii.gz")).dataobj)
        V = np.asarray(nib.load(os.path.join(o1, "atlas_seg_vote.nii.gz")).dataobj)
        check("J == 1: weighted vote == plain vote", np.array_equal(S, V), int((S != V).sum()))
        # (2) with the expanded subject
        o2 = os.path.join(tmp, "o2")
        build(argparse.Namespace(out=o2, **base))
        A2 = np.asarray(nib.load(os.path.join(o2, "atlas.nii.gz")).dataobj)
        w = [F.warp(subs[k][0], ufields[k], 1) for k in ("s0_T1w", "s1_T1w", "s2_T1w")]
        exp = (w[0] + w[1] + 0.512 * w[2]) / 2.512
        inner = r < 8
        check("expansion: atlas == (w0 + w1 + 0.512 w2) / 2.512", np.abs(A2 - exp)[inner].max() < 1e-4,
              np.abs(A2 - exp)[inner].max())
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["selftest"]:
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("--workers", type=int, default=1)
        return selftest(p.parse_args(argv))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-summary", help="evaluation summary.json (fwd template + convention)")
    p.add_argument("--fwd")
    p.add_argument("--components", default="xyz")
    p.add_argument("--signs", default="+++")
    p.add_argument("--units", default="mm")
    p.add_argument("--identity", action="store_true")
    p.add_argument("--label-name", default="dkt31aseg")
    p.add_argument("--subjects-file")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    if not (a.fwd or a.eval_summary or a.identity):
        raise SystemExit("need --eval-summary or --fwd")
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
