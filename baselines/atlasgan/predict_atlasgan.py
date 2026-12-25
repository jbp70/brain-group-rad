"""Atlas-GAN baseline inference on the processed Mindboggle grid, in our field layout.

Restores the generator of a train_atlasgan.py run (config.json arch / shape, linear_average.npy, a
checkpoint: default the latest one in RUN/ckpt, Jay's last-checkpoint rule), computes the learned
template once and registers every subject to it (one generator pass per subject, training=False,
through model.TemplateFields: no MeanStream state change). Writes, in ``--out``:

    <subject_dir>_fwd.nii.gz   [X,Y,Z,3] float32 mm   rescale(VecInt(-v)): template grid, template -> subject
    <subject_dir>_inv.nii.gz   [X,Y,Z,3] float32 mm   rescale(VecInt(+v)): subject grid, subject -> template
                                                       (= the generator's own moved-template field 'flowup')
    <subject_dir>_moved.nii.gz                         the subject pulled through fwd by Atlas-GAN's OWN TF
                                                       SpatialTransformer (so check-convention tests our
                                                       conversion independently)
    <subject_dir>_moved_seg.nii.gz                     labels pulled with evaluation.fields.warp order 0
    atlas.nii.gz       the learned template of the checkpoint
    atlas_mean.nii.gz  mean of evaluation.fields.warp(img, fwd, 1) (= the evaluator's default atlas)
    atlas_seg.nii.gz   evaluation.metrics.MajorityVote of the warped labels
    run_info.json      checkpoint, iteration, config, convention, template statistics, per-subject timing,
                       |fwd| and TF-vs-scipy moved difference, GPU peak, versions (written last)

Convention (convert.py): ``--components xyz --signs +++ --units mm``; voxel displacement x spacing = mm.

    python baselines/atlasgan/predict_atlasgan.py --run-dir RUN --processed-dir .../data/processed/mindboggle \\
        --out OUT [--ckpt RUN/ckpt_keep/ckpt-0050000] [--max-subjects 4] [--device auto|cpu|gpu]
Exit status: 0 done, 2 bad input (run dir / checkpoint / grid / no subjects / no GPU).
"""
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from baselines.atlasgan import tfenv  # noqa: E402  (imports tensorflow)
from baselines.atlasgan import convert as C  # noqa: E402
from baselines.atlasgan import model as M  # noqa: E402
from baselines.atlasgan.third_party.atlasgan_neeldey import UPSTREAM_COMMIT, UPSTREAM_URL  # noqa: E402
from evaluation import fields as F  # noqa: E402  (numpy/scipy only)
from evaluation.metrics import MajorityVote  # noqa: E402

CLIP_THRESHOLD = 1e-2  # networks.py clip mask: linear average > 1e-2 (template statistics mask)


class InputError(ValueError):
    """Bad run dir / checkpoint / grid (main returns exit status 2)."""


# ------------------------------------------------------------------ data
def find_subjects(processed_dir, label_name, subjects_file=None):
    """Rule of baselines/aladdin/predict_aladdin.find_subjects (re-implemented: that module imports torch):
    sorted folders with image.nii.gz; labels_<label_name>.nii.gz when present; optional list of folder
    names (``<name>`` or ``<name>_T1w``)."""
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
        lab = os.path.join(processed_dir, d, "labels_%s.nii.gz" % label_name)
        subs.append({"dir": d, "image": os.path.join(processed_dir, d, "image.nii.gz"),
                     "labels": lab if os.path.isfile(lab) else None})
    return subs


def save_nii(arr, affine, path):
    nib.save(nib.Nifti1Image(arr, affine), path)


def interior(shape, disp, margin=2):
    """Voxels >= margin from the border whose sample point x + disp stays >= 1 voxel inside (where the
    voxelmorph edge clamp and scipy's constant padding cannot differ)."""
    shape = np.asarray(shape)
    g = np.moveaxis(np.indices(tuple(shape)), 0, -1).astype(np.float32)
    m = np.all((g >= margin) & (g <= shape - 1 - margin), -1)
    s = g + disp
    return m & np.all((s >= 1) & (s <= shape - 2), -1)


class _Warper(object):
    """Standalone voxelmorph SpatialTransformer (linear, edge clamp) under one tf.function, for field_fn runs
    without a generator; the same op as TemplateFields.warp."""

    def __init__(self):
        import tensorflow as tf
        from baselines.atlasgan import vxm_ops
        self._st = vxm_ops.SpatialTransformer(name="predict_transformer")
        self._fn = tf.function(lambda vol, disp: self._st([vol, disp]))

    def __call__(self, vol, disp):
        import tensorflow as tf
        v = tf.constant(np.ascontiguousarray(vol, np.float32)[None, ..., None])
        d = tf.constant(np.ascontiguousarray(disp, np.float32)[None])
        return self._fn(v, d).numpy()[0, ..., 0]


# ------------------------------------------------------------------ checkpoint
def load_run(run_dir, ckpt=None):
    """Generator of a train_atlasgan.py run -> (TemplateFields, linear average [X,Y,Z] float32, ckpt_info).
    ``ckpt``: checkpoint prefix (e.g. RUN/ckpt_keep/ckpt-0050000), default the latest in RUN/ckpt. Only the
    generator is restored (expect_partial: discriminator / optimisers are skipped); the iteration comes from the
    checkpoint. Raises InputError when something is missing or inconsistent."""
    import tensorflow as tf
    run_dir = os.path.abspath(run_dir)
    cfg_path = os.path.join(run_dir, "config.json")
    avg_path = os.path.join(run_dir, "linear_average.npy")
    for p in (cfg_path, avg_path):
        if not os.path.isfile(p):
            raise InputError("missing %s (not a train_atlasgan.py run dir?)" % p)
    with open(cfg_path) as f:
        cfg = json.load(f)
    arch = dict(M.ARCH_DEFAULTS)
    arch.update(cfg.get("arch") or {})
    try:
        shape = M.check_shape(cfg["shape"])
    except (KeyError, ValueError) as e:
        raise InputError("config.json shape: %s" % e)
    prefix = ckpt if ckpt else tf.train.latest_checkpoint(os.path.join(run_dir, "ckpt"))
    if not prefix:
        raise InputError("no checkpoint in %s" % os.path.join(run_dir, "ckpt"))
    if not os.path.isfile(prefix + ".index"):
        raise InputError("checkpoint %s not found (%s.index missing)" % (prefix, prefix))
    avg = np.load(avg_path)
    if avg.shape != shape:
        raise InputError("linear_average.npy grid %s != config grid %s" % (avg.shape, shape))
    gen = M.build_generator(shape, g_ch=arch["g_ch"], gen_config=arch["gen_config"], clip=arch["clip"],
                            init=arch["init"])
    iteration = tf.Variable(0, dtype=tf.int64, trainable=False, name="iteration")
    status = tf.train.Checkpoint(generator=gen, iteration=iteration).restore(prefix)
    status.assert_existing_objects_matched().expect_partial()
    tfields = M.TemplateFields(gen, int_steps=arch["int_steps"], zoom=arch["zoom"])
    info = {"checkpoint": os.path.abspath(prefix), "iteration": int(iteration.numpy()), "run_dir": run_dir,
            "arch": arch, "shape": list(shape), "affine": cfg.get("affine"), "config": cfg.get("args"),
            "total_iterations": cfg.get("total_iterations"), "training_repo_sha": cfg.get("repo_sha"),
            "linear_average": cfg.get("linear_average")}
    return tfields, avg.astype(np.float32), info


def template_stats(template, avg=None, spacing=(1.0, 1.0, 1.0)):
    """Template statistics inside the clip mask (linear average > 1e-2; without avg: template != 0)."""
    mask = (avg > CLIP_THRESHOLD) if avg is not None else (template != 0)
    if not mask.any():
        mask = np.ones(template.shape, bool)
    tm = template[mask]
    grad = np.gradient(template.astype(np.float64), *[float(s) for s in spacing])
    gmag = np.sqrt(sum(g * g for g in grad))[mask]
    return {"mask": "linear average > 0.01" if avg is not None else "template != 0", "n_voxels": int(mask.sum()),
            "min": float(tm.min()), "max": float(tm.max()), "mean": float(tm.mean()), "std": float(tm.std()),
            "frac_neg": float(np.mean(tm < 0)), "frac_above_1": float(np.mean(tm > 1)), "grad": float(gmag.mean()),
            "whole_grid_min": float(template.min()), "whole_grid_max": float(template.max())}


# ------------------------------------------------------------------ pipeline
def run(subs, out, tfields=None, avg=None, template=None, field_fn=None, ckpt_info=None, write_moved=True,
        device="auto", log=print):
    """Register ``subs`` (find_subjects records) to the learned template and write the layout of the module
    docstring to ``out``. Normal use: ``tfields`` (model.TemplateFields of the restored generator) and ``avg``
    (the run's linear average). Self-test: ``template`` [X,Y,Z] and ``field_fn(i, img [X,Y,Z]) -> (inv_vox,
    fwd_vox)`` [X,Y,Z,3] voxel fields replace the network (moved then uses a standalone voxelmorph
    SpatialTransformer). ``ckpt_info``: dict of load_run (affine, iteration, ...). Returns the run_info dict.
    Raises InputError on a grid mismatch."""
    ckpt_info = dict(ckpt_info or {})
    if tfields is None and (template is None or field_fn is None):
        raise ValueError("run() needs tfields + avg, or template + field_fn")
    if tfields is not None and avg is None and (template is None or field_fn is None):
        raise ValueError("run() with tfields needs the linear average avg")
    if not subs:
        raise InputError("no subjects")
    shape = tuple(tfields.shape) if tfields is not None else tuple(np.asarray(template).shape)
    img0 = nib.load(subs[0]["image"])
    affine = np.asarray(img0.affine, np.float64)
    if tuple(img0.shape[:3]) != shape or len(img0.shape) != 3:
        raise InputError("image grid %s != checkpoint grid %s" % (tuple(img0.shape), shape))
    sp = C.spacing_of(affine)
    warnings_ = []
    train_aff = ckpt_info.get("affine")
    if train_aff is not None and np.abs(np.asarray(train_aff, np.float64) - affine).max() > 1e-3:
        w = ("WARNING: subject affine differs from the checkpoint's training affine by %.4g "
             "(grids match in voxels; fields are written with the subject affine)"
             % float(np.abs(np.asarray(train_aff, np.float64) - affine).max()))
        log(w)
        warnings_.append(w)
    own_net = field_fn is None
    warp_tf = tfields.warp if tfields is not None else _Warper()
    tfenv.reset_peak()
    t0 = time.time()
    if template is None:
        template = tfields.template(avg)
    template = np.asarray(template, np.float32)
    if template.shape != shape:
        raise InputError("template grid %s != checkpoint grid %s" % (template.shape, shape))
    t_template = time.time() - t0
    os.makedirs(out, exist_ok=True)
    n = len(subs)
    atlas_sum = np.zeros(shape, np.float64)
    moved_labs, per = [], []
    for i, s in enumerate(subs):
        im = nib.load(s["image"])
        if tuple(im.shape) != shape or not np.allclose(im.affine, affine, atol=1e-4):
            raise InputError("%s: grid %s / affine differ from the first subject" % (s["image"], im.shape))
        img = np.asarray(im.dataobj, np.float32).reshape(shape)
        tf_ = time.time()
        mv_t = None
        if own_net:
            fd = tfields.fields(img, avg)
            inv_vox, fwd_vox = fd["inv_vox"], fd["fwd_vox"]
            mv_t = fd["moved"] if write_moved else None  # TemplateFields: SpatialTransformer(img, fwd)
            del fd
        else:
            inv_vox, fwd_vox = field_fn(i, img)
        t_net = time.time() - tf_
        if mv_t is None and write_moved:
            mv_t = warp_tf(img, np.asarray(fwd_vox, np.float32))
        cv = C.vxm_to_canonical(inv_vox, fwd_vox, sp)
        del inv_vox, fwd_vox
        save_nii(cv["fwd_mm"], affine, os.path.join(out, s["dir"] + "_fwd.nii.gz"))
        save_nii(cv["inv_mm"], affine, os.path.join(out, s["dir"] + "_inv.nii.gz"))
        moved = F.warp(img, cv["fwd_vox"], 1)
        atlas_sum += moved
        rec = {"subject_dir": s["dir"], "forward_s": t_net,
               "fwd_mean_mm": float(F.norm_mm(cv["fwd_vox"], sp).mean()),
               "inv_mean_mm": float(F.norm_mm(cv["inv_vox"], sp).mean())}
        if mv_t is not None:
            save_nii(np.asarray(mv_t, np.float32), affine, os.path.join(out, s["dir"] + "_moved.nii.gz"))
            m = interior(shape, cv["fwd_vox"])
            rec["moved_tf_vs_scipy_max"] = float(np.abs(mv_t - moved)[m].max()) if m.any() else None
            rec["moved_compare_frac"] = float(m.mean())
        if s["labels"]:
            lab = np.rint(np.asarray(nib.load(s["labels"]).dataobj, np.float32)).astype(np.int32).reshape(shape)
            ml = F.warp(lab, cv["fwd_vox"], 0)
            moved_labs.append(ml)
            save_nii(ml, affine, os.path.join(out, s["dir"] + "_moved_seg.nii.gz"))
        rec["total_s"] = time.time() - tf_
        per.append(rec)
        log("%d/%d %s  forward %.2f s  |fwd| mean %.2f mm%s  (%.1f s)" % (
            i + 1, n, s["dir"], t_net, rec["fwd_mean_mm"],
            "  moved tf-scipy max %.2e" % rec["moved_tf_vs_scipy_max"]
            if rec.get("moved_tf_vs_scipy_max") is not None else "", time.time() - t0))
    save_nii(template, affine, os.path.join(out, "atlas.nii.gz"))
    save_nii((atlas_sum / n).astype(np.float32), affine, os.path.join(out, "atlas_mean.nii.gz"))
    if len(moved_labs) == n:
        seg = MajorityVote(np.stack(moved_labs)).full()
        save_nii(seg.astype(np.int32), affine, os.path.join(out, "atlas_seg.nii.gz"))
    else:
        w = "WARNING: labels missing for %d subjects -> no atlas_seg.nii.gz" % (n - len(moved_labs))
        log(w)
        warnings_.append(w)
    del moved_labs
    fw = [r["forward_s"] for r in per]
    md = [r["moved_tf_vs_scipy_max"] for r in per if r.get("moved_tf_vs_scipy_max") is not None]
    info = {"checkpoint": ckpt_info.get("checkpoint"), "iteration": ckpt_info.get("iteration"),
            "run_dir": ckpt_info.get("run_dir"), "arch": ckpt_info.get("arch"), "config": ckpt_info.get("config"),
            "total_iterations": ckpt_info.get("total_iterations"),
            "training_repo_sha": ckpt_info.get("training_repo_sha"),
            "linear_average": ckpt_info.get("linear_average"),
            "upstream": {"url": UPSTREAM_URL, "commit": UPSTREAM_COMMIT}, "device": device,
            "network": "checkpoint" if own_net else "field_fn (self-test)",
            "convention": C.CONVENTION_FLAGS, "grid": list(shape), "spacing": sp.tolist(),
            "affine": affine.tolist(), "warnings": warnings_, "n_subjects": n,
            "subjects": [s["dir"] for s in subs], "write_moved": bool(write_moved),
            "fields": "inv = rescale(VecInt(+v)) (subject grid, subject -> template), fwd = rescale(VecInt(-v)) "
                      "(template grid, template -> subject); voxel x spacing = mm",
            "moved": "voxelmorph SpatialTransformer(image, fwd) (Atlas-GAN's own TF warp, linear, edge clamp)",
            "atlas": "learned template of the checkpoint (generator output 2, training=False)",
            "atlas_mean": "mean of evaluation.fields.warp(img, fwd, 1)",
            "template_stats": template_stats(template, avg if own_net else None, sp),
            "moved_tf_vs_scipy_max": max(md) if md else None,
            "timings": {"total_s": time.time() - t0, "template_s": t_template, "forward_mean_s": float(np.mean(fw)),
                        "forward_median_s": float(np.median(fw)), "forward_max_s": float(np.max(fw))},
            "per_subject": per, "gpu_peak_mib": tfenv.gpu_peak_mib(), "versions": tfenv.versions(),
            "repo_sha": os.environ.get("BGR_REPO_SHA")}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


# ------------------------------------------------------------------ CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", required=True, help="train_atlasgan.py run dir (config.json, linear_average.npy, ckpt/)")
    p.add_argument("--ckpt", default=None,
                   help="checkpoint prefix (default: the latest in RUN/ckpt; e.g. RUN/ckpt_keep/ckpt-0050000)")
    p.add_argument("--processed-dir", required=True, help="e.g. .../data/processed/mindboggle")
    p.add_argument("--out", required=True)
    p.add_argument("--label-name", default="dkt31aseg")
    p.add_argument("--subjects-file", default=None, help="optional list of subject folder names")
    p.add_argument("--max-subjects", type=int, default=0, help="first N subjects only (smoke; 0 = all)")
    p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--no-moved", dest="write_moved", action="store_false",
                   help="do not write <subject_dir>_moved.nii.gz (check-convention and moved_detail need them)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    tfenv.setup()
    try:
        scope = tfenv.device_scope(a.device)
    except RuntimeError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    try:
        subs = find_subjects(a.processed_dir, a.label_name, a.subjects_file)
    except OSError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    if a.max_subjects:
        subs = subs[:a.max_subjects]
    if not subs:
        print("ERROR: no subjects in %s" % a.processed_dir, file=sys.stderr)
        return 2
    missing = [s["dir"] for s in subs if not s["labels"]]
    if missing:
        print("WARNING: no labels_%s for %d subjects -> no moved_seg / atlas_seg" % (a.label_name, len(missing)))
    log = lambda *m: print(*m, flush=True)  # noqa: E731
    try:
        with scope:
            cfg_path = os.path.join(a.run_dir, "config.json")
            if os.path.isfile(cfg_path):  # cheap grid check before building the generator
                with open(cfg_path) as f:
                    want = tuple(int(d) for d in json.load(f).get("shape") or ())
                have = tuple(nib.load(subs[0]["image"]).shape)
                if want and have != want:
                    raise InputError("image grid %s != checkpoint grid %s" % (have, want))
            tfields, avg, info = load_run(a.run_dir, a.ckpt)
            log("subjects %d  grid %s  checkpoint %s (iteration %s)  device %s" % (
                len(subs), "x".join(map(str, tfields.shape)), info["checkpoint"], info["iteration"], a.device))
            run(subs, a.out, tfields=tfields, avg=avg, ckpt_info=info, write_moved=a.write_moved, device=a.device,
                log=log)
    except InputError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    print("done: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
