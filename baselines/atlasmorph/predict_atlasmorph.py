"""AtlasMorph baseline inference on the processed Mindboggle grid, in our field layout (TF 2.10).

Registers every subject to the LEARNED intensity template of a train_atlasmorph.py checkpoint (one
network pass per subject: the U-Net of concat[template, image] -> SVF -> scaling and squaring of +v and
-v) and writes, in ``--out``:

    <subject_dir>_fwd.nii.gz   [X,Y,Z,3] float32 mm   neg_flow: template grid, template -> subject
    <subject_dir>_inv.nii.gz   [X,Y,Z,3] float32 mm   pos_flow: subject grid, subject -> template
    <subject_dir>_moved.nii.gz                         VoxelMorph's OWN warp y_target =
                                                       SpatialTransformer(image, neg_flow) (linear,
                                                       nearest extrapolation), so check-convention tests
                                                       our conversion independently
    <subject_dir>_moved_seg.nii.gz                     labels pulled with evaluation.fields.warp order 0
    atlas.nii.gz       the learned intensity template of the checkpoint
    atlas_mean.nii.gz  mean of evaluation.fields.warp(img, fwd, 1) (= the evaluator's default atlas)
    atlas_seg.nii.gz   evaluation.metrics.MajorityVote of the warped labels (the learned train18 label
                       template is not used: our protocol builds the atlas labels from the group)
    run_info.json      checkpoint, iteration, config, upstream commits, convention, per-subject timing
                       and VoxelMorph-vs-scipy moved difference, GPU peak, versions, warnings (last)

Convention (convert.py, plan D5): ``--components xyz --signs +++ --units mm``; fwd = neg_flow,
inv = pos_flow, mm = voxels x spacing. No TTA, no re-centring.

    python baselines/atlasmorph/predict_atlasmorph.py --ckpt RUN/ckpt \\
        --processed-dir .../data/processed/mindboggle --out OUT [--max-subjects 4] [--device gpu]
Exit status: 0 done, 2 bad input (grid / checkpoint / device / no subjects).
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402  (numpy/scipy only)
from evaluation.metrics import MajorityVote  # noqa: E402
from baselines.atlasmorph import config as CFG  # noqa: E402
from baselines.atlasmorph import convert as C  # noqa: E402


class InputError(ValueError):
    """Bad input grid / checkpoint (main returns exit status 2)."""


# ------------------------------------------------------------------ data
def find_subjects(processed_dir, label_name, subjects_file=None):
    """Same rule as baselines/aladdin/predict_aladdin.find_subjects (copied: that module imports torch):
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
    """Voxels >= margin from the border whose sample point x + disp stays >= 1 voxel inside (where
    VoxelMorph's nearest extrapolation and scipy's constant padding cannot differ)."""
    shape = np.asarray(shape)
    g = np.moveaxis(np.indices(tuple(shape)), 0, -1).astype(np.float32)
    m = np.all((g >= margin) & (g <= shape - 1 - margin), -1)
    s = g + disp
    return m & np.all((s >= 1) & (s <= shape - 2), -1)


# ------------------------------------------------------------------ checkpoint / network
def load_checkpoint(path):
    """--ckpt (directory -> latest checkpoint, or a prefix) -> dict(model, prefix, run_dir, config,
    iteration). The model is rebuilt from <run>/config.json (shape, n_classes, mean_cap) and restored
    with expect_partial (the optimizer state is not needed); every model variable must be matched.
    Raises InputError when the checkpoint or config.json is missing or does not match."""
    import tensorflow as tf
    from baselines.atlasmorph import core
    prefix = core.latest_checkpoint(path)
    if prefix is None:
        raise InputError("no checkpoint at %s (a <run>/ckpt directory or a ckpt-<N> prefix)" % path)
    prefix = os.path.abspath(prefix)
    run_dir = os.path.dirname(os.path.dirname(prefix))
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise InputError("missing %s (the run directory of %s)" % (cfg_path, prefix))
    with open(cfg_path) as f:
        config = json.load(f)
    shape = tuple(int(s) for s in config["shape"])
    n_classes = int(config.get("n_classes", CFG.N_CLASSES))
    mean_cap = config.get("args", {}).get("mean_cap", CFG.MEAN_CAP)
    model = core.AtlasMorphModel(shape, n_classes=n_classes, mean_cap=mean_cap)
    iteration = tf.Variable(0, dtype=tf.int64, trainable=False, name="iteration")
    ck = tf.train.Checkpoint(model=model.train_model, iteration=iteration)
    try:
        status = ck.restore(prefix)
        status.assert_existing_objects_matched()
        status.expect_partial()
    except (AssertionError, ValueError, tf.errors.OpError) as e:
        raise InputError("checkpoint %s does not match %s: %s" % (prefix, cfg_path, str(e)[:500]))
    return {"model": model, "prefix": prefix, "run_dir": run_dir, "config": config,
            "iteration": int(iteration.numpy())}


def make_field_fn(model):
    """field_fn(i, img [X, Y, Z]) -> (pos, neg [X, Y, Z, 3] voxels, y_target [X, Y, Z]) numpy float32,
    with a compiled sub-model of infer_model without the label-template warp (not needed here)."""
    import tensorflow as tf
    sub = tf.keras.Model(model.infer_model.inputs, model.infer_model.outputs[:3], name="atlasmorph_fields")
    fn = tf.function(lambda t: sub(t, training=False))
    shape = model.shape

    def field_fn(i, img):
        out = fn(tf.constant(np.asarray(img, np.float32).reshape((1,) + shape + (1,))))
        return out[0].numpy()[0], out[1].numpy()[0], out[2].numpy()[0, ..., 0]
    return field_fn


# ------------------------------------------------------------------ pipeline
def run(subs, out, model, ckpt=None, write_moved=True, field_fn=None, log=print):
    """Register ``subs`` (find_subjects records) to the learned template of ``model``
    (core.AtlasMorphModel) and write the layout of the module docstring to ``out``. ``ckpt``: the
    dict of load_checkpoint (prefix, run_dir, config, iteration) or None. ``field_fn(i, img) ->
    (pos, neg, moved)`` replaces the network (self-test). Returns the run_info dict.
    Raises InputError on a grid mismatch (before anything is written)."""
    from baselines.atlasmorph import core
    shape = tuple(model.shape)
    ckpt = ckpt or {}
    config = ckpt.get("config") or {}
    if not subs:
        raise InputError("no subjects")
    img0 = nib.load(subs[0]["image"])
    affine = np.asarray(img0.affine, np.float64)
    if tuple(img0.shape[:3]) != shape:
        raise InputError("image grid %s != checkpoint grid %s" % (tuple(img0.shape[:3]), shape))
    sp = C.spacing_of(affine)
    warnings_ = []
    train_aff = config.get("affine")
    if train_aff is not None and np.abs(np.asarray(train_aff, np.float64) - affine).max() > 1e-3:
        w = ("WARNING: subject affine differs from the checkpoint's training affine by %.4g "
             "(grids match in voxels; fields are written with the subject affine)"
             % float(np.abs(np.asarray(train_aff, np.float64) - affine).max()))
        log(w)
        warnings_.append(w)
    own_net = field_fn is None
    if own_net:
        field_fn = make_field_fn(model)
    template = model.template()
    core.gpu_reset()
    os.makedirs(out, exist_ok=True)
    n = len(subs)
    atlas_sum = np.zeros(shape, np.float64)
    moved_labs, per = [], []
    t0 = time.time()
    for i, s in enumerate(subs):
        im = nib.load(s["image"])
        if tuple(im.shape[:3]) != shape or not np.allclose(im.affine, affine, atol=1e-4):
            raise InputError("%s: grid %s / affine differ from the first subject" % (s["image"], im.shape))
        img = np.asarray(im.dataobj, np.float32).reshape(shape)
        ts = time.time()
        pos, neg, mv = field_fn(i, img)
        t_net = time.time() - ts
        cv = C.vxm_to_canonical(pos, neg, sp)
        del pos, neg
        save_nii(cv["fwd_mm"], affine, os.path.join(out, s["dir"] + "_fwd.nii.gz"))
        save_nii(cv["inv_mm"], affine, os.path.join(out, s["dir"] + "_inv.nii.gz"))
        moved = F.warp(img, cv["fwd_vox"], 1)
        atlas_sum += moved
        rec = {"subject_dir": s["dir"], "forward_s": t_net,
               "fwd_mean_mm": float(F.norm_mm(cv["fwd_vox"], sp).mean())}
        mv = np.asarray(mv, np.float32).reshape(shape)
        m = interior(shape, cv["fwd_vox"])
        rec["moved_vxm_vs_scipy_max"] = float(np.abs(mv - moved)[m].max()) if m.any() else None
        rec["moved_compare_frac"] = float(m.mean())
        if write_moved:
            save_nii(mv, affine, os.path.join(out, s["dir"] + "_moved.nii.gz"))
        if s["labels"]:
            lab = np.rint(np.asarray(nib.load(s["labels"]).dataobj, np.float32)).astype(np.int32).reshape(shape)
            ml = F.warp(lab, cv["fwd_vox"], 0)
            moved_labs.append(ml)
            save_nii(ml, affine, os.path.join(out, s["dir"] + "_moved_seg.nii.gz"))
        rec["total_s"] = time.time() - ts
        per.append(rec)
        log("%d/%d %s  forward %.2f s  |fwd| mean %.2f mm%s  (%.1f s)" % (
            i + 1, n, s["dir"], t_net, rec["fwd_mean_mm"],
            "  moved vxm-scipy max %.2e" % rec["moved_vxm_vs_scipy_max"]
            if rec["moved_vxm_vs_scipy_max"] is not None else "", time.time() - t0))
    save_nii(template.astype(np.float32), affine, os.path.join(out, "atlas.nii.gz"))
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
    md = [r["moved_vxm_vs_scipy_max"] for r in per if r.get("moved_vxm_vs_scipy_max") is not None]
    info = {"checkpoint": ckpt.get("prefix"), "run_dir": ckpt.get("run_dir"), "iteration": ckpt.get("iteration"),
            "config": config or None, "variant": config.get("variant"),
            "upstream": config.get("upstream", CFG.UPSTREAM), "papers": CFG.PAPERS,
            "network": "checkpoint" if own_net else "field_fn (self-test)",
            "n_classes": int(model.n_classes), "int_steps": CFG.INT_STEPS, "int_resolution": CFG.INT_RESOLUTION,
            "convention": C.CONVENTION_FLAGS, "grid": list(shape), "spacing": sp.tolist(), "affine": affine.tolist(),
            "training_affine": train_aff, "warnings": warnings_, "n_subjects": n,
            "subjects": [s["dir"] for s in subs], "write_moved": bool(write_moved),
            "fields": "fwd = neg_flow (template grid, template -> subject), inv = pos_flow (subject grid, "
                      "subject -> template); voxels x spacing = mm",
            "moved": "y_target = SpatialTransformer(image, neg_flow) (VoxelMorph's own warp, nearest extrapolation)",
            "atlas": "learned intensity template of the checkpoint",
            "atlas_mean": "mean of evaluation.fields.warp(img, fwd, 1)",
            "atlas_seg": "MajorityVote of evaluation.fields.warp(labels, fwd, 0)",
            "tta": None, "recenter": None,
            "moved_vxm_vs_scipy_max": max(md) if md else None,
            "timings": {"total_s": time.time() - t0, "forward_mean_s": float(np.mean(fw)),
                        "forward_median_s": float(np.median(fw)), "forward_max_s": float(np.max(fw))},
            "per_subject": per, "gpu_peak_mib": core.gpu_peak_mib(), "versions": core.versions(),
            "repo_sha": os.environ.get("BGR_REPO_SHA")}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


# ------------------------------------------------------------------ CLI
def main(argv=None):
    a = CFG.build_predict_parser().parse_args(argv)
    from baselines.atlasmorph import core
    try:
        core.setup_device(a.device)
    except RuntimeError as e:
        print("ERROR: device setup failed: %s" % e, file=sys.stderr)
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
    try:
        ck = load_checkpoint(a.ckpt)
        print("subjects %d  grid %s  checkpoint %s (iteration %s, %s)  device %s" % (
            len(subs), tuple(ck["model"].shape), ck["prefix"], ck["iteration"], ck["config"].get("variant"),
            a.device), flush=True)
        run(subs, a.out, ck["model"], ck, a.write_moved, log=lambda *m: print(*m, flush=True))
    except InputError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    print("done: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
