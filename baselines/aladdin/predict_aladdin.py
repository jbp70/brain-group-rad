"""Aladdin baseline inference on the processed Mindboggle grid, in our field layout.

Registers every subject to the LEARNED atlas of a train_aladdin.py checkpoint (one network pass
per subject: pos, neg = SVF_resid(cat(atlas, image))) and writes, in ``--out``:

    <subject_dir>_fwd.nii.gz   [X,Y,Z,3] float32 mm   neg flow: atlas grid, atlas -> subject
    <subject_dir>_inv.nii.gz   [X,Y,Z,3] float32 mm   pos flow: subject grid, subject -> atlas
    <subject_dir>_moved.nii.gz                         Aladdin's OWN warp Bilinear(border)(img, neg + id)
                                                       (so check-convention tests our conversion)
    <subject_dir>_moved_seg.nii.gz                     labels pulled with evaluation.fields.warp order 0
    atlas.nii.gz       the learned atlas of the checkpoint
    atlas_mean.nii.gz  mean of evaluation.fields.warp(img, fwd, 1) (= the evaluator's default atlas)
    atlas_seg.nii.gz   evaluation.metrics.MajorityVote of the warped labels
    run_info.json      checkpoint, config, convention, per-subject timing and torch-vs-scipy moved
                       difference, GPU peak, versions (written last)

Convention (convert.py): ``--components xyz --signs +++ --units mm``. Conversion: fwd = neg flow,
inv = pos flow, voxel displacement = flow_c * (n_c - 1) / 2, mm = voxel * spacing.

    python baselines/aladdin/predict_aladdin.py --ckpt RUN/ckpt/last.pt \\
        --processed-dir .../data/processed/mindboggle --out OUT [--max-subjects 4] [--device cuda]
Exit status: 0 done, 2 bad input (grid / shape / CUDA / no subjects).
"""
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402  (numpy/scipy only)
from evaluation.metrics import MajorityVote  # noqa: E402
from baselines.aladdin import convert as C  # noqa: E402
from baselines.aladdin import core  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import UPSTREAM_COMMIT  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import utils as U  # noqa: E402
from baselines.aladdin.train_aladdin import versions  # noqa: E402


class InputError(ValueError):
    """Bad input grid / shape (main returns exit status 2)."""


# ------------------------------------------------------------------ data
def find_subjects(processed_dir, label_name, subjects_file=None):
    """Same rule as baselines/brainmorph/run_brainmorph.find_subjects: sorted folders with
    image.nii.gz; labels_<label_name>.nii.gz when present; optional list of folder names
    (``<name>`` or ``<name>_T1w``)."""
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
    """Voxels >= margin from the border whose sample point x + disp stays >= 1 voxel inside
    (where Aladdin's border padding and scipy's constant padding cannot differ)."""
    shape = np.asarray(shape)
    g = np.moveaxis(np.indices(tuple(shape)), 0, -1).astype(np.float32)
    m = np.all((g >= margin) & (g <= shape - 1 - margin), -1)
    s = g + disp
    return m & np.all((s >= 1) & (s <= shape - 2), -1)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


# ------------------------------------------------------------------ pipeline
def run(subs, out, ckpt, device="cpu", amp=None, write_moved=True, field_fn=None, ckpt_path=None, log=print):
    """Register ``subs`` (find_subjects records) to the checkpoint's learned atlas and write the
    layout of the module docstring to ``out``. ``ckpt``: dict of core.load_ckpt (keys atlas,
    shape, affine, amp, int_steps, model unless field_fn is given, optional iteration /
    atlas_updates / config). ``field_fn(i, img [1, 1, X, Y, Z] on device) -> (pos, neg)``
    [1, 3, X, Y, Z] replaces the network (self-test). Returns the run_info dict.
    Raises InputError on a grid / shape mismatch."""
    device = torch.device(device)
    shape = tuple(int(s) for s in ckpt["shape"])
    amp = bool(ckpt.get("amp", False)) if amp is None else bool(amp)
    if amp and device.type != "cuda":
        log("WARNING: --amp ignored on %s" % device)
        amp = False
    if not subs:
        raise InputError("no subjects")
    img0 = nib.load(subs[0]["image"])
    affine = np.asarray(img0.affine, np.float64)
    if tuple(img0.shape[:3]) != shape:
        raise InputError("image grid %s != checkpoint grid %s" % (tuple(img0.shape[:3]), shape))
    sp = C.spacing_of(affine)
    warnings_ = []
    train_aff = ckpt.get("affine")
    if train_aff is not None and np.abs(np.asarray(train_aff, np.float64) - affine).max() > 1e-3:
        w = ("WARNING: subject affine differs from the checkpoint's training affine by %.4g "
             "(grids match in voxels; fields are written with the subject affine)"
             % float(np.abs(np.asarray(train_aff, np.float64) - affine).max()))
        log(w)
        warnings_.append(w)
    atlas_t = ckpt["atlas"]["atlas"].detach().float().to(device)
    while atlas_t.dim() < 5:
        atlas_t = atlas_t[None]
    if tuple(atlas_t.shape[2:]) != shape:
        raise InputError("checkpoint atlas grid %s != checkpoint shape %s" % (tuple(atlas_t.shape[2:]), shape))
    own_net = field_fn is None
    if own_net:
        model = core.build_model(shape, device, int(ckpt.get("int_steps", 7)))
        model.load_state_dict(ckpt["model"])
        model.eval()

        def field_fn(i, x):
            return core.fields(model, atlas_t, x, amp)
    id_map = U.gen_identity_map(shape, 1.0)[None].to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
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
        x = torch.from_numpy(img)[None, None].to(device)
        _sync(device)
        tf = time.time()
        pos, neg = field_fn(i, x)
        _sync(device)
        t_net = time.time() - tf
        pos, neg = pos.float(), neg.float()
        mv_t = core.moved_torch(x, neg, id_map)[0, 0].cpu().numpy() if write_moved else None
        cv = C.aladdin_to_canonical(pos.cpu().numpy(), neg.cpu().numpy(), shape, sp)
        del pos, neg, x
        save_nii(cv["fwd_mm"], affine, os.path.join(out, s["dir"] + "_fwd.nii.gz"))
        save_nii(cv["inv_mm"], affine, os.path.join(out, s["dir"] + "_inv.nii.gz"))
        moved = F.warp(img, cv["fwd_vox"], 1)
        atlas_sum += moved
        rec = {"subject_dir": s["dir"], "forward_s": t_net,
               "fwd_mean_mm": float(F.norm_mm(cv["fwd_vox"], sp).mean())}
        if mv_t is not None:
            save_nii(mv_t.astype(np.float32), affine, os.path.join(out, s["dir"] + "_moved.nii.gz"))
            m = interior(shape, cv["fwd_vox"])
            rec["moved_torch_vs_scipy_max"] = float(np.abs(mv_t - moved)[m].max()) if m.any() else None
            rec["moved_compare_frac"] = float(m.mean())
        if s["labels"]:
            lab = np.rint(np.asarray(nib.load(s["labels"]).dataobj, np.float32)).astype(np.int32).reshape(shape)
            ml = F.warp(lab, cv["fwd_vox"], 0)
            moved_labs.append(ml)
            save_nii(ml, affine, os.path.join(out, s["dir"] + "_moved_seg.nii.gz"))
        rec["total_s"] = time.time() - tf
        per.append(rec)
        log("%d/%d %s  forward %.2f s  |fwd| mean %.2f mm%s  (%.1f s)" % (
            i + 1, n, s["dir"], t_net, rec["fwd_mean_mm"],
            "  moved torch-scipy max %.2e" % rec["moved_torch_vs_scipy_max"]
            if rec.get("moved_torch_vs_scipy_max") is not None else "", time.time() - t0))
    save_nii(atlas_t[0, 0].cpu().numpy().astype(np.float32), affine, os.path.join(out, "atlas.nii.gz"))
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
    md = [r["moved_torch_vs_scipy_max"] for r in per if r.get("moved_torch_vs_scipy_max") is not None]
    info = {"checkpoint": os.path.abspath(ckpt_path) if ckpt_path else None,
            "iteration": ckpt.get("iteration"), "atlas_updates": ckpt.get("atlas_updates"),
            "config": ckpt.get("config"), "upstream_commit": ckpt.get("upstream_commit", UPSTREAM_COMMIT),
            "int_steps": int(ckpt.get("int_steps", 7)), "amp": amp, "device": str(device),
            "network": "checkpoint" if own_net else "field_fn (self-test)",
            "convention": C.CONVENTION_FLAGS, "grid": list(shape), "spacing": sp.tolist(),
            "affine": affine.tolist(), "warnings": warnings_, "n_subjects": n,
            "subjects": [s["dir"] for s in subs], "write_moved": bool(write_moved),
            "moved": "Bilinear(zero_boundary=False)(image, neg_flow + id) (Aladdin's own warp)",
            "atlas": "learned atlas of the checkpoint", "atlas_mean": "mean of evaluation.fields.warp(img, fwd, 1)",
            "moved_torch_vs_scipy_max": max(md) if md else None,
            "timings": {"total_s": time.time() - t0, "forward_mean_s": float(np.mean(fw)),
                        "forward_median_s": float(np.median(fw)), "forward_max_s": float(np.max(fw))},
            "per_subject": per, "versions": versions(), "repo_sha": os.environ.get("BGR_REPO_SHA")}
    if device.type == "cuda":
        info["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 2.0 ** 30
        info["gpu_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2.0 ** 30
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


# ------------------------------------------------------------------ CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, help="checkpoint of train_aladdin.py (ckpt/last.pt or ckpt/best.pt)")
    p.add_argument("--processed-dir", required=True, help="e.g. .../data/processed/mindboggle")
    p.add_argument("--out", required=True)
    p.add_argument("--label-name", default="dkt31aseg")
    p.add_argument("--subjects-file", default=None, help="optional list of subject folder names")
    p.add_argument("--max-subjects", type=int, default=0, help="first N subjects only (smoke; 0 = all)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", choices=("auto", "true", "false"), default="auto",
                   help="network body under fp16 autocast (auto = the checkpoint's training setting)")
    p.add_argument("--no-moved", dest="write_moved", action="store_false",
                   help="do not write <subject_dir>_moved.nii.gz (check-convention needs them)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: CUDA not available (use --device cpu)", file=sys.stderr)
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
    ck = core.load_ckpt(a.ckpt)
    amp = None if a.amp == "auto" else a.amp == "true"
    print("subjects %d  grid %s  checkpoint %s (iteration %s, atlas updates %s)  device %s" % (
        len(subs), tuple(ck["shape"]), a.ckpt, ck.get("iteration"), ck.get("atlas_updates"), a.device), flush=True)
    try:
        run(subs, a.out, ck, a.device, amp, a.write_moved, ckpt_path=a.ckpt,
            log=lambda *m: print(*m, flush=True))
    except InputError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    print("done: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
