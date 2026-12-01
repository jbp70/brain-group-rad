#!/usr/bin/env python3
"""Leave-one-out forward fit of a predicted group template (learned-template design 10, D6).

  python scripts/template_loo.py --predict-dir D --processed-dir P --out O
                                 [--checkpoint C | --checkpoint auto] [--subjects K] [--seed 0]
                                 [--subjects-file F] [--label-name dkt31aseg] [--lncc-window 9]

D = a `predict.py run --template jacw|learned` output folder: template_stats.npz (float32 sums
S_wW, S_w, S_W, S_WW, S_l, S_c of the group, n), <subject_dir>_moved.nii.gz and
<subject_dir>_fwd / _inv.nii.gz (mm, xyz +++, the predict.py convention), atlas.nii.gz.
For every (or K seeded) held-out subject k: subtract k's contributions from the sums (moved
image W_k, J_k = det D phi_k from its forward field, w_k = max(J_k, 0), log max(J_k, 1e-3),
[W_k > 0]; float64), n' = n - 1, statistics by `evaluation.atlas_stats.stats_from_sums` -> the
LOO plain mean, the LOO Jacobian-weighted mean A_J and, with a head, the LOO learned template
(`inference.template.apply_head`, the training normalisation). Each LOO template and the
inclusive ones (mean, A_J, learned with a head, and the written atlas.nii.gz) are warped into
subject k with its inverse field (`evaluation.fields.warp`, linear) and compared with the
subject's processed image inside image > 0: forward_lncc (`evaluation.metrics.lncc`, window
--lncc-window) and forward_ncc (global). The LOO templates never contain subject k, so a head
that copies members cannot win here: the learned LOO fit must beat the A_J LOO fit for the head
to count as a gain (summary 'guard').

--checkpoint C: a run checkpoint with a template head (`inference.loader.load_template_head`;
TensorFlow is imported only then). --checkpoint auto: the predict run's own checkpoint
(predict.json checkpoint.prefix) when predict.json template.used == learned, else no head.

Outputs in O: per_subject.csv (subject, fwd_lncc_<t>_loo, fwd_ncc_<t>_loo for t in mean, jacw
[, learned], fwd_lncc_<t>, fwd_ncc_<t> for t in mean, jacw [, learned], atlas) and summary.json
(inputs, per-column mean / std / median / n, guard: learned_minus_jacw_loo mean / std and the
fraction of subjects with learned LOO LNCC > A_J LOO LNCC; jacw_minus_mean_loo likewise).
Exit 1 with the path when an input file is missing (template_stats.npz, a subject's moved / fwd /
inv file, an image) or the subject count differs from the statistics' n; exit 2 for a head
problem (LoaderError). Python 3.8, numpy / scipy / nibabel.
"""
import argparse
import csv
import json
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import atlas_stats as AS  # noqa: E402
from evaluation import fields as F  # noqa: E402
from evaluation import metrics as M  # noqa: E402
from evaluation.evaluate import find_subjects  # noqa: E402

STATS_NAME = "template_stats.npz"
CONV = F.Convention("xyz", "+++", "mm")
KINDS_LOO = ("mean", "jacw", "learned")
KINDS_INCL = ("mean", "jacw", "learned", "atlas")


def load_volume(path, dtype=np.float32):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    a = np.asanyarray(nib.load(path).dataobj, dtype=dtype)
    return a.reshape(a.shape[:3])


def load_sums(path):
    """(float64 sums dict, n) of a template_stats.npz."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with np.load(path) as z:
        sums = {k: np.asarray(z[k], np.float64) for k in AS.SUM_KEYS}
        n = int(z["n"])
    return sums, n


def contributions(moved, fwd_vox):
    """One subject's terms of the six sums (float64), as `JacobianAtlasAccumulator.add`."""
    J = F.jacobian_det(np.asarray(fwd_vox, np.float32)).astype(np.float64)
    W = np.asarray(moved, np.float64)
    w = np.maximum(J, 0.0).astype(np.float32).astype(np.float64)
    return {"S_w": w, "S_wW": w * W, "S_W": W, "S_WW": W * W,
            "S_l": np.log(np.maximum(J, AS.LOGJ_FLOOR)), "S_c": (W > 0).astype(np.float64)}


def loo_stats(sums, n, contrib):
    """`stats_from_sums` of the group without one member (sums minus contrib, n - 1)."""
    s = {k: sums[k] - contrib[k] for k in AS.SUM_KEYS}
    return AS.stats_from_sums(s["S_wW"], s["S_w"], s["S_W"], s["S_WW"], s["S_l"], s["S_c"], n - 1)


def head_stats(st):
    """stats_from_sums keys -> the keys `inference.template.apply_head` reads."""
    return {"A_J": st["A"], "mean": st["M"], "SD": st["SD"], "L": st["L"], "support": st["support"],
            "mask": st["mask"]}


def templates(st, head, apply_head):
    """{mean, jacw[, learned]} of one set of statistics."""
    out = {"mean": st["M"], "jacw": st["A"]}
    if head is not None:
        out["learned"] = apply_head(head, head_stats(st))[0]
    return out


def forward_fit(T, inv_vox, image, window):
    """(forward LNCC, forward NCC) of template T warped into a subject (inv field) vs its image."""
    mask = image > 0
    if not mask.any():
        return float("nan"), float("nan")
    Fk = F.warp(np.asarray(T, np.float32), inv_vox, 1)
    return float(M.lncc(Fk, image, mask, window)), float(M.ncc(Fk, image, mask))


def _summ(vals):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)), "n": int(v.size)}


def _guard(rows, a, b):
    d = [r[a] - r[b] for r in rows if np.isfinite(r[a]) and np.isfinite(r[b])]
    if not d:
        return {"n": 0}
    d = np.asarray(d, np.float64)
    return {"mean": float(d.mean()), "std": float(d.std()), "frac_positive": float(np.mean(d > 0)), "n": int(d.size)}


def resolve_checkpoint(arg, predict_dir):
    """The head checkpoint: None, an explicit path, or 'auto' (predict.json; module docstring)."""
    if not arg:
        return None
    if arg != "auto":
        return arg
    path = os.path.join(predict_dir, "predict.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path) as f:
        rec = json.load(f)
    if (rec.get("template") or {}).get("used") != "learned":
        return None
    prefix = (rec.get("checkpoint") or {}).get("prefix")
    if not prefix:
        raise ValueError("%s: template.used is learned but checkpoint.prefix is missing" % path)
    return prefix


def run(a):
    D = a.predict_dir
    sums, n = load_sums(os.path.join(D, STATS_NAME))
    subs = find_subjects(a.processed_dir, a.label_name, a.subjects_file)
    if len(subs) != n:
        raise ValueError("%s has n = %d but %d subjects were found in %s%s" % (
            os.path.join(D, STATS_NAME), n, len(subs), a.processed_dir,
            " (--subjects-file %s)" % a.subjects_file if a.subjects_file else ""))
    ref = nib.load(subs[0]["image"])
    shape = tuple(int(s) for s in ref.shape[:3])
    spacing = tuple(float(x) for x in np.sqrt((ref.affine[:3, :3] ** 2).sum(0)))
    ckpt = resolve_checkpoint(a.checkpoint, D)
    head, apply_head = None, None
    if ckpt is not None:
        from models import precision as MP
        MP.configure_tf_precision()
        from inference import loader as LD
        from inference import template as TP
        head, _, ckpt = LD.load_template_head(ckpt)
        apply_head = TP.apply_head
    sel = list(range(n))
    if a.subjects and a.subjects < n:
        rng = np.random.RandomState(a.seed)
        sel = sorted(int(i) for i in rng.choice(n, a.subjects, replace=False))
    full = AS.stats_from_sums(sums["S_wW"], sums["S_w"], sums["S_W"], sums["S_WW"], sums["S_l"], sums["S_c"], n)
    incl = templates(full, head, apply_head)
    incl["atlas"] = load_volume(os.path.join(D, "atlas.nii.gz"))
    kinds_loo = [k for k in KINDS_LOO if k != "learned" or head is not None]
    kinds_incl = [k for k in KINDS_INCL if k != "learned" or head is not None]
    rows = []
    for j, i in enumerate(sel):
        s = subs[i]
        moved = load_volume(os.path.join(D, "%s_moved.nii.gz" % s["dir"]))
        fwd = F.load_field(_need(os.path.join(D, "%s_fwd.nii.gz" % s["dir"])), shape, spacing, CONV)
        inv = F.load_field(_need(os.path.join(D, "%s_inv.nii.gz" % s["dir"])), shape, spacing, CONV)
        image = load_volume(s["image"])
        loo = templates(loo_stats(sums, n, contributions(moved, fwd)), head, apply_head)
        del fwd, moved
        row = {"subject": s["subject"]}
        for k in kinds_loo:
            row["fwd_lncc_%s_loo" % k], row["fwd_ncc_%s_loo" % k] = forward_fit(loo[k], inv, image, a.lncc_window)
        for k in kinds_incl:
            row["fwd_lncc_%s" % k], row["fwd_ncc_%s" % k] = forward_fit(incl[k], inv, image, a.lncc_window)
        rows.append(row)
        print("%d / %d %s: LOO lncc %s" % (j + 1, len(sel), s["subject"], " ".join(
            "%s %.4f" % (k, row["fwd_lncc_%s_loo" % k]) for k in kinds_loo)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(a.out, "per_subject.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    guard = {"jacw_minus_mean_loo": _guard(rows, "fwd_lncc_jacw_loo", "fwd_lncc_mean_loo")}
    if head is not None:
        guard["learned_minus_jacw_loo"] = _guard(rows, "fwd_lncc_learned_loo", "fwd_lncc_jacw_loo")
        guard["frac_learned_gt_jacw_loo"] = guard["learned_minus_jacw_loo"].get("frac_positive")
    summary = {"predict_dir": os.path.abspath(D), "processed_dir": os.path.abspath(a.processed_dir),
               "subjects_file": a.subjects_file, "n_total": n, "n_evaluated": len(rows),
               "subjects": a.subjects, "seed": a.seed, "lncc_window": a.lncc_window,
               "mask": "image > 0", "checkpoint": ckpt, "head": head is not None,
               "metrics": {k: _summ([r[k] for r in rows]) for k in keys if k != "subject"}, "guard": guard}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for k in keys:
        if k != "subject":
            m = summary["metrics"][k]
            print("%-24s %s" % (k, "%.4f +- %.4f (n %d)" % (m["mean"], m["std"], m["n"]) if m["n"] else "n/a"))
    for k, v in guard.items():
        print("guard %s: %s" % (k, v))
    return 0


def _need(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--predict-dir", required=True, help="predict.py run --out folder (template_stats.npz)")
    p.add_argument("--processed-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default=None, help="head checkpoint, or 'auto' (predict.json; default: no head)")
    p.add_argument("--subjects", type=int, default=0, help="evaluate K seeded held-out subjects (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subjects-file", default=None, help="the predict run's --subjects-file (subsets)")
    p.add_argument("--label-name", default="dkt31aseg")
    p.add_argument("--lncc-window", type=int, default=9)
    a = p.parse_args(argv)
    try:
        return run(a)
    except FileNotFoundError as e:
        msg = str(e.args[0]) if e.args else str(e)
        print("ERROR: %s" % (msg if msg.startswith("missing") else "missing file " + msg), file=sys.stderr)
        return 1
    except ValueError as e:
        if type(e).__name__ == "LoaderError":
            print("ERROR: %s" % e, file=sys.stderr)
            return 2
        print("ERROR: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
