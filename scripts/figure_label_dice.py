"""Figure 3: per-structure Dice on Mindboggle-101, grouped into the 18 training classes.

Reads, per method, ``<root>/<method>/per_subject_label_<metric>.csv`` written by
``python -m evaluation run`` (metric pair: pair Dice per label averaged over the pairs with the
subject as the moving image; transfer; template = per_subject_label.csv). Each Mindboggle label is
assigned to its train18 class (`preprocessing.luts.TRAIN18_CLASSES`: left/right merged, all DKT
cortical parcels -> cerebral cortex); a class value per subject is the mean of its member-label
Dice values (NaN-aware). Labels outside the 18 classes (e.g. vessel, choroid plexus, corpus
callosum 251-255, unknown cortex 1000/2000) are dropped and listed in the stats JSON.

Two figures:
  boxes  grouped boxplot, Dice per class, one box per method (subjects as samples).
  diff   ours minus each baseline per subject, one panel per baseline; Wilcoxon signed-rank per
         class and baseline, Holm over all tests drawn; marks above significant classes
         (green = ours better, red = ours worse).

    python scripts/figure_label_dice.py --root <dir> --metric pair --out-dir <dir>
"""
import argparse
import csv
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.luts import TRAIN18_CLASSES  # noqa: E402

# display order (tissue type) and short names
ORDER = [
    ("cerebral cortex", "Cortex"), ("cerebral white matter", "Cerebral WM"),
    ("cerebellum cortex", "Cbl cortex"), ("cerebellum white matter", "Cbl WM"),
    ("thalamus", "Thalamus"), ("caudate", "Caudate"), ("putamen", "Putamen"), ("pallidum", "Pallidum"),
    ("hippocampus", "Hippocampus"), ("amygdala", "Amygdala"), ("accumbens", "Accumbens"),
    ("ventral DC", "Ventral DC"), ("brainstem", "Brainstem"),
    ("lateral ventricle", "Lat vent"), ("inferior lateral ventricle", "Inf lat vent"),
    ("3rd ventricle", "3rd vent"), ("4th ventricle", "4th vent"), ("CSF", "CSF"),
]
DEFAULT_METHODS = [
    ("r1_v3_gB_tta_flip8_rc2", "Ours", "#d62728"),
    ("multimorph_baseline", "MultiMorph", "#1f77b4"),
    ("ants_syn", "ANTs SyN", "#2ca02c"),
    ("brainmorph_tps0", "BrainMorph", "#9467bd"),
]
FILES = {"pair": ("per_subject_label_pair.csv", "pair_dice_"),
         "transfer": ("per_subject_label_transfer.csv", "transfer_dice_"),
         "template": ("per_subject_label.csv", "template_dice_")}
YLABEL = {"pair": "Pairwise Dice", "transfer": "Transfer Dice", "template": "Template Dice"}


def load_method(path: str, prefix: str):
    """subjects [S], label ids [L], dice [S, L] from one per-subject per-label CSV."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = [c for c in rows[0] if c.startswith(prefix)]
    labs = [int(c[len(prefix):]) for c in cols]
    subs = [r["subject"] for r in rows]
    d = np.array([[float(r[c]) if r[c] not in ("", "nan") else np.nan for c in cols] for r in rows])
    return subs, labs, d


def group_values(labs: List[int], d: np.ndarray):
    """[S, 18] class values (ORDER) = NaN-aware mean of the member labels; dropped labels."""
    cls_of = {}
    for _, name, ids in TRAIN18_CLASSES[1:]:
        for i in ids:
            cls_of[i] = name
    names = [n for n, _ in ORDER]
    out = np.full((d.shape[0], len(names)), np.nan)
    for k, n in enumerate(names):
        idx = [li for li, lab in enumerate(labs) if cls_of.get(lab) == n]
        if idx:
            sub = d[:, idx]
            cnt = np.isfinite(sub).sum(1)
            out[:, k] = np.where(cnt > 0, np.nansum(sub, 1) / np.maximum(cnt, 1), np.nan)
    members = {n: [lab for lab in labs if cls_of.get(lab) == n] for n in names}
    dropped = [lab for lab in labs if lab not in cls_of]
    return out, members, dropped


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "font.family": "sans-serif",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})


def runner_up_tests(vals: Dict[str, np.ndarray], methods) -> list:
    """Per class: ours vs the best baseline by mean Dice (the runner-up when ours is first).

    Wilcoxon signed-rank (pratt) on per-subject differences, Holm over the classes. ``bold`` =
    ours has the highest mean AND p_holm < 0.05 AND the median difference is positive."""
    from scipy.stats import wilcoxon
    ours = methods[0][0]
    rows = []
    for c, (name, short) in enumerate(ORDER):
        means = {k: float(np.nanmean(vals[k][:, c])) for k, _, _ in methods}
        best_b = max((k for k, _, _ in methods[1:]), key=lambda k: means[k])
        dd = vals[ours][:, c] - vals[best_b][:, c]
        dd = dd[np.isfinite(dd)]
        p = float(wilcoxon(dd, zero_method="pratt").pvalue) if dd.size and np.any(dd != 0) else 1.0
        rows.append({"class": name, "short": short, "ours_mean": means[ours], "best_baseline": best_b,
                     "best_baseline_mean": means[best_b], "ours_first": means[ours] > means[best_b],
                     "mean_diff": float(dd.mean()), "median_diff": float(np.median(dd)),
                     "frac_better": float(np.mean(dd > 0)), "p": p})
    for r, q in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = float(q)
        r["bold"] = bool(r["ours_first"] and q < 0.05 and r["median_diff"] > 0)
    return rows


def fig_boxes(vals: Dict[str, np.ndarray], methods, metric: str, out: str, width: float, rows: int,
              bold: tuple = ()):
    import matplotlib.pyplot as plt
    style()
    n_cls = len(ORDER)
    per_row = int(np.ceil(n_cls / rows))
    m = len(methods)
    one = rows == 1
    fig, axes = plt.subplots(rows, 1, figsize=(width, (2.3 if one else 1.75 * rows + 0.3)), squeeze=False)
    bw = (0.9 if one else 0.8) / m          # one row: boxes fill 90 % of each class slot
    lw = 0.4 if one else 0.5
    for r in range(rows):
        ax = axes[r, 0]
        ks = list(range(r * per_row, min(n_cls, (r + 1) * per_row)))
        for mi, (key, label, color) in enumerate(methods):
            data = [vals[key][:, k][np.isfinite(vals[key][:, k])] for k in ks]
            pos = np.arange(len(ks)) + (mi - (m - 1) / 2) * bw
            bp = ax.boxplot(data, positions=pos, widths=bw * 0.88, patch_artist=True, showfliers=True,
                            whis=1.5, medianprops=dict(color="black", lw=0.6),
                            boxprops=dict(lw=lw), whiskerprops=dict(lw=lw), capprops=dict(lw=lw),
                            flierprops=dict(marker="o", ms=0.8 if one else 1.2, mew=0, mfc=color, alpha=0.6))
            for b in bp["boxes"]:
                b.set_facecolor(color)
                b.set_alpha(0.85)
            if r == 0:
                ax.plot([], [], "s", color=color, ms=5, label=label)
        ax.set_xticks(np.arange(len(ks)))
        if one:
            ax.set_xticklabels([ORDER[k][1] for k in ks], rotation=40, ha="right", rotation_mode="anchor")
        else:
            ax.set_xticklabels([ORDER[k][1] for k in ks])
        for t, k in zip(ax.get_xticklabels(), ks):
            if ORDER[k][0] in bold:
                t.set_fontweight("bold")
        for x in np.arange(len(ks) - 1) + 0.5:
            ax.axvline(x, color="0.88", lw=0.5, zorder=0)
        ax.set_xlim(-0.5, len(ks) - 0.5)
        ax.set_ylabel(YLABEL[metric])
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(loc="lower left", ncol=m, frameon=False, bbox_to_anchor=(0, 1.0), borderaxespad=0.1,
                      handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _lims(arrs, lo_q=0.5, hi_q=99.5, pad_frac=0.08):
    v = np.concatenate([a for a in arrs if a.size])
    lo, hi = np.percentile(v, lo_q), np.percentile(v, hi_q)
    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def fig_diff_grouped(vals, methods, metric: str, out: str, width: float, stats_rows: list,
                     yscale: str = "linear", far: tuple = ()):
    """One row: per class one box per baseline (ours minus baseline, subjects as samples).

    Filled box = Holm-significant (p < 0.05), white box with coloured edge = not significant.
    yscale 'broken': two stacked y-ranges (top: baselines in ``far``, bottom: the others).
    """
    import matplotlib.pyplot as plt
    style()
    ours_key = methods[0][0]
    base = methods[1:]
    m = len(base)
    bw = 0.9 / m
    lw = 0.4
    n = len(ORDER)
    diffs = {k: [(vals[ours_key][:, c] - vals[k][:, c]) for c in range(n)] for k, _, _ in base}
    diffs = {k: [d[np.isfinite(d)] for d in v] for k, v in diffs.items()}
    broken = yscale == "broken" and any(k in far for k, _, _ in base) and any(k not in far for k, _, _ in base)
    if broken:
        fig, (ax_t, ax_b) = plt.subplots(2, 1, figsize=(width, 2.6), sharex=True,
                                         gridspec_kw=dict(height_ratios=[1, 1.6], hspace=0.08))
        axes = [ax_t, ax_b]
    else:
        fig, ax_b = plt.subplots(1, 1, figsize=(width, 2.3))
        axes = [ax_b]
    for ax in axes:
        for bi, (key, label, color) in enumerate(base):
            pos = np.arange(n) + (bi - (m - 1) / 2) * bw
            bp = ax.boxplot(diffs[key], positions=pos, widths=bw * 0.88, patch_artist=True, showfliers=True,
                            whis=1.5, medianprops=dict(color="black", lw=0.6), boxprops=dict(lw=lw),
                            whiskerprops=dict(lw=lw), capprops=dict(lw=lw),
                            flierprops=dict(marker="o", ms=0.8, mew=0, mfc=color, alpha=0.6))
            for c, b in enumerate(bp["boxes"]):
                st = [s for s in stats_rows if s["baseline"] == key and s["class"] == ORDER[c][0]][0]
                sig = st["p_holm"] < 0.05
                b.set_facecolor(color if sig else "white")
                b.set_edgecolor("black" if sig else color)
                b.set_alpha(0.85 if sig else 1.0)
            if ax is axes[0]:
                ax.plot([], [], "s", color=color, ms=5, label="Ours $-$ %s" % label)
        ax.axhline(0, color="black", lw=0.6, zorder=2)
        for xx in np.arange(n - 1) + 0.5:
            ax.axvline(xx, color="0.88", lw=0.5, zorder=0)
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.5, n - 0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    if broken:
        near = [d for k, _, _ in base if k not in far for d in diffs[k]]
        farv = [d for k, _, _ in base if k in far for d in diffs[k]]
        lo_b, hi_b = _lims(near, 0.2, 99.8)
        lo_b = min(lo_b, 0)
        lo_t, hi_t = _lims(farv)
        lo_t = max(lo_t, hi_b)
        ax_b.set_ylim(lo_b, hi_b)
        ax_t.set_ylim(lo_t, hi_t)
        ax_t.spines["bottom"].set_visible(False)
        ax_t.tick_params(axis="x", length=0)
        kw = dict(color="black", clip_on=False, lw=0.6)
        for ax, y in ((ax_t, 0), (ax_b, 1)):   # diagonal break marks on the left spine
            ax.plot([-0.012, 0.012], [y - 0.03, y + 0.03], transform=ax.transAxes, **kw)
        ax_b.set_ylabel("%s difference" % YLABEL[metric])
        ax_b.yaxis.set_label_coords(-0.085, 0.84)   # centred on both ranges (height ratio 1 : 1.6)
    else:
        ax_b.set_ylim(*_lims([d for k, _, _ in base for d in diffs[k]] + [np.zeros(1)]))
        ax_b.set_ylabel("%s difference" % YLABEL[metric])
    ax_b.set_xticks(np.arange(n))
    ax_b.set_xticklabels([s for _, s in ORDER], rotation=40, ha="right", rotation_mode="anchor")
    axes[0].legend(loc="lower left", ncol=m, frameon=False, bbox_to_anchor=(0, 1.0), borderaxespad=0.1,
                   handletextpad=0.3, columnspacing=1.2)
    if not broken:
        fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_diff(vals, methods, metric: str, out: str, width: float, stats_rows: list):
    import matplotlib.pyplot as plt
    style()
    ours_key, ours_label, _ = methods[0]
    base = methods[1:]
    fig, axes = plt.subplots(len(base), 1, figsize=(width, 1.45 * len(base) + 0.45), squeeze=False, sharex=True)
    x = np.arange(len(ORDER))
    for bi, (key, label, color) in enumerate(base):
        ax = axes[bi, 0]
        diff = vals[ours_key] - vals[key]
        data = [diff[:, k][np.isfinite(diff[:, k])] for k in range(len(ORDER))]
        bp = ax.boxplot(data, positions=x, widths=0.6, patch_artist=True, showfliers=False, whis=1.5,
                        medianprops=dict(color="black", lw=0.7), boxprops=dict(lw=0.5),
                        whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
        rng = np.random.RandomState(0)
        for k, dk in enumerate(data):
            ax.scatter(k + rng.uniform(-0.22, 0.22, dk.size), dk, s=1.0, color="0.35", alpha=0.45, lw=0, zorder=3)
        lo = min(np.nanpercentile(np.concatenate(data), 0.5), 0)
        hi = max(np.nanpercentile(np.concatenate(data), 99.5), 0)
        pad = 0.12 * (hi - lo)
        for k, b in enumerate(bp["boxes"]):
            st = [s for s in stats_rows if s["baseline"] == key and s["class"] == ORDER[k][0]][0]
            sig = st["p_holm"] < 0.05
            c = ("#2ca02c" if st["median_diff"] > 0 else "#d62728") if sig else "0.8"
            b.set_facecolor(c)
            b.set_alpha(0.55 if sig else 0.8)
            if sig:
                ax.text(k, hi + 0.25 * pad, "*", ha="center", va="bottom", fontsize=8, color=c, fontweight="bold")
        ax.axhline(0, color="black", lw=0.6, zorder=2)
        ax.set_ylim(lo - pad, hi + 1.6 * pad)
        ax.set_ylabel("Ours $-$ %s" % label)
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
    axes[-1, 0].set_xticks(x)
    axes[-1, 0].set_xticklabels([s for _, s in ORDER], rotation=40, ha="right", rotation_mode="anchor")
    fig.text(0.0, 1.0, "%s difference per subject" % YLABEL[metric], ha="left", va="bottom", fontsize=7.5)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with one sub-folder per method (evaluation outputs)")
    ap.add_argument("--metric", choices=sorted(FILES), default="pair")
    ap.add_argument("--methods", default=",".join(k for k, _, _ in DEFAULT_METHODS),
                    help="comma list of method folders; the FIRST is ours (default: %(default)s)")
    ap.add_argument("--diff-baselines", default="multimorph_baseline,ants_syn,brainmorph_tps0",
                    help="baselines in the difference figure (default: %(default)s)")
    ap.add_argument("--diff-layout", choices=("grouped", "rows"), default="grouped",
                    help="grouped: one row, one box per baseline per class; rows: one panel per baseline")
    ap.add_argument("--diff-yscale", choices=("linear", "broken", "both"), default="both",
                    help="grouped layout: one y-range, a broken axis for --diff-far, or both files")
    ap.add_argument("--diff-far", default="brainmorph_tps0",
                    help="baselines drawn in the upper range of the broken axis (default: %(default)s)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=float, default=6.5, help="figure width in inches")
    ap.add_argument("--box-rows", type=int, default=1, help="rows of the boxplot figure")
    ap.add_argument("--formats", default="png,pdf")
    a = ap.parse_args(argv)
    from scipy.stats import wilcoxon

    meta = {k: (lab, c) for k, lab, c in DEFAULT_METHODS}
    keys = a.methods.split(",")
    methods = [(k, meta.get(k, (k, "0.5"))[0], meta.get(k, (k, "0.5"))[1]) for k in keys]
    fname, prefix = FILES[a.metric]
    vals, subjects, members, dropped = {}, None, None, None
    for k in keys:
        subs, labs, d = load_method(os.path.join(a.root, k, fname), prefix)
        order = np.argsort(subs)
        subs, d = [subs[i] for i in order], d[order]
        if subjects is None:
            subjects = subs
        elif subs != subjects:
            raise SystemExit("subject lists differ between %s and %s" % (keys[0], k))
        g, mem, drop = group_values(labs, d)
        if members is None:
            members, dropped = mem, drop
        elif mem != members:
            raise SystemExit("label sets differ for %s" % k)
        vals[k] = g
    base = [k for k in a.diff_baselines.split(",") if k]
    stats_rows = []
    for k in base:
        for ci, (name, short) in enumerate(ORDER):
            dd = vals[keys[0]][:, ci] - vals[k][:, ci]
            dd = dd[np.isfinite(dd)]
            p = float(wilcoxon(dd, zero_method="pratt").pvalue) if dd.size and np.any(dd != 0) else 1.0
            stats_rows.append({"baseline": k, "class": name, "short": short, "n": int(dd.size),
                               "ours_mean": float(np.nanmean(vals[keys[0]][:, ci])),
                               "base_mean": float(np.nanmean(vals[k][:, ci])), "mean_diff": float(dd.mean()),
                               "median_diff": float(np.median(dd)), "frac_better": float(np.mean(dd > 0)),
                               "p": p})
    adj = holm(np.array([s["p"] for s in stats_rows])) if stats_rows else []
    for s, q in zip(stats_rows, adj):
        s["p_holm"] = float(q)
    ru = runner_up_tests(vals, methods)
    bold = tuple(r["class"] for r in ru if r["bold"])
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.join(a.out_dir, "fig3_%s" % a.metric)
    for ext in a.formats.split(","):
        fig_boxes(vals, methods, a.metric, "%s_boxes.%s" % (stem, ext), a.width, a.box_rows, bold)
        dm = [methods[0]] + [m for m in methods if m[0] in base]
        dm = [methods[0]] + sorted(dm[1:], key=lambda m: base.index(m[0]))
        if a.diff_layout == "rows":
            fig_diff(vals, dm, a.metric, "%s_diff_rows.%s" % (stem, ext), a.width, stats_rows)
            continue
        far = tuple(k for k in a.diff_far.split(",") if k)
        if a.diff_yscale in ("linear", "both"):
            fig_diff_grouped(vals, dm, a.metric, "%s_diff.%s" % (stem, ext), a.width, stats_rows, "linear")
        if a.diff_yscale in ("broken", "both"):
            fig_diff_grouped(vals, dm, a.metric, "%s_diff_broken.%s" % (stem, ext), a.width, stats_rows,
                             "broken", far)
    with open(stem + "_stats.json", "w") as f:
        json.dump({"metric": a.metric, "n_subjects": len(subjects), "methods": keys, "members": members,
                   "dropped_labels": dropped, "holm_tests": len(stats_rows), "tests": stats_rows,
                   "class_means": {k: dict(zip([n for n, _ in ORDER], np.nanmean(v, 0).round(4).tolist()))
                                   for k, v in vals.items()},
                   "runner_up_tests": {"family": "ours vs best baseline per class, Holm over %d classes" % len(ru),
                                       "bold_classes": list(bold), "tests": ru}}, f, indent=1)
    print("\nboxplot bold labels (ours first and significantly better than the runner-up, Holm over %d):" % len(ru))
    print("%-13s %8s %-20s %8s %+8s %6s %9s %s" % ("class", "ours", "runner-up", "mean", "diff", "better",
                                                   "p_holm", "bold"))
    for r in ru:
        print("%-13s %8.4f %-20s %8.4f %+8.4f %5.0f%% %9.1e %s" % (
            r["short"], r["ours_mean"], r["best_baseline"], r["best_baseline_mean"], r["mean_diff"],
            100 * r["frac_better"], r["p_holm"], "BOLD" if r["bold"] else ""))
    print("%d subjects; dropped labels %s" % (len(subjects), dropped))
    print("%-12s %-13s %8s %8s %8s %6s %9s" % ("baseline", "class", "ours", "base", "diff", "better", "p_holm"))
    for s in stats_rows:
        print("%-12s %-13s %8.4f %8.4f %+8.4f %5.0f%% %9.1e" % (s["baseline"][:12], s["short"], s["ours_mean"],
                                                              s["base_mean"], s["mean_diff"],
                                                              100 * s["frac_better"], s["p_holm"]))
    print("wrote %s_{boxes,diff}.{%s}, %s_stats.json" % (stem, a.formats, stem))
    return 0


if __name__ == "__main__":
    sys.exit(main())
