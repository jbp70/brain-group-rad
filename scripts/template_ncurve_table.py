#!/usr/bin/env python3
"""Group-size curve table / plot of the learned-template evaluation (design 10, 15.4 item 5).

  python scripts/template_ncurve_table.py --root $P/results/template_ncurve --out O

Reads, for every <root>/<name>/N<n>_r<r>/ (folders written by slurm/template_ncurve_predict.sh
and slurm/template_ncurve_eval.sh; names starting with '_' and 'subsets' are skipped):
  eval_<t>/summary.json   (t = mean, jacw, learned) subject_metrics template_lncc / forward_lncc means
  loo/summary.json        metrics fwd_lncc_<t>_loo means (scripts/template_loo.py)
  detail/summary.json     atlases.<t>.grad.cortex (scripts/template_detail.py)
and writes O/table.csv (one row per name, N, template kind: mean +- SD over the repeats of
fwd_lncc_loo, fwd_lncc, template_lncc, cortex_grad, plus the repeat count), O/table.md and
O/ncurve.png (four panels vs N: forward LNCC LOO, forward LNCC inclusive, template LNCC, cortex
|grad|; one line per name / kind). Missing parts give NaN cells. Stdlib + numpy + matplotlib (Agg).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

KINDS = ("mean", "jacw", "learned")
METRICS = ("fwd_lncc_loo", "fwd_lncc", "template_lncc", "cortex_grad")
RUN_RE = re.compile(r"^N(\d+)_r(\d+)$")


def _read(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except ValueError:
        return None


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return float("nan")
        d = d[k]
    return float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) else float("nan")


def run_values(run_dir):
    """{kind: {metric: value}} of one N<n>_r<r> folder (NaN for missing parts)."""
    loo = _read(os.path.join(run_dir, "loo", "summary.json"))
    det = _read(os.path.join(run_dir, "detail", "summary.json"))
    out = {}
    for k in KINDS:
        ev = _read(os.path.join(run_dir, "eval_%s" % k, "summary.json"))
        out[k] = {"template_lncc": _get(ev, "subject_metrics", "template_lncc", "mean"),
                  "fwd_lncc": _get(ev, "subject_metrics", "forward_lncc", "mean"),
                  "fwd_lncc_loo": _get(loo, "metrics", "fwd_lncc_%s_loo" % k, "mean"),
                  "cortex_grad": _get(det, "atlases", k, "grad", "cortex")}
    return out


def collect(root):
    """rows [{name, n, kind, repeats, <metric>_mean, <metric>_sd}] sorted by name, kind, n."""
    acc = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "N*_r*"))):
        name = os.path.basename(os.path.dirname(d))
        m = RUN_RE.match(os.path.basename(d))
        if not m or name.startswith("_") or name == "subsets" or not os.path.isdir(d):
            continue
        n = int(m.group(1))
        for kind, vals in run_values(d).items():
            acc.setdefault((name, kind, n), []).append(vals)
    rows = []
    for (name, kind, n) in sorted(acc):
        reps = acc[(name, kind, n)]
        row = {"name": name, "n": n, "kind": kind, "repeats": len(reps)}
        for met in METRICS:
            v = np.asarray([r[met] for r in reps], np.float64)
            v = v[np.isfinite(v)]
            row[met + "_mean"] = float(v.mean()) if v.size else float("nan")
            row[met + "_sd"] = float(v.std()) if v.size > 1 else (0.0 if v.size else float("nan"))
        if all(math.isnan(row[m + "_mean"]) for m in METRICS):
            continue                       # no part of this kind exists (e.g. learned without a head)
        rows.append(row)
    return rows


def _cell(row, met):
    m, s = row[met + "_mean"], row[met + "_sd"]
    return "nan" if math.isnan(m) else "%.4f +- %.4f" % (m, s)


def write_md(rows, path):
    head = "| name | N | template | repeats | " + " | ".join(METRICS) + " |"
    lines = ["# Group-size curve (mean +- SD over repeats)", "", head, "|---" * (4 + len(METRICS)) + "|"]
    for r in rows:
        lines.append("| %s | %d | %s | %d | %s |" % (r["name"], r["n"], r["kind"], r["repeats"],
                                                     " | ".join(_cell(r, m) for m in METRICS)))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"fwd_lncc_loo": "forward LNCC (LOO)", "fwd_lncc": "forward LNCC (inclusive)",
              "template_lncc": "template LNCC", "cortex_grad": "cortex |grad T|"}
    fig, axs = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 3.6))
    series = sorted(set((r["name"], r["kind"]) for r in rows))
    for ax, met in zip(axs, METRICS):
        for name, kind in series:
            rr = sorted((r for r in rows if (r["name"], r["kind"]) == (name, kind)), key=lambda r: r["n"])
            x = [r["n"] for r in rr]
            y = [r[met + "_mean"] for r in rr]
            e = [r[met + "_sd"] for r in rr]
            if all(math.isnan(v) for v in y):
                continue
            ax.errorbar(x, y, yerr=e, marker="o", ms=3, capsize=2, label="%s %s" % (name, kind))
        ax.set_xscale("log")
        ax.set_xlabel("group size N")
        ax.set_title(titles[met])
    handles, labels = axs[0].get_legend_handles_labels()
    if not handles:
        for ax in axs[1:]:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                break
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if not os.path.isdir(a.root):
        print("ERROR: --root %s is not a directory" % a.root, file=sys.stderr)
        return 1
    rows = collect(a.root)
    os.makedirs(a.out, exist_ok=True)
    fields = ["name", "n", "kind", "repeats"] + [m + s for m in METRICS for s in ("_mean", "_sd")]
    with open(os.path.join(a.out, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    write_md(rows, os.path.join(a.out, "table.md"))
    if rows:
        plot(rows, os.path.join(a.out, "ncurve.png"))
    print("wrote %d rows to %s" % (len(rows), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
