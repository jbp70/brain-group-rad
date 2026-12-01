#!/usr/bin/env python3
"""Seeded subject subsets for the learned-template group-size curve (design 10 / 15.4 item 5).

  python scripts/make_subsets.py --processed-dir P --out D [--sizes 4,10,25,50,101]
                                 [--repeats 5,5,3,2,1] [--seed 0]

Subjects = the subject folders of P that hold image.nii.gz (as evaluation.find_subjects; folder
names such as <subject>_T1w, accepted by predict.py / evaluation --subjects-file). Per size n,
R repeats drawn without replacement, disjoint within a size while enough unused subjects remain
(one seeded permutation per size, consumed n at a time), then fresh seeded draws from all
subjects. The draws of a size depend only on (seed, n), not on the other sizes. Writes
D/N<n>_r<r>.txt (r = 1..R; subject folder names, sorted, one per line) and D/subsets.json
(processed_dir, seed, n_subjects, sizes, repeats, subsets {name: [...]}, disjoint {n: bool}).

Stdlib + numpy, Python 3.8. Exit 2 on bad arguments (a size above the subject count, sizes /
repeats of different length, a size < 2 or a repeat < 1).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def subject_dirs(processed_dir):
    """Sorted subject folder names of processed_dir (folders with image.nii.gz)."""
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(processed_dir, "*"))
                  if os.path.isdir(d) and os.path.isfile(os.path.join(d, "image.nii.gz")))


def _ints(text, what):
    try:
        out = [int(x) for x in str(text).split(",") if x.strip()]
    except ValueError:
        raise ValueError("--%s must be a comma list of integers, got %r" % (what, text))
    if not out:
        raise ValueError("--%s is empty" % what)
    return out


def make_subsets(names, sizes, repeats, seed):
    """({'N<n>_r<r>': sorted names}, {n: disjoint}) (module docstring)."""
    if len(sizes) != len(repeats):
        raise ValueError("--sizes and --repeats need the same length, got %d and %d" % (len(sizes), len(repeats)))
    total = len(names)
    out, disjoint = {}, {}
    for n, r in zip(sizes, repeats):
        if n < 2:
            raise ValueError("every size must be >= 2, got %d" % n)
        if r < 1:
            raise ValueError("every repeat count must be >= 1, got %d" % r)
        if n > total:
            raise ValueError("size %d exceeds the %d subjects" % (n, total))
        rng = np.random.RandomState([int(seed), int(n)])
        pool = list(rng.permutation(total))
        disjoint[n] = True
        for k in range(1, r + 1):
            if len(pool) >= n:
                idx, pool = pool[:n], pool[n:]
            else:
                idx = list(rng.choice(total, n, replace=False))
                disjoint[n] = False
            out["N%d_r%d" % (n, k)] = sorted(names[i] for i in idx)
    return out, disjoint


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--processed-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", default="4,10,25,50,101")
    p.add_argument("--repeats", default="5,5,3,2,1")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    names = subject_dirs(a.processed_dir)
    try:
        sizes, repeats = _ints(a.sizes, "sizes"), _ints(a.repeats, "repeats")
        subsets, disjoint = make_subsets(names, sizes, repeats, a.seed)
    except ValueError as e:
        print("ERROR: %s (processed dir %s)" % (e, a.processed_dir), file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    for name, subs in subsets.items():
        with open(os.path.join(a.out, name + ".txt"), "w") as f:
            f.write("".join(s + "\n" for s in subs))
    rec = {"processed_dir": os.path.abspath(a.processed_dir), "seed": a.seed, "n_subjects": len(names),
           "sizes": sizes, "repeats": repeats, "subsets": subsets,
           "disjoint": {str(k): v for k, v in disjoint.items()}}
    with open(os.path.join(a.out, "subsets.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("wrote %d subsets of %d subjects to %s" % (len(subsets), len(names), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
