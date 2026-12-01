"""Post-run parts check of a level-1 fine-tune (learned-template design 6.2, 11, 13, 15.4).

A run trained with ``--train-parts deform`` (or ``template_head``) must leave the frozen parts of
its level-1 source untouched. This tool compares, bitwise, every model variable of the frozen
parts between the run's ``ckpt/last`` and the reference checkpoint (the run's --level1-init):

* every key under ``model/encoder/``, ``model/linear_decoder/`` and ``model/centering/``;
* every BN moving statistic anywhere in the model (keys containing ``moving_mean`` or
  ``moving_variance``);
* plus every key under ``model/deform_decoder/`` when the run's config.json ``args.train_parts``
  is ``template_head`` (missing = 'all').

Optimizer slots (``.OPTIMIZER_SLOT``) and keys outside ``model/`` (step, RNGs, frozen stages)
are ignored. A key present on one side only is a difference.

    python scripts/compare_checkpoint_parts.py --run <run dir> --ref <ckpt dir or prefix> [--out JSON]

Exit 0 + JSON summary {run, ref, run_checkpoint, ref_checkpoint, train_parts, compared, differing,
groups} on stdout (and --out) when nothing differs; exit 1 (same JSON, first 20 differing names
on stderr) when a variable differs or nothing was compared; exit 2 on an unresolvable path.
Python 3.8; TensorFlow is imported inside main() only.
"""
import argparse
import json
import os
import sys

PART_PREFIXES = ("model/encoder/", "model/linear_decoder/", "model/centering/")
DEFORM_PREFIX = "model/deform_decoder/"
BN_STAT_NAMES = ("moving_mean", "moving_variance")
SLOT_MARK = ".OPTIMIZER_SLOT"
MAX_LISTED = 20


def key_groups(key, train_parts):
    """Groups of checkpoint `key` that are compared ([] = not compared)."""
    if SLOT_MARK in key or not key.startswith("model/"):
        return []
    out = [p.split("/")[1] for p in PART_PREFIXES if key.startswith(p)]
    if any(n in key for n in BN_STAT_NAMES):
        out.append("bn_stats")
    if train_parts == "template_head" and key.startswith(DEFORM_PREFIX):
        out.append("deform_decoder")
    return out


def _resolve(tf, path):
    """Checkpoint prefix of a directory (latest checkpoint) or a prefix; None if neither."""
    if os.path.isdir(path):
        return tf.train.latest_checkpoint(path)
    return path if os.path.exists(path + ".index") else None


def _train_parts(run):
    path = os.path.join(run, "config.json")
    if not os.path.exists(path):
        return "all"
    with open(path) as f:
        return (json.load(f).get("args") or {}).get("train_parts", "all")


def compare(tf, np, run_prefix, ref_prefix, train_parts):
    """(compared keys, differing keys, {group: n compared}) of the two checkpoints."""
    a = dict(tf.train.list_variables(run_prefix))
    b = dict(tf.train.list_variables(ref_prefix))
    compared, differing, groups = [], [], {}
    for key in sorted(set(a) | set(b)):
        gs = key_groups(key, train_parts)
        if not gs:
            continue
        compared.append(key)
        for g in gs:
            groups[g] = groups.get(g, 0) + 1
        if key not in a or key not in b:
            differing.append(key)
            continue
        va = tf.train.load_variable(run_prefix, key)
        vb = tf.train.load_variable(ref_prefix, key)
        if np.shape(va) != np.shape(vb) or not np.array_equal(va, vb):
            differing.append(key)
    return compared, differing, groups


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="run directory (its ckpt/last is compared)")
    p.add_argument("--ref", required=True, help="reference checkpoint directory or prefix")
    p.add_argument("--out", default=None, help="also write the JSON summary here")
    args = p.parse_args(argv)
    import numpy as np
    import tensorflow as tf
    run_prefix = _resolve(tf, os.path.join(args.run, "ckpt", "last"))
    ref_prefix = _resolve(tf, args.ref)
    for name, val, src in (("--run", run_prefix, os.path.join(args.run, "ckpt", "last")),
                           ("--ref", ref_prefix, args.ref)):
        if val is None:
            print("compare_checkpoint_parts: %s: no checkpoint at %s" % (name, src), file=sys.stderr)
            return 2
    parts = _train_parts(args.run)
    compared, differing, groups = compare(tf, np, run_prefix, ref_prefix, parts)
    summary = {"run": os.path.abspath(args.run), "ref": os.path.abspath(args.ref),
               "run_checkpoint": os.path.abspath(run_prefix), "ref_checkpoint": os.path.abspath(ref_prefix),
               "train_parts": parts, "compared": len(compared), "differing": differing, "groups": groups}
    text = json.dumps(summary, indent=1, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    if not compared:
        print("compare_checkpoint_parts: FAIL: no frozen-part variable found (checkpoint layout?)",
              file=sys.stderr)
        return 1
    if differing:
        print("compare_checkpoint_parts: FAIL: %d of %d frozen-part variables differ (train_parts %s):"
              % (len(differing), len(compared), parts), file=sys.stderr)
        for key in differing[:MAX_LISTED]:
            print("  " + key, file=sys.stderr)
        return 1
    print("compare_checkpoint_parts: PASS: %d frozen-part variables bitwise equal (train_parts %s)"
          % (len(compared), parts), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
