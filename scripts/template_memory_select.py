#!/usr/bin/env python3
"""Pick the learned-template arm configurations from the memory job (slurm/template_memory.sh).

  python scripts/template_memory_select.py --memory-json <template_memory.json> --out <selection.json>

Stdlib only, Python 3.8 syntax. Input: scripts/collect_memory_runs.py --gpu-poll output (records
with name, status, gpu_peak_mb, mean_deform_step_s, poll_max_used_mib, poll_total_mib,
gpu_memory_limit_mb). Rules (learned-template design 7 and 8.3, v1.3; Jay's Q4, Q5, Q8):

  PASS(r, limit) := status ok AND TF gpu_peak_mb <= limit - 1000 AND the host nvidia-smi poll
                    max memory.used <= memory.total - 512 MiB (no poll data = no pass)

  V2 head configuration = the first of
    (0) v2            (float32 head, 16 channels) PASS at 42500
    (1) v2_lim43500   (same head, TF_MEM_LIMIT_MB=43500): status ok AND gpu_peak_mb <= 42500 AND
                      physical headroom (poll memory.total - max memory.used) >= 2048 MiB
    (2) v2_fp16       (--template-head-dtype float16) PASS at 42500
    (3) v2_c8         (--template-head-channels 8) PASS at 42500
    (3b) v2_fp16_c8   (both) PASS at 42500 (NIT N2-8)
    (4) v2_nojacgrad  (--template-jacobian-grad false) PASS at 42500 -> needs Jay's ok
    (5) none passes   -> DEFORM_N 3 (the LOO minimum; not measured) -> needs Jay's explicit ok
  V1: v1 PASS at 42500; else TF_MEM_LIMIT_MB 43500 if v2_lim43500 met rule (1) (V1 holds no
      head, so it needs less than V2); else flagged.
  V0: v0 PASS at 42500 (the reference); flagged otherwise.
  V3: the V2 head dtype / channels; N = the largest of 16, 12, 8 whose config (v3_n16_c4,
      v3_n12_c4, v3_n8) PASSes at 42500 with mean_deform_step_s <= 25 (--template-reg-chunk 4 for
      N > 9); STEPS = min(6000, floor(0.95 x 72000 / t_step / 500) x 500); flagged if none.
  Forward Dice (Q4): fwd_dice_headroom_ok = v2_fdice PASS at 42500 AND 42500 - gpu_peak_mb >= 1536
      MiB; reported only (forward Dice stays off until Jay decides).

  V1 / V2 also report t_step_s (the chosen config's mean deform step) and train_hours = 3000 x
      t_step_s / 3600 (validation excluded; the arm lines use --time=30:00:00).

--reference-json <earlier template_memory.json> (lt-memfix rerun, memfix-report.md): the records
of v0 and the V3 configs (`REFERENCE_NAMES`) the new job did not measure are taken from that job
(marked source 'reference'); every other name, in particular v1 / v2 and the fallbacks, comes
from --memory-json only.

Writes selection.json (schema in `select`'s docstring) and prints one env line per arm (the
variables / EXTRA_ARGS additions of design 15.3). Exit 0 when a selection was written, 2 when the
memory JSON (or the reference JSON) is missing or unreadable.
"""
import argparse
import json
import math
import os
import sys

BASE_LIMIT_MB = 42500
RAISED_LIMIT_MB = 43500
TF_MARGIN_MB = 1000            # TF gpu_peak <= limit - 1000
POLL_MARGIN_MIB = 512          # poll max used <= total - 512
RAISED_PHYS_HEADROOM_MIB = 2048  # rule (1): >= 2 GiB physical headroom at the raised limit
FWD_DICE_HEADROOM_MIB = 1536   # Q4: >= 1.5 GiB TF headroom with forward Dice on
V3_MAX_STEP_S = 25.0
V3_BUDGET_S = 72000.0
V3_BUDGET_FRAC = 0.95
V3_MAX_STEPS = 6000
V3_STEP_ROUND = 500
V3_CHUNK = 4
V3_CONFIGS = ((16, "v3_n16_c4"), (12, "v3_n12_c4"), (8, "v3_n8"))
ARM_STEPS = 3000               # V1 / V2 arm length (train_hours, report only)
# --reference-json (lt-memfix): only these names are taken from the reference job
REFERENCE_NAMES = ("v0",) + tuple(name for _, name in V3_CONFIGS)
HEAD_FLAGS = {"v2": "", "v2_lim43500": "", "v2_fp16": "--template-head-dtype float16",
              "v2_c8": "--template-head-channels 8",
              "v2_fp16_c8": "--template-head-dtype float16 --template-head-channels 8",
              "v2_nojacgrad": "--template-jacobian-grad false"}
# flags of the V2 choice that V3 inherits (dtype / channels; the Jacobian gradient does not exist in V3)
V3_HEAD_FLAGS = {"v2": "", "v2_lim43500": "", "v2_fp16": HEAD_FLAGS["v2_fp16"], "v2_c8": HEAD_FLAGS["v2_c8"],
                 "v2_fp16_c8": HEAD_FLAGS["v2_fp16_c8"], "v2_nojacgrad": ""}
BASE_ARGS = "--group-config B --lambda-smooth 15"
HEAD_ARGS = "--template-head h1 --lambda-fwd-ncc 1 --lambda-template-anchor 0.1"


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def check(rec, limit):
    """(passed, reasons) of PASS(rec, limit)."""
    if rec is None:
        return False, ["not measured"]
    reasons = []
    if rec.get("status") != "ok":
        reasons.append("status %s" % rec.get("status"))
    peak = _num(rec.get("gpu_peak_mb"))
    if peak is None:
        reasons.append("no gpu_peak_mb")
    elif peak > limit - TF_MARGIN_MB:
        reasons.append("gpu_peak_mb %g > %d" % (peak, limit - TF_MARGIN_MB))
    used, total = _num(rec.get("poll_max_used_mib")), _num(rec.get("poll_total_mib"))
    if used is None or total is None:
        reasons.append("no gpu_poll data")
    elif used > total - POLL_MARGIN_MIB:
        reasons.append("poll max used %g > total %g - %d" % (used, total, POLL_MARGIN_MIB))
    return not reasons, reasons


def check_raised(rec):
    """(passed, reasons) of rule (1): the raised TF limit with >= 2 GiB physical headroom."""
    if rec is None:
        return False, ["not measured"]
    reasons = []
    if rec.get("status") != "ok":
        reasons.append("status %s" % rec.get("status"))
    peak = _num(rec.get("gpu_peak_mb"))
    if peak is None:
        reasons.append("no gpu_peak_mb")
    elif peak > RAISED_LIMIT_MB - TF_MARGIN_MB:
        reasons.append("gpu_peak_mb %g > %d" % (peak, RAISED_LIMIT_MB - TF_MARGIN_MB))
    used, total = _num(rec.get("poll_max_used_mib")), _num(rec.get("poll_total_mib"))
    if used is None or total is None:
        reasons.append("no gpu_poll data")
    elif total - used < RAISED_PHYS_HEADROOM_MIB:
        reasons.append("physical headroom %g MiB < %d" % (total - used, RAISED_PHYS_HEADROOM_MIB))
    limit = rec.get("gpu_memory_limit_mb")
    if limit is not None and limit != RAISED_LIMIT_MB:
        reasons.append("ran with gpu_memory_limit_mb %s, not %d" % (limit, RAISED_LIMIT_MB))
    return not reasons, reasons


def v3_steps(t_step):
    """STEPS of the V3 arm for a mean deform step time t_step (s)."""
    n = int(math.floor(V3_BUDGET_FRAC * V3_BUDGET_S / float(t_step) / V3_STEP_ROUND)) * V3_STEP_ROUND
    return min(V3_MAX_STEPS, n)


def arm_hours(t_step):
    """Training hours of a V1 / V2 arm (ARM_STEPS steps, validation excluded) at mean deform step
    t_step (s); None without a step time (report only: the arm lines use --time=30:00:00)."""
    return None if t_step is None else round(ARM_STEPS * float(t_step) / 3600.0, 2)


def merge_reference(records, reference):
    """Records + the reference-job records of the arms a memfix job does not re-measure (v0 and the
    V3 configs, `REFERENCE_NAMES`), each marked source 'reference'; a name present in `records`
    always wins (lt-memfix: V1 / V2 come from the new job only)."""
    have = {r.get("name") for r in records if isinstance(r, dict)}
    out = list(records)
    for r in reference or []:
        if isinstance(r, dict) and r.get("name") in REFERENCE_NAMES and r.get("name") not in have:
            out.append(dict(r, source="reference"))
    return out


def _join(*parts):
    return " ".join(p for p in parts if p)


def select(records):
    """selection dict from collector records:
    {'rule': constants, 'configs': {name: {status, gpu_peak_mb, mean_deform_step_s, poll_max_used_mib,
     poll_total_mib, gpu_memory_limit_mb, pass_42500, reasons_42500}},
     'v0': {pass, gpu_peak_mb, flagged, reason},
     'v1': {tf_mem_limit_mb, flagged, reason, extra_args, t_step_s, train_hours},
     'v2': {choice, step, tf_mem_limit_mb, head_flags, needs_ok, reason, extra_args, deform_n, tried,
            t_step_s, train_hours},
     'v3': {deform_n, chunk, steps, t_step_s, tf_mem_limit_mb, head_flags, extra_args, flagged, reason,
            candidates},
     'fwd_dice': {headroom_ok, headroom_mib, note},
     'env': {V0, V1, V2, V3: env text}}"""
    by = {r.get("name"): r for r in records if isinstance(r, dict)}
    configs = {}
    for name, r in sorted(by.items()):
        ok, why = check(r, BASE_LIMIT_MB)
        configs[name] = {k: r.get(k) for k in ("status", "gpu_peak_mb", "mean_deform_step_s", "poll_max_used_mib",
                                               "poll_total_mib", "gpu_memory_limit_mb")}
        if r.get("source"):
            configs[name]["source"] = r["source"]
        configs[name].update(pass_42500=ok, reasons_42500=why)
    sel = {"rule": {"base_limit_mb": BASE_LIMIT_MB, "raised_limit_mb": RAISED_LIMIT_MB,
                    "tf_margin_mb": TF_MARGIN_MB, "poll_margin_mib": POLL_MARGIN_MIB,
                    "raised_physical_headroom_mib": RAISED_PHYS_HEADROOM_MIB,
                    "fwd_dice_headroom_mib": FWD_DICE_HEADROOM_MIB, "v3_max_step_s": V3_MAX_STEP_S,
                    "v3_budget_s": V3_BUDGET_S, "v3_budget_frac": V3_BUDGET_FRAC, "v3_max_steps": V3_MAX_STEPS},
           "configs": configs}

    # V2 (Q8 order)
    raised_ok, raised_why = check_raised(by.get("v2_lim43500"))
    v2 = None
    order = [("0", "v2", BASE_LIMIT_MB, None), ("1", "v2_lim43500", RAISED_LIMIT_MB, None),
             ("2", "v2_fp16", BASE_LIMIT_MB, None), ("3", "v2_c8", BASE_LIMIT_MB, None),
             ("3b", "v2_fp16_c8", BASE_LIMIT_MB, None), ("4", "v2_nojacgrad", BASE_LIMIT_MB, "Jay's ok")]
    tried = []
    for step, name, limit, needs in order:
        if name == "v2_lim43500":
            ok, why = raised_ok, raised_why
        else:
            ok, why = check(by.get(name), BASE_LIMIT_MB)
        tried.append("%s: %s" % (name, "pass" if ok else "; ".join(why)))
        if ok:
            v2 = {"choice": name, "step": step, "tf_mem_limit_mb": limit, "head_flags": HEAD_FLAGS[name],
                  "needs_ok": needs, "deform_n": 4}
            break
    if v2 is None:
        v2 = {"choice": None, "step": "5", "tf_mem_limit_mb": BASE_LIMIT_MB, "head_flags": "",
              "needs_ok": "Jay's explicit ok", "deform_n": 3}
    v2["tried"] = tried
    v2["reason"] = ("fallback step %s (%s)" % (v2["step"], v2["choice"]) if v2["choice"]
                    else "no V2 configuration passed: DEFORM_N 3 (the LOO minimum; not measured)")
    v2["extra_args"] = _join(BASE_ARGS, HEAD_ARGS, v2["head_flags"])
    sel["v2"] = v2

    v2["t_step_s"] = _num((by.get(v2["choice"]) or {}).get("mean_deform_step_s")) if v2["choice"] else None
    v2["train_hours"] = arm_hours(v2["t_step_s"])

    # V1
    ok1, why1 = check(by.get("v1"), BASE_LIMIT_MB)
    if ok1:
        v1 = {"tf_mem_limit_mb": BASE_LIMIT_MB, "flagged": False, "reason": "v1 passes at %d" % BASE_LIMIT_MB}
    elif raised_ok:
        v1 = {"tf_mem_limit_mb": RAISED_LIMIT_MB, "flagged": False,
              "reason": "v1 fails at %d (%s); v2_lim43500 met rule (1) and V1 holds no head"
                        % (BASE_LIMIT_MB, "; ".join(why1))}
    else:
        v1 = {"tf_mem_limit_mb": None, "flagged": True,
              "reason": "v1 fails at %d (%s) and v2_lim43500 did not meet rule (1): decide with Jay"
                        % (BASE_LIMIT_MB, "; ".join(why1))}
    v1["extra_args"] = _join(BASE_ARGS, "--lambda-fwd-ncc 1")
    v1["t_step_s"] = _num((by.get("v1") or {}).get("mean_deform_step_s"))
    v1["train_hours"] = arm_hours(v1["t_step_s"])
    sel["v1"] = v1

    # V0
    ok0, why0 = check(by.get("v0"), BASE_LIMIT_MB)
    r0 = by.get("v0") or {}
    sel["v0"] = {"pass": ok0, "gpu_peak_mb": r0.get("gpu_peak_mb"), "flagged": not ok0,
                 "reason": "v0 passes at %d" % BASE_LIMIT_MB if ok0 else "; ".join(why0),
                 "tf_mem_limit_mb": BASE_LIMIT_MB, "extra_args": BASE_ARGS}

    # V3 (Q5)
    v3 = {"deform_n": None, "chunk": None, "steps": None, "t_step_s": None, "tf_mem_limit_mb": BASE_LIMIT_MB,
          "head_flags": V3_HEAD_FLAGS.get(v2["choice"], "") if v2["choice"] else "", "candidates": []}
    for n, name in V3_CONFIGS:
        r = by.get(name)
        ok, why = check(r, BASE_LIMIT_MB)
        t = _num((r or {}).get("mean_deform_step_s"))
        if ok and (t is None or t > V3_MAX_STEP_S):
            ok = False
            why = why + ["mean_deform_step_s %s > %g" % (t, V3_MAX_STEP_S) if t is not None
                         else "no mean_deform_step_s"]
        v3["candidates"].append({"name": name, "deform_n": n, "pass": ok, "reasons": why, "t_step_s": t})
        if ok and v3["deform_n"] is None:
            v3.update(deform_n=n, chunk=V3_CHUNK if n > 9 else 0, steps=v3_steps(t), t_step_s=t)
    v3["flagged"] = v3["deform_n"] is None
    v3["reason"] = ("largest passing N %d (%s)" % (v3["deform_n"], "chunk %d" % v3["chunk"] if v3["chunk"]
                                                   else "unchunked") if v3["deform_n"] else
                    "no V3 group size passed (16, 12, 8): decide with Jay")
    v3["extra_args"] = _join(BASE_ARGS, HEAD_ARGS, v3["head_flags"],
                             "--template-reg-chunk %d" % v3["chunk"] if v3["chunk"] else "")
    sel["v3"] = v3

    # forward Dice (Q4)
    rf = by.get("v2_fdice")
    okf, whyf = check(rf, BASE_LIMIT_MB)
    peak = _num((rf or {}).get("gpu_peak_mb"))
    head = BASE_LIMIT_MB - peak if peak is not None else None
    sel["fwd_dice"] = {"headroom_ok": bool(okf and head is not None and head >= FWD_DICE_HEADROOM_MIB),
                       "headroom_mib": head, "pass_42500": okf, "reasons": whyf,
                       "note": "forward Dice stays off in every arm until Jay decides (Q4)"}

    def env(limit, extra, deform_n=None):
        parts = []
        if limit is not None:
            parts.append("TF_MEM_LIMIT_MB=%d" % limit)
        if deform_n is not None:
            parts.append("DEFORM_N=%d" % deform_n)
        parts.append('EXTRA_ARGS="%s"' % extra)
        return " ".join(parts)

    sel["env"] = {"V0": env(BASE_LIMIT_MB, sel["v0"]["extra_args"]),
                  "V1": env(v1["tf_mem_limit_mb"], v1["extra_args"]),
                  "V2": env(v2["tf_mem_limit_mb"], v2["extra_args"], 3 if v2["choice"] is None else None),
                  "V3": (env(BASE_LIMIT_MB, v3["extra_args"], v3["deform_n"]) + " STEPS=%d" % v3["steps"]
                         if v3["deform_n"] else None)}
    return sel


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--memory-json", required=True, help="collect_memory_runs.py --gpu-poll output")
    p.add_argument("--out", required=True, help="selection.json path")
    p.add_argument("--reference-json", default=None,
                   help="earlier job's template_memory.json: its v0 / V3 records fill names the "
                        "--memory-json job did not measure (lt-memfix rerun of V1 / V2)")
    a = p.parse_args(argv)

    def load(path):
        try:
            with open(path) as f:
                data = json.load(f)
        except (IOError, OSError, ValueError) as e:
            print("ERROR: cannot read %s: %s" % (path, e), file=sys.stderr)
            return None, None
        records = data.get("records") if isinstance(data, dict) else None
        if not isinstance(records, list):
            print("ERROR: %s has no 'records' list" % path, file=sys.stderr)
            return None, None
        return data, records

    data, records = load(a.memory_json)
    if records is None:
        return 2
    ref_data = None
    if a.reference_json:
        ref_data, ref_records = load(a.reference_json)
        if ref_records is None:
            return 2
        records = merge_reference(records, ref_records)
    sel = select(records)
    sel["memory_json"] = os.path.abspath(a.memory_json)
    sel["job"] = data.get("job")
    if ref_data is not None:
        sel["reference_json"] = os.path.abspath(a.reference_json)
        sel["reference_job"] = ref_data.get("job")
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(a.out, "w") as f:
        json.dump(sel, f, indent=1)
    v2, v1, v3 = sel["v2"], sel["v1"], sel["v3"]
    for name, c in sel["configs"].items():
        print("%-14s %-12s peak %-8s step %-7s %s%s" % (
            name, c["status"], c["gpu_peak_mb"], c["mean_deform_step_s"],
            "PASS" if c["pass_42500"] else "; ".join(c["reasons_42500"]),
            " [reference job]" if c.get("source") == "reference" else ""))
    print("V0: %s%s" % (sel["env"]["V0"], "  [FLAGGED: %s]" % sel["v0"]["reason"] if sel["v0"]["flagged"] else ""))
    print("V1: %s%s  (%d steps ~ %s h without validation)" % (
        sel["env"]["V1"], "  [FLAGGED: %s]" % v1["reason"] if v1["flagged"] else "", ARM_STEPS, v1["train_hours"]))
    print("V2: %s  (%s%s; %d steps ~ %s h without validation)" % (
        sel["env"]["V2"], v2["reason"], "; NEEDS %s" % v2["needs_ok"] if v2["needs_ok"] else "", ARM_STEPS,
        v2["train_hours"]))
    print("V3: %s" % (sel["env"]["V3"] if sel["env"]["V3"] else "[FLAGGED: %s]" % v3["reason"]))
    print("forward Dice headroom ok: %s (headroom %s MiB; stays off until Jay decides)"
          % (sel["fwd_dice"]["headroom_ok"], sel["fwd_dice"]["headroom_mib"]))
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
