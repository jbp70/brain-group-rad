#!/usr/bin/env python3
"""Evaluation driver of the ADNI tau PET population-template experiment (PET-template plan D9-D12).

Question: how much do the labels of a population template degrade when the template is built from
the PET images instead of the T1s? Every method registers the N = 202 MNI-affine baseline tau PETs
(dataset adni_tau_pet_mni_v2, recipe-2 PET -> T1 registration; PET run outputs are named *pet_v2*) and, separately, the T1s of the same patients (adni_tau_t1_mni). Both
datasets share ONE grid and ONE set of labels (the T1 SynthSeg labels, byte-copied into the PET
folders), so the T1 labels are the ground truth for both groups and every metric is comparable.

Stages (python scripts/pet_template_eval.py <stage> --proj P [--spec JSON] ...):
  subset       seeded patient subset (default N 101, seed 0) of the ids present in BOTH datasets
               -> results/pet_template/subset_n101.txt (for methods with "subset": "n101"; the
               default spec has none since MultiMorph runs at N 202 with 600G on rtx8000);
               refuses to overwrite a different list (exit 2)
  parts        list every part of every stage (kind + argv); touches no file
  eval         `python -m evaluation run` in-process per part (evaluation.evaluate.main):
                 <mod>_<m>        labels synthseg, all ordered pairs, --forward-metrics, the method's
                                  primary atlas.nii.gz / atlas_seg.nii.gz (identity: --identity)
                 <mod>_<m>_<tpl>  each non-primary template of 'ours' runs (template-only:
                                  --pairs none --forward-metrics, its atlas / segmentation)
                 <mod>_<m>_t18    labels train18 (the 18 training classes), --pairs 4040 --seed 0
                                  (select_pairs depends only on n, spec and seed: the same pairs for
                                  every method), --atlas = primary image, no --atlas-seg (majority
                                  vote of train18)
               Before the first part of a method x modality (not identity) a convention gate runs
               `evaluation check-convention` on 2 subjects (-> <eval>/<mod>_<m>/convention.json);
               it must be unambiguous and equal the spec convention (xyz +++ mm), else the parts of
               that method x modality fail (reported, the stage continues). One ambiguity is
               accepted (gate_accepts): the best is the spec convention with NCC >= 0.999 and the
               runner-up is its swap-and-negate twin (small, nearly invertible fields: inv ~ -fwd).
  consistency  label-free PET-vs-T1 agreement of each method's pairwise maps: for ordered pairs
               i -> j, u_ij = compose(inv_j, fwd_i) per modality, d_ij = |u_ij^PET - u_ij^T1| (mm)
               over mask_j = labels_synthseg_j > 0 (T1 dataset): mean / median / p95, plus mean
               |u_ij^T1| and |u_ij^PET|; rel = mean d / mean |u^T1|. Identity is 0 by construction
               (skipped; read it together with Dice). -> results/pet_template/consistency/<m>/
  loo          scripts/template_loo.py (leave-one-out forward LNCC of the mean / Jac-w / learned
               template; --checkpoint auto) for the 'ours' runs -> results/template_loo/adni_<mod>_<m>
  detail       scripts/template_detail.py (sharpness raw and contrast-normalised, spectra, sulcal
               CSF): ours = all template atlases of the run + template_stats.npz; baselines = the
               atlas of their <mod>_<m> evaluation -> results/template_detail/adni_tau/<mod>_<m>
  table        one table per modality + the PET - T1 drop (incl. consistency and the per-subject
               paired template-Dice drop, Wilcoxon) -> results/pet_template/table.{md,csv,json};
               missing inputs show as n/a (the table always builds)
  figure       stages <out>/fig_src/<modality>/ (inputs/<pid>.nii.gz -> processed images, one
               <key>/atlas.nii.gz symlink per column) and runs scripts/figure_atlas.py with
               --column per key, --metric grad -> results/pet_template/fig_<modality>_atlas.png
               (+ fig_<modality>_atlas.caption.txt: the panel numbers are RAW |grad|, which
               scales with contrast; the primary PET sharpness is the normalised table column)

Finished parts are skipped (their summary.json exists); --dry-run prints 'RUN <part>: python ...'
lines (eval also prints 'GATE <mod>_<m>: ...' for the convention gates) and runs nothing. Exit
status = number of failed or MISSING parts. Nothing compares a done marker with newer inputs:
after re-running a method under the same name delete its eval / consistency / loo / detail
folders first.

Metrics (evaluation/evaluate.py keys): template_dice[_cortical|_subcortical] (synthseg cortical =
DK ids 1000-2999, subcortical = every other label), transfer_dice, pair_dice[...], train18
pair_dice, pair_lncc, pair_fold_pct, pair_logjac_std, fold_fwd_pct, template_lncc, forward_lncc
(inclusive atlas), LOO forward LNCC (template_loo fwd_lncc_<t>_loo), consistency, sharpness
cortex |grad| raw and normalised by p90_p10 (primary for PET) and wm_cortex (template_detail).

Spec: DEFAULT_SPEC below; --spec JSON replaces its top-level keys (same structure; '{proj}' and
'{mod}' placeholders; method fields: identity, fields (path with '{mod}', or {modality: path}),
conv, modalities, subset, templates {tpl: [atlas, atlas_seg]}, primary, ours, title). The PET-MNI dataset is
spec "processed" "pet" (default adni_tau_pet_mni_v2; the superseded adni_tau_pet_mni via --spec). Every non-identity method has
<fields>/{subject_dir}_{fwd,inv,moved}.nii.gz and <fields>/atlas.nii.gz + atlas_seg.nii.gz.

Commands (cluster; slurm/pet_template_eval.sh wraps them, basic partition, 12 CPUs):
  STAGE=subset sbatch --time=00:20:00 --mem=16G slurm/pet_template_eval.sh
  STAGE=eval ONLY='t1_ants*' sbatch slurm/pet_template_eval.sh
  STAGE=consistency ONLY=ants sbatch slurm/pet_template_eval.sh
  STAGE=loo / detail / table / figure sbatch slurm/pet_template_eval.sh
  BGR_DRY_RUN=1 STAGE=eval bash slurm/pet_template_eval.sh      (prints the RUN lines)

Python 3.8, numpy / scipy / nibabel (TensorFlow only inside template_loo for a learned head).
"""
import argparse
import copy
import csv
import fnmatch
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from evaluation import evaluate as EV  # noqa: E402
from evaluation import fields as F  # noqa: E402

DEFAULT_PROJ = "/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg"
CONV = "xyz +++ mm"
_PRED = "{proj}/results/predict_adni_tau/"
_TPL_SYNTH = {"mean": ["atlas_mean.nii.gz", "atlas_seg_vote.nii.gz"], "jacw": ["atlas_jacw.nii.gz", "atlas_seg.nii.gz"]}
_TPL_V2 = dict(_TPL_SYNTH, learned=["atlas_learned.nii.gz", "atlas_seg.nii.gz"])
_PET2 = "adni_tau_pet_v2"  # output names of the runs on the recipe-2 PET dataset adni_tau_pet_mni_v2


def _by_mod(t1, pet):
    return {"t1": t1, "pet": pet}


DEFAULT_SPEC = {
    # PET = the recipe-2 dataset (T1 -> PET alignment fix, 2026-12-12); recipe-1 adni_tau_pet_mni is superseded
    "processed": {"t1": "{proj}/data/processed/adni_tau_t1_mni", "pet": "{proj}/data/processed/adni_tau_pet_mni_v2"},
    "modalities": ["t1", "pet"],
    "modality_titles": {"t1": "T1", "pet": "PET"},
    "label_name": "synthseg",
    "label_name_18": "train18",
    "pairs": "all",
    "pairs_18": "4040",
    "seed": 0,
    "lncc_window": 9,
    "subsets": {"n101": "{proj}/results/pet_template/subset_n101.txt"},
    "roots": {"eval": "{proj}/results/eval_adni_tau",
              "consistency": "{proj}/results/pet_template/consistency",
              "loo": "{proj}/results/template_loo",
              "detail": "{proj}/results/template_detail/adni_tau",
              "out": "{proj}/results/pet_template"},
    "methods": {
        "identity": {"identity": True, "title": "Identity (MNI affine)"},
        "ants": {"fields": _by_mod("{proj}/baselines/ants/adni_tau_t1_results/deformable_nolinear",
                                   "{proj}/baselines/ants/" + _PET2 + "_results/deformable_nolinear"),
                 "title": "ANTs SyN"},
        "brainmorph": {"fields": _by_mod("{proj}/baselines/brainmorph/adni_tau_t1_results/tps_0",
                                         "{proj}/baselines/brainmorph/" + _PET2 + "_results/tps_0"),
                       "title": "BrainMorph"},
        "multimorph": {"fields": _by_mod("{proj}/baselines/multimorph/adni_tau_t1_results",
                                         "{proj}/baselines/multimorph/" + _PET2 + "_results"),
                       "title": "MultiMorph"},
        "ours_synth": {"fields": _by_mod(_PRED + "t1_synth_tta_flip8_rc2/fields", _PRED + "pet_v2_synth_tta_flip8_rc2/fields"),
                       "templates": _TPL_SYNTH, "primary": "jacw", "ours": True, "title": "Ours synth"},
        "ours_synthv2": {"fields": _by_mod(_PRED + "t1_synthv2_tta_flip8_rc2/fields",
                                           _PRED + "pet_v2_synthv2_tta_flip8_rc2/fields"),
                         "templates": _TPL_V2, "primary": "learned", "ours": True, "title": "Ours synth V2"},
        "ours_ltv2": {"modalities": ["t1"], "fields": _PRED + "t1_ltv2_tta_flip8_rc2/fields", "templates": _TPL_V2,
                      "primary": "learned", "ours": True, "title": "Ours V2 (T1-trained)"},
        # N 101 methods (identity_n101, multimorph_n101, ours_synthv2_n101 on subset n101) were dropped
        # 2026-12-12: MultiMorph runs at N 202 (rtx8000, 600G); add them back via --spec if needed
    },
    # figure columns: method[:template] of the figure's modality, plus a reference column of another
    # modality (mod:method[:template]) when it differs from the figure's modality
    "figure_columns": ["brainmorph", "ants", "multimorph", "ours_synth:mean", "ours_synth:jacw",
                       "ours_synthv2:learned"],
    "figure_reference": "t1:ours_synthv2:learned",
}
TPL_TITLES = {"mean": "mean", "jacw": "Jac.-w.", "learned": "learned"}

# table columns: (column, source, path) with source eval (<mod>_<m>[_<tpl>]), t18, loo or detail
TABLE_COLS = [
    ("template_dice", "eval", ("subject_metrics", "template_dice")),
    ("template_dice_cortical", "eval", ("subject_metrics", "template_dice_cortical")),
    ("template_dice_subcortical", "eval", ("subject_metrics", "template_dice_subcortical")),
    ("transfer_dice", "eval", ("subject_metrics", "transfer_dice")),
    ("pair_dice", "pairs", ("pair_metrics", "pair_dice")),
    ("pair_dice_cortical", "pairs", ("pair_metrics", "pair_dice_cortical")),
    ("pair_dice_subcortical", "pairs", ("pair_metrics", "pair_dice_subcortical")),
    ("pair_dice_t18", "t18", ("pair_metrics", "pair_dice")),
    ("pair_lncc", "pairs", ("pair_metrics", "pair_lncc")),
    ("pair_fold_pct", "pairs", ("pair_metrics", "pair_fold_pct")),
    ("pair_logjac_std", "pairs", ("pair_metrics", "pair_logjac_std")),
    ("fold_fwd_pct", "eval", ("subject_metrics", "fold_fwd_pct")),
    ("template_lncc", "eval", ("subject_metrics", "template_lncc")),
    ("forward_lncc", "eval", ("subject_metrics", "forward_lncc")),
    ("loo_fwd_lncc_learned", "loo", ("metrics", "fwd_lncc_learned_loo")),
    ("loo_fwd_lncc_jacw", "loo", ("metrics", "fwd_lncc_jacw_loo")),
    ("loo_fwd_lncc_mean", "loo", ("metrics", "fwd_lncc_mean_loo")),
    ("sharp_cortex", "detail", ("grad", "cortex")),
    ("sharp_cortex_norm_p9010", "detail", ("grad_norm", "p90_p10", "cortex")),
    ("sharp_cortex_norm_wmc", "detail", ("grad_norm", "wm_cortex", "cortex")),
]
DROP_COLS = ["cons_mean_mm", "cons_median_mm", "cons_rel", "tdice_drop_mean", "tdice_drop_sd", "tdice_drop_p",
             "tdice_drop_n"]
CONS_METRICS = ["diff_mean_mm", "diff_median_mm", "diff_p95_mm", "disp_a_mean_mm", "disp_b_mean_mm"]
NA = "n/a"


# ------------------------------------------------------------------ spec
def _fill(obj, proj):
    if isinstance(obj, str):
        return obj.replace("{proj}", proj)
    if isinstance(obj, list):
        return [_fill(x, proj) for x in obj]
    if isinstance(obj, dict):
        return {k: _fill(v, proj) for k, v in obj.items()}
    return obj


def load_spec(proj, spec_path=None):
    """DEFAULT_SPEC with --spec's top-level keys replaced, '{proj}' filled ('{mod}' stays)."""
    spec = copy.deepcopy(DEFAULT_SPEC)
    if spec_path:
        with open(spec_path) as f:
            over = json.load(f)
        if not isinstance(over, dict):
            raise ValueError("--spec %s: a JSON object expected" % spec_path)
        spec.update(over)
    spec = _fill(spec, proj)
    for name, m in spec["methods"].items():
        if not m.get("identity") and not m.get("fields"):
            raise ValueError("method %s: 'fields' (or identity true) required" % name)
        if m.get("subset") and m["subset"] not in spec.get("subsets", {}):
            raise ValueError("method %s: unknown subset %r" % (name, m["subset"]))
        if m.get("primary") and m["primary"] not in (m.get("templates") or {}):
            raise ValueError("method %s: primary %r is not one of its templates" % (name, m["primary"]))
    return spec


def mods_of(spec, m):
    return [x for x in spec["modalities"] if x in (m.get("modalities") or spec["modalities"])]


def mfields(m, mod):
    """Fields folder of method m for modality mod: 'fields' is a path with '{mod}', or {modality: path} (e.g. a PET
    run on another processed dataset, adni_tau_pet_mni_v2, whose outputs do not follow the '{mod}' pattern)."""
    f = m.get("fields")
    if isinstance(f, dict):
        f = f.get(mod)
    return f.replace("{mod}", mod) if f else None


def conv_of(m):
    c = (m.get("conv") or CONV).split()
    if len(c) != 3:
        raise ValueError("bad convention %r (components signs units)" % m.get("conv"))
    return F.Convention(c[0], c[1], c[2])


def subset_file(spec, m):
    return spec["subsets"][m["subset"]] if m.get("subset") else None


def tpl_files(m, F_, tpl):
    """(atlas, atlas_seg) of template tpl (None = the primary atlas.nii.gz / atlas_seg.nii.gz)."""
    if tpl is None:
        return os.path.join(F_, m.get("atlas", "atlas.nii.gz")), os.path.join(F_, m.get("atlas_seg", "atlas_seg.nii.gz"))
    a, s = m["templates"][tpl]
    return os.path.join(F_, a), os.path.join(F_, s)


def _field_args(m, F_):
    c = conv_of(m)
    return ["--fwd", os.path.join(F_, "{subject_dir}_fwd.nii.gz"), "--inv", os.path.join(F_, "{subject_dir}_inv.nii.gz"),
            "--components", c.components, "--signs", c.signs, "--units", c.units]


def eval_parts(spec, workers=1):
    """Ordered eval parts: dicts name, kind, method, mod, tpl, argv (evaluation CLI), out, needs, gate."""
    parts = []
    er = spec["roots"]["eval"]
    for name, m in spec["methods"].items():
        for mod in mods_of(spec, m):
            P = spec["processed"][mod]
            F_ = mfields(m, mod)
            sf = subset_file(spec, m)
            sel = ["--subjects-file", sf] if sf else []
            needs = [P] + ([sf] if sf else []) + ([F_] if F_ else [])
            fa = [] if m.get("identity") else _field_args(m, F_)
            ident = ["--identity"] if m.get("identity") else []
            gate = None
            if not m.get("identity"):
                gate = {"key": "%s_%s" % (mod, name), "conv": conv_of(m).as_dict(),
                        "out": os.path.join(er, "%s_%s" % (mod, name), "convention.json"),
                        "argv": ["check-convention", "--processed-dir", P, "--label-name", spec["label_name"]] + sel
                        + fa[:4] + ["--units", conv_of(m).units, "--moved", os.path.join(F_, "{subject_dir}_moved.nii.gz"),
                                    "--n-subjects", "2",
                                    "--out", os.path.join(er, "%s_%s" % (mod, name), "convention.json")]}

            def mk(pname, kind, label, extra, tpl=None, more_needs=()):
                out = os.path.join(er, pname)
                argv = (["run", "--processed-dir", P, "--label-name", label] + sel
                        + ["--method", pname] + ident + fa + extra
                        + ["--lncc-window", str(spec["lncc_window"]), "--workers", str(workers), "--out", out])
                parts.append({"name": pname, "kind": kind, "stage": "eval", "method": name, "mod": mod, "tpl": tpl,
                              "argv": argv, "out": out, "marker": os.path.join(out, "summary.json"),
                              "needs": needs + list(more_needs), "gate": gate})

            base = "%s_%s" % (mod, name)
            atl = []
            if not m.get("identity"):
                a_, s_ = tpl_files(m, F_, None)
                atl = ["--atlas", a_, "--atlas-seg", s_]
            mk(base, "eval", spec["label_name"], atl + ["--pairs", str(spec["pairs"]), "--seed", str(spec["seed"]),
                                                       "--forward-metrics"], more_needs=atl[1::2])
            for tpl in (m.get("templates") or {}):
                if tpl == m.get("primary"):
                    continue
                a_, s_ = tpl_files(m, F_, tpl)
                mk("%s_%s" % (base, tpl), "eval_tpl", spec["label_name"],
                   ["--atlas", a_, "--atlas-seg", s_, "--pairs", "none", "--forward-metrics"], tpl=tpl,
                   more_needs=[a_, s_])
            t18 = atl[:2]
            mk(base + "_t18", "eval_t18", spec["label_name_18"],
               t18 + ["--pairs", str(spec["pairs_18"]), "--seed", str(spec["seed"])], more_needs=t18[1:])
    return parts


def consistency_parts(spec):
    out = []
    for name, m in spec["methods"].items():
        mods = mods_of(spec, m)
        note = None
        if m.get("identity"):
            note = "zero by construction"
        elif not ("t1" in mods and "pet" in mods):
            note = "needs both modalities (t1 and pet)"
        o = os.path.join(spec["roots"]["consistency"], name)
        p = {"name": name, "kind": "consistency", "stage": "consistency", "method": name, "note": note, "out": o,
             "marker": os.path.join(o, "summary.json")}
        if note is None:
            p.update(proc_a=spec["processed"]["t1"], fields_a=mfields(m, "t1"), proc_b=spec["processed"]["pet"],
                     fields_b=mfields(m, "pet"), conv=m.get("conv") or CONV, subjects=subset_file(spec, m),
                     needs=[spec["processed"]["t1"], spec["processed"]["pet"], mfields(m, "t1"), mfields(m, "pet")]
                     + ([subset_file(spec, m)] if subset_file(spec, m) else []))
        out.append(p)
    return out


def loo_parts(spec):
    out = []
    for name, m in spec["methods"].items():
        if not m.get("ours"):
            continue
        for mod in mods_of(spec, m):
            F_ = mfields(m, mod)
            sf = subset_file(spec, m)
            o = os.path.join(spec["roots"]["loo"], "adni_%s_%s" % (mod, name))
            argv = (["--predict-dir", F_, "--processed-dir", spec["processed"][mod], "--label-name", spec["label_name"],
                     "--checkpoint", "auto", "--lncc-window", str(spec["lncc_window"]), "--out", o]
                    + (["--subjects-file", sf] if sf else []))
            out.append({"name": "%s_%s" % (mod, name), "kind": "loo", "stage": "loo", "method": name, "mod": mod,
                        "argv": argv, "out": o, "marker": os.path.join(o, "summary.json"),
                        "needs": [os.path.join(F_, "template_stats.npz"), spec["processed"][mod]] + ([sf] if sf else []),
                        "script": "template_loo"})
    return out


def detail_parts(spec, check_exists=False):
    out = []
    for name, m in spec["methods"].items():
        if m.get("identity"):
            continue
        for mod in mods_of(spec, m):
            F_ = mfields(m, mod)
            sf = subset_file(spec, m)
            pname = "%s_%s" % (mod, name)
            o = os.path.join(spec["roots"]["detail"], pname)
            argv = ["--processed-dir", spec["processed"][mod], "--label-name", spec["label_name"]]
            needs = [F_, spec["processed"][mod]]
            if m.get("ours"):
                argv += ["--atlas-seg", os.path.join(F_, "atlas_seg.nii.gz")]
                for tpl in (m.get("templates") or {}):
                    a_, _ = tpl_files(m, F_, tpl)
                    if check_exists and not os.path.isfile(a_):
                        continue
                    argv += ["--atlas", "%s=%s" % (tpl, a_)]
                argv += ["--stats", os.path.join(F_, "template_stats.npz")]
                needs += [os.path.join(F_, "atlas_seg.nii.gz"), os.path.join(F_, "template_stats.npz")]
            else:
                s = os.path.join(spec["roots"]["eval"], pname, "summary.json")
                argv += ["--eval-summary", "%s=%s" % (name, s)]
                needs.append(s)
            argv += (["--subjects-file", sf] if sf else []) + ["--out", o]
            out.append({"name": pname, "kind": "detail", "stage": "detail", "method": name, "mod": mod, "argv": argv,
                        "out": o, "marker": os.path.join(o, "summary.json"), "needs": needs + ([sf] if sf else []),
                        "script": "template_detail"})
    return out


def selected(part, only):
    if not only:
        return True
    names = [part["name"], part.get("method", "")]
    if part.get("mod"):
        names.append("%s_%s" % (part["mod"], part["method"]))
    return any(fnmatch.fnmatchcase(n, pat) for pat in only for n in names if n)


def parse_only(s):
    return [x for x in (s or "").replace(",", " ").split() if x]


def _q(argv):
    return " ".join(("'%s'" % x) if (" " in x or "{" in x or "*" in x) else x for x in argv)


def _missing(paths):
    return [p for p in paths if p and not os.path.exists(p)]


def _load_script(name):
    spec = importlib.util.spec_from_file_location("_pte_" + name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call(fn, argv):
    """rc of fn(argv); exceptions / SystemExit -> rc 1 (or the SystemExit code)."""
    try:
        rc = fn(argv)
        return int(rc or 0)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    except Exception:  # noqa: BLE001 - one failing part must not stop the stage
        traceback.print_exc()
        return 1


# ------------------------------------------------------------------ stages
def cmd_parts(spec, a):
    for p in eval_parts(spec, a.workers):
        if p["gate"] and p["kind"] == "eval":
            print("%-34s %-12s python -m evaluation %s" % (p["gate"]["key"], "gate", _q(p["gate"]["argv"])))
        print("%-34s %-12s python -m evaluation %s" % (p["name"], p["kind"], _q(p["argv"])))
    for p in consistency_parts(spec):
        if p["note"]:
            print("%-34s %-12s skipped (%s)" % (p["name"], "consistency", p["note"]))
        else:
            print("%-34s %-12s %s" % (p["name"], "consistency", _cons_desc(spec, p)))
    for p in loo_parts(spec) + detail_parts(spec):
        print("%-34s %-12s python scripts/%s.py %s" % (p["name"], p["kind"], p["script"], _q(p["argv"])))
    for mod in spec["modalities"]:
        cols = figure_columns(spec, mod)
        print("%-34s %-12s %d columns: %s" % ("figure_" + mod, "figure", len(cols), ", ".join(c["key"] for c in cols)))
    return 0


TWIN_MIN_NCC = 0.999  # best NCC needed to accept an ambiguity that is only the swap-and-negate twin


def _is_twin(a, b):
    """b is a's swap-and-negate twin: same components and units, every sign flipped, swap_roles flipped. For small,
    nearly exactly invertible fields inv ~ -fwd, so the twin warps almost identically (BrainMorph TPS on T1)."""
    flip = {"+": "-", "-": "+"}
    return (a.get("components") == b.get("components") and a.get("units") == b.get("units")
            and bool(a.get("swap_roles")) != bool(b.get("swap_roles"))
            and len(a.get("signs", "")) == len(b.get("signs", ""))
            and all(flip.get(x) == y for x, y in zip(a.get("signs", ""), b.get("signs", ""))))


def _conv_key(d):
    return {k: d.get(k) for k in ("components", "signs", "units", "swap_roles")}


def gate_accepts(rec, conv):
    """(ok, reason) for a check-convention record: unambiguous with best == conv, or ambiguous only because the
    runner-up is the twin of conv while the best (== conv) has NCC >= TWIN_MIN_NCC and beats identity by > 0.002."""
    if not rec or _conv_key(rec.get("best") or {}) != _conv_key(conv):
        return False, "best convention differs from the expected one"
    if rec.get("unambiguous"):
        return True, "unambiguous"
    rk = rec.get("ranking") or []
    if len(rk) < 2:
        return False, "ambiguous (ranking missing)"
    b, c = rk[0], rk[1]
    if _conv_key(b) != _conv_key(conv):
        return False, "ambiguous (ranking[0] is not the expected convention)"
    if not _is_twin(b, c):
        return False, "ambiguous (runner-up %s is not the swap-and-negate twin)" % _conv_key(c)
    if float(b.get("ncc", 0)) < TWIN_MIN_NCC or float(b.get("ncc", 0)) <= float(rec.get("identity_ncc", 1)) + 0.002:
        return False, "ambiguous (best NCC %.4f < %.3f or not above identity %.4f + 0.002)" % (
            float(b.get("ncc", 0)), TWIN_MIN_NCC, float(rec.get("identity_ncc", 1)))
    return True, "accepted: runner-up is the swap-and-negate twin (best NCC %.4f, twin %.4f, identity %.4f)" % (
        float(b["ncc"]), float(c.get("ncc", 0)), float(rec.get("identity_ncc", 0)))


def _read_rec(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _gate(g, dry):
    """True when the convention gate passes (an earlier passing convention.json is reused)."""
    if dry:
        print("GATE %s: python -m evaluation %s" % (g["key"], _q(g["argv"])))
        return True
    if os.path.isfile(g["out"]):
        ok, why = gate_accepts(_read_rec(g["out"]), g["conv"])
        if ok:
            print("=== gate %s: passed earlier (%s; %s)" % (g["key"], g["out"], why))
            return True
        os.remove(g["out"])  # a stale failing record must not be read after a crashed re-check
    os.makedirs(os.path.dirname(g["out"]), exist_ok=True)
    print("=== gate %s %s: python -m evaluation %s" % (g["key"], time.strftime("%H:%M:%S"), _q(g["argv"])), flush=True)
    rc = _call(EV.main, g["argv"])
    rec = _read_rec(g["out"])
    best = rec.get("best") if rec else None
    ok, why = gate_accepts(rec, g["conv"])
    ok = ok and rc in (0, 2)  # rc 2 = check-convention's AMBIGUOUS exit; other codes are errors
    print("=== gate %s: %s (rc %s, best %s, expected %s; %s)" % (g["key"], "PASS" if ok else "FAIL", rc, best,
                                                                 g["conv"], why), flush=True)
    return ok


def cmd_eval(spec, a):
    only = parse_only(a.only)
    fails = 0
    gates = {}
    for p in eval_parts(spec, a.workers):
        if not selected(p, only):
            continue
        if a.dry_run:
            if p["gate"] and p["gate"]["key"] not in gates:
                gates[p["gate"]["key"]] = _gate(p["gate"], True)
            print("RUN %s: python -m evaluation %s" % (p["name"], _q(p["argv"])))
            continue
        if os.path.isfile(p["marker"]):
            print("=== %s: done (%s exists), skipped" % (p["name"], p["marker"]))
            continue
        miss = _missing(p["needs"])
        if miss:
            print("MISSING %s: %s" % (p["name"], ", ".join(miss)), flush=True)
            fails += 1
            continue
        g = p["gate"]
        if g is not None:
            if g["key"] not in gates:
                gates[g["key"]] = _gate(g, False)
            if not gates[g["key"]]:
                print("FAILED %s: convention gate %s failed" % (p["name"], g["key"]), flush=True)
                fails += 1
                continue
        t0 = time.time()
        print("=== %s %s: python -m evaluation %s" % (p["name"], time.strftime("%H:%M:%S"), _q(p["argv"])), flush=True)
        rc = _call(EV.main, p["argv"])
        print("=== %s rc %d (%.0f s)" % (p["name"], rc, time.time() - t0), flush=True)
        if rc != 0:
            fails += 1
    print("finished eval: %d failed part(s)" % fails)
    return fails


def cmd_subset(spec, a):
    name = a.name or "n%d" % a.n
    out = a.out or spec["subsets"].get(name) or os.path.join(spec["roots"]["out"], "subset_%s.txt" % name)
    ids = None
    for mod in spec["modalities"]:
        try:
            subs = EV.find_subjects(spec["processed"][mod], spec["label_name"])
        except (OSError, ValueError) as e:      # no processed data yet (e.g. a local dry run)
            print("MISSING subset: %s" % e, file=sys.stderr)
            return 1
        s = set(x["subject"] for x in subs)
        ids = s if ids is None else ids & s
    ids = sorted(ids)
    if a.n > len(ids):
        print("ERROR: --n %d > %d patients present in both datasets" % (a.n, len(ids)), file=sys.stderr)
        return 2
    seed = spec["seed"] if a.seed is None else a.seed
    pick = sorted(np.random.RandomState(seed).choice(ids, a.n, replace=False).tolist())
    print("%d patients in both datasets; subset %s: %d (seed %d)" % (len(ids), name, len(pick), seed))
    if a.dry_run:
        print("RUN subset: would write %s" % out)
        return 0
    if os.path.isfile(out):
        with open(out) as f:
            old = [x.split("#", 1)[0].strip() for x in f]
        old = [x for x in old if x]
        if old == pick:
            print("unchanged: %s" % out)
            return 0
        print("ERROR: %s exists with a different list (%d of %d ids differ); delete it first to replace it"
              % (out, len(set(old) ^ set(pick)), len(set(old) | set(pick))), file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(pick) + "\n")
    print("wrote %s" % out)
    return 0


# ------------------------------------------------------------------ consistency
_C = {}


def _cons_for_j(task):
    """Per-pair rows for every moving i of one fixed j (forked workers share _C)."""
    j, ii = task
    sa, sb = _C["src_a"], _C["src_b"]
    A, B = _C["subs_a"], _C["subs_b"]
    sp = _C["spacing"]
    m = _C["masks"][j]
    inv_a, inv_b = sa.get("inv", A[j]), sb.get("inv", B[j])
    rows = []
    for i in ii:
        ua = F.compose(inv_a, sa.get("fwd", A[i]))
        ub = F.compose(inv_b, sb.get("fwd", B[i]))
        d = F.norm_mm(ub - ua, sp)[m]
        row = {"moving": A[i]["subject"], "fixed": A[j]["subject"]}
        if d.size:
            row.update(diff_mean_mm=float(d.mean(dtype=np.float64)), diff_median_mm=float(np.median(d)),
                       diff_p95_mm=float(np.percentile(d, 95)),
                       disp_a_mean_mm=float(F.norm_mm(ua, sp)[m].mean(dtype=np.float64)),
                       disp_b_mean_mm=float(F.norm_mm(ub, sp)[m].mean(dtype=np.float64)))
        else:
            row.update({k: float("nan") for k in CONS_METRICS})
        rows.append(row)
    return rows


def consistency(proc_a, fields_a, conv_a, proc_b, fields_b, conv_b, label_name, subjects, pairs, seed, workers, out):
    """PET-vs-T1 consistency of one method's pairwise maps (module docstring); writes per_pair.csv,
    per_subject.csv and summary.json (written last) in out; returns the summary dict.

    fields_* = folder with {subject_dir}_fwd / _inv.nii.gz; conv_* = Convention or 'xyz +++ mm';
    subjects = optional subjects file (patient ids); mask = labels_<label_name> > 0 of dataset a."""
    t0 = time.time()
    convs = [c if isinstance(c, F.Convention) else F.Convention(*c.split()) for c in (conv_a, conv_b)]
    sa_all = EV.find_subjects(proc_a, label_name, subjects)
    sb_all = {s["subject"]: s for s in EV.find_subjects(proc_b, label_name, subjects)}
    A = [s for s in sa_all if s["subject"] in sb_all]
    B = [sb_all[s["subject"]] for s in A]
    if len(A) < 2:
        raise ValueError("need >= 2 patients in both %s and %s, found %d" % (proc_a, proc_b, len(A)))
    if len(A) != len(sa_all) or len(A) != len(sb_all):
        print("note: %d patients matched (%d in a, %d in b)" % (len(A), len(sa_all), len(sb_all)))
    ra, rb = nib.load(A[0]["image"]), nib.load(B[0]["image"])
    shape = tuple(int(x) for x in ra.shape[:3])
    if tuple(rb.shape[:3]) != shape or not np.allclose(ra.affine, rb.affine, atol=1e-3):
        raise ValueError("the two datasets are not on the same grid")
    sp = EV.spacing_of(ra.affine)
    srcs = []
    for fld, conv in ((fields_a, convs[0]), (fields_b, convs[1])):
        srcs.append(F.FieldSource(os.path.join(fld, "{subject_dir}_fwd.nii.gz"),
                                  os.path.join(fld, "{subject_dir}_inv.nii.gz"), conv, shape, sp))
    masks = np.empty((len(A),) + shape, bool)
    for k, s in enumerate(A):
        masks[k] = np.asanyarray(nib.load(s["labels"]).dataobj).reshape(shape) > 0
    srcs[0].preload("fwd", A)
    srcs[1].preload("fwd", B)
    print("consistency: %d patients, fields preloaded (%.0f s)" % (len(A), time.time() - t0), flush=True)
    sel = EV.select_pairs(len(A), str(pairs), seed)
    by_j = {}
    for i, j in sel:
        by_j.setdefault(j, []).append(i)
    _C.clear()
    _C.update(src_a=srcs[0], src_b=srcs[1], subs_a=A, subs_b=B, spacing=sp, masks=masks)
    rows = []
    for k, rr in enumerate(EV._map(_cons_for_j, sorted(by_j.items()), workers)):
        rows += rr
        if (k + 1) % 10 == 0:
            print("pairs: %d / %d fixed subjects, %.0f s" % (k + 1, len(by_j), time.time() - t0), flush=True)
    _C.clear()
    os.makedirs(out, exist_ok=True)
    EV._write_csv(os.path.join(out, "per_pair.csv"), rows)
    per_sub = []
    for s in A:
        rr = [r for r in rows if r["moving"] == s["subject"]]
        if rr:
            row = {"subject": s["subject"], "n_pairs": len(rr)}
            row.update({k: float(np.nanmean([r[k] for r in rr])) for k in CONS_METRICS})
            per_sub.append(row)
    EV._write_csv(os.path.join(out, "per_subject.csv"), per_sub)
    met = {k: EV._summ([r[k] for r in rows]) for k in CONS_METRICS}
    md, ma = met["diff_mean_mm"].get("mean"), met["disp_a_mean_mm"].get("mean")
    summary = {"n_subjects": len(A), "n_pairs": len(rows), "pairs": str(pairs), "seed": seed, "metrics": met,
               "rel": (md / ma) if (md is not None and ma) else None,
               "definition": "d_ij = |u_ij^b - u_ij^a| (mm), u_ij = compose(inv_j, fwd_i), over labels_%s_j > 0 of a; "
                             "rel = mean d / mean |u^a|; a = T1, b = PET in pet_template_eval" % label_name,
               "inputs": {"proc_a": os.path.abspath(proc_a), "fields_a": fields_a, "conv_a": convs[0].as_dict(),
                          "proc_b": os.path.abspath(proc_b), "fields_b": fields_b, "conv_b": convs[1].as_dict(),
                          "label_name": label_name, "subjects_file": subjects},
               "subjects": [s["subject"] for s in A], "workers": workers, "seconds": time.time() - t0}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("consistency: %d pairs, mean diff %.4f mm, rel %s (%.0f s)" % (
        len(rows), md if md is not None else float("nan"), summary["rel"], summary["seconds"]), flush=True)
    return summary


def _cons_desc(spec, p, pairs=None):
    return ("pairs %s seed %s: T1 %s vs PET %s (%s)%s -> %s" % (
        pairs or spec["pairs"], spec["seed"], p["fields_a"], p["fields_b"], p["conv"],
        " subjects %s" % p["subjects"] if p["subjects"] else "", p["out"]))


def cmd_consistency(spec, a):
    only = parse_only(a.only)
    fails = 0
    pairs = a.pairs or spec["pairs"]
    for p in consistency_parts(spec):
        if not selected(p, only):
            continue
        if p["note"]:
            print("=== consistency %s: skipped (%s)" % (p["name"], p["note"]))
            continue
        if a.dry_run:
            print("RUN consistency %s: %s" % (p["name"], _cons_desc(spec, p, pairs)))
            continue
        if os.path.isfile(p["marker"]):
            print("=== consistency %s: done (%s exists), skipped" % (p["name"], p["marker"]))
            continue
        miss = _missing(p["needs"])
        if miss:
            print("MISSING consistency %s: %s" % (p["name"], ", ".join(miss)), flush=True)
            fails += 1
            continue
        print("=== consistency %s %s: %s" % (p["name"], time.strftime("%H:%M:%S"), _cons_desc(spec, p, pairs)),
              flush=True)
        try:
            consistency(p["proc_a"], p["fields_a"], p["conv"], p["proc_b"], p["fields_b"], p["conv"],
                        spec["label_name"], p["subjects"], pairs, spec["seed"], a.workers, p["out"])
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            fails += 1
    print("finished consistency: %d failed part(s)" % fails)
    return fails


# ------------------------------------------------------------------ loo / detail
def _script_stage(parts, a, label):
    only = parse_only(a.only)
    fails = 0
    mods = {}
    for p in parts:
        if not selected(p, only):
            continue
        if a.dry_run:
            print("RUN %s %s: python scripts/%s.py %s" % (label, p["name"], p["script"], _q(p["argv"])))
            continue
        if os.path.isfile(p["marker"]):
            print("=== %s %s: done (%s exists), skipped" % (label, p["name"], p["marker"]))
            continue
        miss = _missing(p["needs"])
        if miss:
            print("MISSING %s %s: %s" % (label, p["name"], ", ".join(miss)), flush=True)
            fails += 1
            continue
        if p["script"] not in mods:
            mods[p["script"]] = _load_script(p["script"])
        print("=== %s %s %s: python scripts/%s.py %s" % (label, p["name"], time.strftime("%H:%M:%S"), p["script"],
                                                        _q(p["argv"])), flush=True)
        rc = _call(mods[p["script"]].main, p["argv"])
        print("=== %s %s rc %d" % (label, p["name"], rc), flush=True)
        if rc != 0:
            fails += 1
    print("finished %s: %d failed part(s)" % (label, fails))
    return fails


def cmd_loo(spec, a):
    return _script_stage(loo_parts(spec), a, "loo")


def cmd_detail(spec, a):
    return _script_stage(detail_parts(spec, check_exists=not a.dry_run), a, "detail")


# ------------------------------------------------------------------ table
def _read_json(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except ValueError:
        return None


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    if isinstance(d, dict):
        d = d.get("mean") if d.get("n", 1) else None
    if d is None:
        return None
    try:
        v = float(d)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _per_subject(path, key):
    if not os.path.isfile(path):
        return None
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                v = float(r.get(key, ""))
            except ValueError:
                continue
            if np.isfinite(v):
                out[r["subject"]] = v
    return out


def paired_drop(t1_csv, pet_csv, key="template_dice"):
    """Per-subject PET - T1 of key (matched by subject): mean, sd, Wilcoxon p (scipy 1.4), n."""
    a, b = _per_subject(t1_csv, key), _per_subject(pet_csv, key)
    if not a or not b:
        return {}
    common = sorted(set(a) & set(b))
    if not common:
        return {}
    d = np.asarray([b[s] - a[s] for s in common], np.float64)
    p = None
    if d.size >= 2 and np.any(d != 0):
        from scipy import stats
        try:
            p = float(stats.wilcoxon(d)[1])
        except ValueError:
            p = None
    return {"tdice_drop_mean": float(d.mean()), "tdice_drop_sd": float(d.std(ddof=1)) if d.size > 1 else None,
            "tdice_drop_p": p, "tdice_drop_n": int(d.size)}


def table_rows(spec):
    """[(row label, method, tpl)]: one row per method, plus one per non-primary template of 'ours'."""
    rows = []
    for name, m in spec["methods"].items():
        rows.append((name, name, None))
        for tpl in (m.get("templates") or {}):
            if tpl != m.get("primary"):
                rows.append(("%s/%s" % (name, tpl), name, tpl))
    return rows


def row_values(spec, name, tpl, mod):
    m = spec["methods"][name]
    if mod not in mods_of(spec, m):
        return {c[0]: None for c in TABLE_COLS}
    er = spec["roots"]["eval"]
    base = "%s_%s" % (mod, name)
    src = {"eval": _read_json(os.path.join(er, base + ("_" + tpl if tpl else ""), "summary.json")),
           "pairs": None if tpl else _read_json(os.path.join(er, base, "summary.json")),
           "t18": None if tpl else _read_json(os.path.join(er, base + "_t18", "summary.json")),
           "loo": (_read_json(os.path.join(spec["roots"]["loo"], "adni_%s_%s" % (mod, name), "summary.json"))
                   if (m.get("ours") and not tpl) else None)}
    det = _read_json(os.path.join(spec["roots"]["detail"], base, "summary.json"))
    key = tpl or (m.get("primary") if m.get("ours") else name)
    src["detail"] = ((det or {}).get("atlases") or {}).get(key)
    return {col: _get(src[s], path) for col, s, path in TABLE_COLS}


def build_table(spec):
    mods = spec["modalities"]
    blocks = {mod: {} for mod in mods}
    blocks["drop"] = {}
    er = spec["roots"]["eval"]
    for label, name, tpl in table_rows(spec):
        vals = {mod: row_values(spec, name, tpl, mod) for mod in mods}
        for mod in mods:
            blocks[mod][label] = vals[mod]
        drop = {}
        if "t1" in vals and "pet" in vals:
            for c in TABLE_COLS:
                x, y = vals["t1"][c[0]], vals["pet"][c[0]]
                drop[c[0]] = (y - x) if (x is not None and y is not None) else None
        cons = None if tpl else _read_json(os.path.join(spec["roots"]["consistency"], name, "summary.json"))
        drop["cons_mean_mm"] = _get(cons, ("metrics", "diff_mean_mm"))
        drop["cons_median_mm"] = _get(cons, ("metrics", "diff_median_mm"))
        drop["cons_rel"] = _get(cons, ("rel",))
        sfx = "_" + tpl if tpl else ""
        pd = paired_drop(os.path.join(er, "t1_%s%s" % (name, sfx), "per_subject.csv"),
                         os.path.join(er, "pet_%s%s" % (name, sfx), "per_subject.csv"))
        for k in DROP_COLS[3:]:
            drop[k] = pd.get(k)
        blocks["drop"][label] = drop
    return blocks


def _fmt(v):
    if v is None:
        return NA
    if isinstance(v, int):
        return str(v)
    return "%.4g" % v


PET_MASK_NOTE = ("the PET images are intensity-normalised inside the T1 SynthSeg brain mask and set to 0 "
                 "outside it (scripts/adni_tau_mni.py, design.md 3.3), so every PET method sees the T1 brain "
                 "outline; part of the boundary alignment in the PET runs therefore comes from T1 anatomy.")


def cmd_table(spec, a):
    out = a.out or spec["roots"]["out"]
    blocks = build_table(spec)
    if a.dry_run:
        print("RUN table: would write %s/table.{md,csv,json} (%d rows)" % (out, len(blocks["drop"])))
        return 0
    os.makedirs(out, exist_ok=True)
    cols = [c[0] for c in TABLE_COLS]
    titles = dict(spec.get("modality_titles") or {})
    with open(os.path.join(out, "table.json"), "w") as f:
        json.dump({"columns": cols, "drop_columns": cols + DROP_COLS, "blocks": blocks,
                   "notes": {"drop": "PET - T1 (same patients, same T1 labels); cons_* = PET-vs-T1 pairwise map "
                                     "consistency (mean over pairs of the per-pair mean / median, rel = mean d / "
                                     "mean |u^T1|); tdice_drop_* = per-subject paired PET - T1 template Dice "
                                     "(mean, SD, Wilcoxon p, n)",
                             "rows": "method = primary atlas; method/<tpl> = template-only evaluation of that "
                                     "template (same fields)",
                             "pet_mask": PET_MASK_NOTE}}, f, indent=1)
    with open(os.path.join(out, "table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "row"] + cols + DROP_COLS)
        for b, rows in blocks.items():
            for label, v in rows.items():
                w.writerow([b, label] + [_fmt(v.get(c)) for c in cols + DROP_COLS])
    lines = ["# PET vs T1 population templates (ADNI tau, scripts/pet_template_eval.py table)", "",
             "Methods note (PET - T1 drop): " + PET_MASK_NOTE, ""]
    for b, rows in blocks.items():
        cc = cols + (DROP_COLS if b == "drop" else [])
        lines += ["## %s" % ("PET - T1" if b == "drop" else titles.get(b, b)), "",
                  "| row | " + " | ".join(cc) + " |", "|" + "---|" * (len(cc) + 1)]
        for label, v in rows.items():
            lines.append("| %s | %s |" % (label, " | ".join(_fmt(v.get(c)) for c in cc)))
        lines.append("")
    with open(os.path.join(out, "table.md"), "w") as f:
        f.write("\n".join(lines))
    n_na = sum(1 for rows in blocks.values() for v in rows.values() for x in v.values() if x is None)
    print("wrote %s/table.{md,csv,json} (%d rows per block, %d n/a cells)" % (out, len(blocks["drop"]), n_na))
    return 0


# ------------------------------------------------------------------ figure
def figure_columns(spec, mod):
    """[{key, title, atlas, seg}] of the figure of modality mod (columns of the spec)."""
    titles = spec.get("modality_titles") or {}
    items = [(mod, c) for c in spec.get("figure_columns") or []]
    ref = spec.get("figure_reference")
    if ref and ref.split(":", 1)[0] != mod:
        items.append(tuple(ref.split(":", 1)))
    out = []
    for m_mod, c in items:
        name, _, tpl = c.partition(":")
        m = spec["methods"].get(name)
        if m is None or m.get("identity") or m_mod not in mods_of(spec, m):
            continue
        tpl = tpl or None
        if tpl and tpl not in (m.get("templates") or {}):
            raise ValueError("figure column %s: unknown template %s" % (c, tpl))
        a_, s_ = tpl_files(m, mfields(m, m_mod), tpl)
        key = "%s_%s%s" % (m_mod, name, "_" + tpl if tpl else "")
        title = "%s %s%s" % (titles.get(m_mod, m_mod), m.get("title", name), " " + TPL_TITLES.get(tpl, tpl) if tpl else "")
        out.append({"key": key, "title": title, "atlas": a_, "seg": s_})
    return out


FIG_CAPTION_NOTE = ("Panel numbers are the RAW mean |grad| of each atlas in a common brain mask (figure_atlas.py "
                    "--metric grad); raw |grad| scales with image contrast. The primary PET sharpness is the "
                    "p90-p10-normalised cortex |grad| in table.md (column sharp_cortex_norm_p9010).")


def _link(target, link):
    if os.path.islink(link):
        if os.readlink(link) == target:
            return
        os.remove(link)
    elif os.path.exists(link):
        raise ValueError("%s exists and is not a symlink" % link)
    os.symlink(target, link)


def cmd_figure(spec, a):
    mod = a.modality
    if mod not in spec["processed"]:
        print("ERROR: unknown modality %s" % mod, file=sys.stderr)
        return 2
    out = a.out or spec["roots"]["out"]
    src = os.path.join(out, "fig_src", mod)
    cols = figure_columns(spec, mod)
    present = []
    for c in cols:
        if not a.dry_run and not os.path.isfile(c["atlas"]):
            print("SKIP column %s: missing %s" % (c["key"], c["atlas"]))
            continue
        present.append(c)
    png = os.path.join(out, "fig_%s_atlas.png" % mod)
    argv = [sys.executable, os.path.join(HERE, "figure_atlas.py"), "--src", src,
            "--methods", ",".join(["affine_mean"] + [c["key"] for c in present])]
    for c in present:
        argv += ["--column", "%s=%s" % (c["key"], c["title"])]
    argv += ["--metric", "grad"] + list(a.figure_arg or []) + ["--out", png]
    if a.dry_run:
        print("RUN figure %s: stage %s (inputs -> %s, %d columns) then %s" % (
            mod, src, spec["processed"][mod], len(present), _q(argv)))
        return 0
    if not os.path.isdir(spec["processed"][mod]):
        print("MISSING figure %s: %s" % (mod, spec["processed"][mod]))
        return 1
    subs = EV.find_subjects(spec["processed"][mod], spec["label_name"])
    os.makedirs(os.path.join(src, "inputs"), exist_ok=True)
    for s in subs:
        _link(os.path.abspath(s["image"]), os.path.join(src, "inputs", "%s.nii.gz" % s["subject"]))
    for c in present:
        d = os.path.join(src, c["key"])
        os.makedirs(d, exist_ok=True)
        _link(os.path.abspath(c["atlas"]), os.path.join(d, "atlas.nii.gz"))
        if os.path.isfile(c["seg"]):
            _link(os.path.abspath(c["seg"]), os.path.join(d, "atlas_seg.nii.gz"))
    print("staged %s: %d inputs, %d columns (%s)" % (src, len(subs), len(present), ", ".join(c["key"] for c in present)))
    if a.stage_only:
        return 0
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "fig_%s_atlas.caption.txt" % mod), "w") as f:
        f.write(FIG_CAPTION_NOTE + "\n")
    print("caption note: %s" % FIG_CAPTION_NOTE)
    print("=== figure: %s" % _q(argv), flush=True)
    return subprocess.call(argv)


# ------------------------------------------------------------------ CLI
STAGES = {"subset": cmd_subset, "parts": cmd_parts, "eval": cmd_eval, "consistency": cmd_consistency,
          "loo": cmd_loo, "detail": cmd_detail, "table": cmd_table, "figure": cmd_figure}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                epilog="see the module docstring for metrics, layout and commands")
    sub = p.add_subparsers(dest="stage", required=True)
    sp = {}
    for name in STAGES:
        s = sub.add_parser(name)
        s.add_argument("--proj", default=DEFAULT_PROJ)
        s.add_argument("--spec", default=None, help="JSON overriding DEFAULT_SPEC's top-level keys")
        if name != "parts":
            s.add_argument("--dry-run", action="store_true", help="print the RUN lines only")
        sp[name] = s
    sp["subset"].add_argument("--n", type=int, default=101)
    sp["subset"].add_argument("--seed", type=int, default=None, help="default: the spec seed (0)")
    sp["subset"].add_argument("--name", default=None, help="subset name (default n<N>; its spec path is the default --out)")
    sp["subset"].add_argument("--out", default=None)
    for name in ("parts", "eval", "consistency"):
        sp[name].add_argument("--workers", type=int, default=1)
    for name in ("eval", "consistency", "loo", "detail"):
        sp[name].add_argument("--only", default=None, help="comma/space list of part names, methods or "
                                                            "<mod>_<method> (fnmatch patterns)")
    sp["consistency"].add_argument("--pairs", default=None, help="'all' or K seeded pairs (default: the spec's)")
    sp["table"].add_argument("--out", default=None, help="default: roots.out of the spec")
    sp["figure"].add_argument("--modality", default="pet")
    sp["figure"].add_argument("--out", default=None, help="default: roots.out of the spec")
    sp["figure"].add_argument("--stage-only", action="store_true", help="stage the src folder, do not draw")
    sp["figure"].add_argument("--figure-arg", action="append", default=[],
                              help="extra figure_atlas.py argument (repeatable; use --figure-arg=--zoom=none)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        spec = load_spec(a.proj, a.spec)
    except (OSError, ValueError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    rc = STAGES[a.stage](spec, a)
    return min(int(rc), 125)


if __name__ == "__main__":
    sys.exit(main())
