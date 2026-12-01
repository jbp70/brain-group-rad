"""Command-line arguments of main.py (TF-free: ``python main.py --help`` imports no TF).

Pattern from the rigid project's ``runtime/args.py`` (argparse + ``str2bool``). Defaults:
* optimizer: Adam, peak LR 3e-4, ``global_clipnorm`` 12 (Adam is nearly invariant to gradient
  scale, so the clip barely matters). On real level-4 data every SGDW run (rigid project
  values: momentum 0.99, Nesterov, wd 3e-5, lr 3e-3; clipped, or unclipped with
  --loss-scale-mm2 100; ReLU or LeakyReLU) collapsed to the identity fixed point (pre-head
  features identical across the group, zero gradient through GroupCentering). Adam 3e-4 with
  LeakyReLU 0.01 learned (milestone-4 report). SGDW stays selectable with --optimizer sgdw
  --lr 3e-3;
* schedule: 1000 warmup steps, then cosine to lr * 1e-3 at ``--steps``;
* losses: lambda_pair 1, p_pair 0.1, flip probability 0.5 per axis, 10 target iterations
  (design 6.1, 3.3); objective divided by --loss-scale-mm2 (default 1, unscaled) and multiplied
  by the task's --task-loss-weights entry (default 1 for every task; milestone 7);
* augmentation ranges: `data_loading.params.DEFAULT_LINEAR_RANGES` (design 3.2);
* curriculum (--curriculum) and global transform (--global-transform): both OFF (design 3.2
  v3.5). With --curriculum the --<task>-* range flags are the END values and --<task>-*-start
  the start values (start <= end is checked only then);
* group size per level: 32 (level 4), 8 (level 2), 2 (level 1) (design 5.1);
* model: `models.config.ModelConfig` defaults (dense-path norm 'layer'); dropout 0.15, or 0.0
  in overfit mode.
* deformable task (milestone 6; 'deform' in --task-ratio): lambda_pdice 1, p_pdice 0.1,
  lambda_smooth 0.5 with first-order smoothness, 7 scaling-and-squaring steps, decoder widths
  half the encoder widths, the deform decoder built iff 'deform' is in the ratio
  (--deform-decoder auto), no residual affine, deform group size = --group-size, no gradient
  checkpointing; overfit stop: window soft template Dice >= 0.9 and folding fraction < 0.001;
  validation pairs capped at 64 per group. Curriculum, global transform and control files are
  linear-only. Best checkpoint: the linear rule over the linear tasks; deform-only runs use
  val_deform/pair_dice_loss (1 - mean pairwise hard Dice); deform + linear runs also keep
  ckpt/best_deform on that key.
* LNCC (design 6.2 v3.9): --lambda-ncc-template / --lambda-ncc-pair default 0 (off, the
  milestone-6/7 deform loss unchanged), --lambda-dice-template 1, --ncc-window per level
  (`data_loading.params.NCC_WINDOW_DEFAULT`: 5 / 7 / 9 at levels 4 / 2 / 1). A deform run needs
  at least one similarity weight > 0.
* level cascade (milestone 8, `.agents/tasks/milestone-8/design.md` §10): --cascade-from None
  (off), --cascade-skip-prob 0, --bn-recal-batches 0 (off), --bn-recal-freeze true,
  --val-pair-chunk 16. With these defaults every run is unchanged (level-4 runs bit-identical).
  --cascade-from is valid with --level 2 (level-4 source) or --level 1 (level-2 cascade source,
  milestone 9 phase 2 design §4.1).
  --frozen-integration-grid None (= inherit; `.agents/tasks/fine-grid-integration/plan.md` D4,
  `resolve_frozen_integration_grid`): 'native' (today) | 'current' (needs --cascade-from).
* level-1 fine-tune (learned-template design 6.1 / 6.2 / 11): --level1-init None (off) restores a
  finished level-1 run on top of the --cascade-from level-2 chain (needs --level 1, --cascade-from,
  --bn-recal-batches 0); --train-parts all (default, today) | deform | template_head selects the
  variables the deform step trains (non-'all' needs --level 1, --cascade-from, --level1-init and a
  deform-only --task-ratio; template_head also no deform stage skip with p > 0 and --template-head
  h1).
* learned template (learned-template design 4 / 5 / 11, NIT N2-3): --template-head none,
  --template-head-channels 16 (8-16), --template-head-dtype float32 (float16 needs --amp),
  --lambda-fwd-ncc 0, --lambda-fwd-dice 0, --lambda-template-anchor 0.1, --template-fwd-mode loo
  (inclusive), --template-jacobian-grad true, --template-reg-chunk 0 (> 0 only with --train-parts
  template_head). `template_on` = head != none or a forward weight > 0; on needs --level 1,
  --cascade-from, 'deform' in --task-ratio, --train-parts deform or template_head and a deform group
  of >= 3 (loo) / >= 2 (inclusive); h1 needs --lambda-fwd-ncc > 0; --lambda-fwd-dice > 0 not with
  template_head. `template_config_from_args` -> TemplateConfig or None (off: no op, no record).
* memory knobs (milestone 9, `.agents/tasks/milestone-9/design-m9-phase1.md` §3): --lean-sampler
  false, --lean-losses false, --split-group-conv false, --gradient-checkpointing none ('full'
  added). None is a ModelConfig field; with the defaults levels 4 and 2 are bit-identical.
  'full' and the two lean flags need 'deform' in --task-ratio. --filters (6 entries),
  --reductions and --dense (>= 1 entries) must be >= 1; `models.width_presets` has named width
  presets that expand to --filters / --decoder-widths.
* per-block widths (fp32-decoder-width; no extra width flags): --filters = stem, L2..L6 (the
  stem = the full-resolution encoder stage), --decoder-widths = D5..D1 (D1 full resolution, D2
  half resolution at level 1; the SVF norm-act follows D1, the SVF head always outputs 3). Both
  are ModelConfig fields: warm start and --cascade-from compare them, so every level of a
  cascade needs the same lists. The default --decoder-widths is None (half the encoder widths);
  an explicit 128,96,64,32,16 builds the same model but is NOT config-equal, so never pass it to
  a cascade from a default-width run. Narrow-width cascade sources for memory measurements are
  random-weight level-4 / level-2 main.py runs (slurm/m11_random_sources.sh). The from-scratch
  retrain width is d12hs (--filters 16,64,128,192,256,384 --decoder-widths 128,96,64,16,8): the
  default of slurm/r_level{4,2,1}.sh and slurm/sweep_level4.py.
* minimum pair count (milestone 9 phase 2, `.agents/tasks/milestone-9-phase2/design-m9-phase2.md`
  section 5): --min-pairs 1 (today: at least 1 sampled training pair per step); 'n' raises the
  floor to the group size N. --p-pair and --p-pdice must be in (0, 1].
* --max-pairs K (retrain-prereqs design 16.3): cap on the sampled training pairs per step, applied
  after --min-pairs (k = min(K, max(floor, round(p N (N - 1))))); K >= 0, 0 = no cap (default).
* intensity augmentation (`.agents/tasks/tf-intensity-aug/plan.md`): --intensity-aug true,
  --intensity-aug-device dali (in the DALI pipelines, every run unchanged); 'tf' runs the same
  chain in the TF post-process (DALI gets IntensityAugConfig.off()); not with
  --overfit-one-group. --intensity-aug false turns it off on both devices.
  --lowres-method nn (default) | tent (retrain-prereqs design section 3; shift-free
  triangle-filtered low-res, TF device only: errors with --intensity-aug-device dali, no effect
  with --intensity-aug false).
* --pair-recompute false (default: today's ops); true = the deform training step's pairwise
  Dice / LNCC one pair at a time under tf.recompute_grad (needs 'deform' in --task-ratio).
  Level-1 option only: it unrolls one serialized block per pair; at level 4 with N 48 (226 pairs)
  graph construction ran ~2 h at 99 % CPU (cluster job 10519650).
* --deform-warmup-step false (default: no extra step); true = main.py runs one discarded deform
  train step before training (`runtime.run.Trainer.deform_warmup_step`, on every start incl.
  resume; needs 'deform' in --task-ratio; ablation-oom-fixes failure 2).
* delayed task start (retrain-prereqs design section 5.2): --task-start-step 'task:step' (default
  None = every task from step 0, today) and --task-start-ramp-steps W (default 0 = no LR ramp).
* non-finite robustness (`.agents/tasks/nonfinite-fixes/plan.md`): --nonfinite-patience-task 20
  (per-task streak guard, 0 = off; --nonfinite-patience unchanged; with 0 a task in a permanent
  hard-failure streak defers every ckpt/last save, incl. the final one, for the rest of the run:
  ``ckpt_last_deferred`` / ``ckpt_last_skipped_final`` events). Opt-in float16 overflow
  mitigations, all off by default (no op added): --fp16-act-clip 0 (C in (0, 32000], needs --amp)
  with --fp16-act-clip-scope deform_decoder | all, --deform-decoder-dtype policy | float16 |
  float32 | float32_fine (needs --amp; float32 / float32_fine need 'deform' in --task-ratio;
  float32_fine = only the decoder stages d2, d1 and the SVF norm/head in float32,
  fp32-decoder-width), --bn-epsilon-override 0. None is a ModelConfig field.
* synthetic contrast (`.agents/tasks/synth-contrast/design.md` 5.4): --synth-prob 0 (off, no op,
  no generator, no config.json `synth` record), --synth-jitter 0.08 (in [0, 0.5]),
  --synth-device gpu | cpu, --synth-label-set synthfine (^[A-Za-z0-9_-]+$),
  --synth-hier-dev-cortex 0.25 (in [0, 0.5], orchestrator OD1). --synth-prob > 0 needs
  --intensity-aug-device tf or --intensity-aug false and is refused with --overfit-one-group or
  --shuffle-mode buffer. `synth_config_from_args` -> SynthConfig or None (p 0).
"""
import argparse
import collections
import datetime
import math
import re

from data_loading import params as P
from models.config import GROUP_CONFIGS, LINEAR_POOLS, ModelConfig
from models.template_config import (FWD_MODES as TEMPLATE_FWD_MODES, HEAD_DTYPES as TEMPLATE_HEAD_DTYPES,
                                    HEADS as TEMPLATE_HEADS, HEAD_CHANNELS_RANGE, TemplateConfig,
                                    TemplateHeadConfig)

SYNTH_LABEL_SET_RE = re.compile(r"^[A-Za-z0-9_-]+$")

DEFAULT_GROUP_SIZE = {4: 32, 2: 8, 1: 2}
# Curriculum start values (--<task>-*-start). None = the end value (--<task>-*): the rigid
# scale/shear nuisance does not ramp by default.
CURRICULUM_START_DEFAULTS = {
    "rigid": {"rotation_deg": 15.0, "translation_mm": 5.0, "log_scale": None, "shear": None},
    "affine": {"rotation_deg": 15.0, "translation_mm": 5.0, "log_scale": math.log(1.03), "shear": 0.01},
}
RANGE_KEYS = ("rotation_deg", "translation_mm", "log_scale", "shear")
TRAIN_TASKS = ("rigid", "affine")
LINEAR_TASKS = TRAIN_TASKS
DEFORM_TASK = "deform"
# Combined best-checkpoint key (same value as runtime.run.MEAN_PAIR_METRIC; args stays TF-free).
MEAN_PAIR_METRIC = "val/mean_pair_rms_mm"
# Deformable best-checkpoint key (same value as runtime.run.DEFORM_BEST_METRIC).
DEFORM_BEST_METRIC = "val_deform/pair_dice_loss"
ALL_TASKS = ("rigid", "affine", "deform")
# Frozen-stage integration grids (same values as models.cascade.INTEGRATION_GRIDS; args stays TF-free).
FROZEN_INTEGRATION_GRIDS = ("native", "current")
# --train-parts values (learned-template design 6.2; runtime.run.Trainer imports this tuple).
TRAIN_PARTS = ("all", "deform", "template_head")
# V3 group-size bounds at level 1 (learned-template design K8 / 8.2): unchunked deform forward
# N <= 9 (d1 concat [N, V, 32] < 2^31), chunked forward N <= 19 (stem [N, V, 16]), chunk <= 9.
TEMPLATE_UNCHUNKED_MAX_N = 9
TEMPLATE_CHUNKED_MAX_N = 19
_MC = ModelConfig()


def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("yes", "true", "t", "y", "1", "on"):
        return True
    if s in ("no", "false", "f", "n", "0", "off"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected, got {!r}".format(v))


def int_list(v):
    if isinstance(v, (list, tuple)):
        return tuple(int(x) for x in v)
    return tuple(int(x) for x in str(v).split(",") if x.strip())


def parse_task_ratio(text):
    """'rigid:1,affine:1,deform:2' -> OrderedDict(task -> weight > 0)."""
    out = collections.OrderedDict()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        name, _, w = part.partition(":")
        name = name.strip()
        if name not in ALL_TASKS:
            raise ValueError("unknown task {!r} in task ratio {!r} (tasks: {})".format(name, text, ALL_TASKS))
        weight = float(w) if w.strip() else 1.0
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("task weight must be finite and >= 0, got {!r}".format(part))
        if weight > 0:
            out[name] = out.get(name, 0.0) + weight
    if not out:
        raise ValueError("task ratio {!r} has no task with a positive weight".format(text))
    return out


def parse_task_start_steps(text, ratio):
    """--task-start-step 'deform:3000' -> {task: start step} (only listed tasks; None / '' -> {}).

    retrain-prereqs design 5.2: every task must be in `ratio` (the parsed --task-ratio), steps are
    integers >= 0, no duplicates (ValueError naming the problem). The checks against --steps and
    "one task starts at 0" need the final step count and are done in `parse_args`.
    """
    out = collections.OrderedDict()
    if text is None:
        return out
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, v = part.partition(":")
        name = name.strip()
        if name not in ALL_TASKS:
            raise ValueError("unknown task {!r} in --task-start-step {!r} (tasks: {})".format(name, text, ALL_TASKS))
        if name not in ratio:
            raise ValueError("--task-start-step: task {!r} is not in --task-ratio ({})".format(
                name, ",".join(ratio)))
        if not sep or not v.strip():
            raise ValueError("--task-start-step needs task:step, got {!r}".format(part))
        try:
            step = int(v.strip())
        except ValueError:
            raise ValueError("--task-start-step: step must be an integer >= 0, got {!r}".format(part))
        if step < 0:
            raise ValueError("--task-start-step: step must be an integer >= 0, got {!r}".format(part))
        if name in out:
            raise ValueError("--task-start-step: duplicate task {!r} in {!r}".format(name, text))
        out[name] = step
    return out


def parse_task_loss_weights(text):
    """'rigid:1,affine:1,deform:4' -> {task: weight} (finite, > 0) for every task in ALL_TASKS;
    tasks not named get 1.0. None or '' -> all 1.0."""
    out = {t: 1.0 for t in ALL_TASKS}
    if text is None:
        return out
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, w = part.partition(":")
        name = name.strip()
        if name not in ALL_TASKS:
            raise ValueError("unknown task {!r} in task loss weights {!r} (tasks: {})".format(name, text, ALL_TASKS))
        if not sep or not w.strip():
            raise ValueError("task loss weight needs task:weight, got {!r}".format(part))
        weight = float(w)
        if not (math.isfinite(weight) and weight > 0):
            raise ValueError("task loss weight must be finite and > 0, got {!r}".format(part))
        out[name] = weight
    return out


def resolve_frozen_integration_grid(requested, source_level=None, source_cascade=None, saved_cascade=None):
    """The chain rule of --frozen-integration-grid (fine-grid-integration plan D4) -> 'native' |
    'current'. TF-free; ValueError naming both values on a conflict (main.py adds the path).

    * resume (`saved_cascade` = the run's saved config.json ``cascade`` record, not None): the
      saved ``frozen_integration_grid`` (missing = 'native'); `requested` None inherits it, a
      different explicit value is an error;
    * fresh level-1 run (`source_level` 2): the level-2 source's value =
      ``source_cascade.get('frozen_integration_grid', 'native')`` (`source_cascade` = its
      ``cascade`` record); None inherits it, a different explicit value is an error;
    * fresh level-2 run (`source_level` 4) or anything else: `requested`, or 'native'."""
    if requested is not None and requested not in FROZEN_INTEGRATION_GRIDS:
        raise ValueError("--frozen-integration-grid must be one of %s, got %r"
                         % (FROZEN_INTEGRATION_GRIDS, requested))
    if saved_cascade is not None:
        saved = saved_cascade.get("frozen_integration_grid", "native")
        if requested is not None and requested != saved:
            raise ValueError("--frozen-integration-grid %s differs from the run's saved "
                             "cascade.frozen_integration_grid %s; resume without the flag (or with "
                             "%s) or start a new --run-name" % (requested, saved, saved))
        return saved
    if source_level == 2:
        src = (source_cascade or {}).get("frozen_integration_grid", "native")
        if requested is not None and requested != src:
            raise ValueError("--frozen-integration-grid %s: the frozen level-2 stage was trained with "
                             "--frozen-integration-grid %s (its config.json "
                             "cascade.frozen_integration_grid); a level-1 run must use the same grid "
                             "(omit the flag to inherit it)" % (requested, src))
        return src
    return requested or "native"


def parse_skip_spec(text, flag, levels):
    """Per-stage cascade skip spec (retrain-prereqs design 4.2): '4:0,2:0.15' -> {level: p}.

    Comma list of ``level:prob``; every level an int in `levels` (the run's frozen stage levels),
    p finite in [0, 1), no duplicate level; '' -> {} (unlisted levels = 0). Errors raise
    ValueError naming `flag` and the bad entry."""
    out = {}
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        lv, sep, pv = part.partition(":")
        try:
            if not sep:
                raise ValueError
            level = int(lv.strip())
            prob = float(pv.strip())
        except ValueError:
            raise ValueError("%s: malformed entry %r (expected level:prob)" % (flag, part))
        if level not in levels:
            raise ValueError("%s: level %d in %r is not a frozen stage of this run (frozen levels %s)"
                             % (flag, level, part, list(levels)))
        if not (math.isfinite(prob) and 0.0 <= prob < 1.0):
            raise ValueError("%s: probability in %r must be finite and in [0, 1)" % (flag, part))
        if level in out:
            raise ValueError("%s: duplicate level %d in %r" % (flag, level, part))
        out[level] = prob
    return out


def linear_tasks(tasks):
    """The linear tasks (rigid / affine) of `tasks` (a ratio dict, a list or parsed args), in order."""
    if hasattr(tasks, "task_ratio_parsed"):
        tasks = tasks.task_ratio_parsed
    return [t for t in tasks if t in LINEAR_TASKS]


def default_best_metric(tasks):
    """Default best-checkpoint key (same rule as runtime.run.resolve_best_metric): over the linear
    tasks, `MEAN_PAIR_METRIC` with more than one, else ``val_<task>/pair_rms_mm``; a deform-only
    ratio uses `DEFORM_BEST_METRIC`."""
    lin = linear_tasks(tasks)
    if not lin:
        return DEFORM_BEST_METRIC
    return MEAN_PAIR_METRIC if len(lin) > 1 else "val_%s/pair_rms_mm" % lin[0]


def build_parser():
    p = argparse.ArgumentParser(description="Groupwise registration training (rigid / affine / deform, one level)")
    a = p.add_argument
    g = p.add_argument_group("data and run")
    g.add_argument("--data", default=None, help="npy export root (holds export_manifest.csv and template/), "
                   "e.g. .../GroupwiseReg/data/npy_v2. Required unless --overfit-one-group --overfit-synthetic")
    g.add_argument("--results", default="./results", help="results root; the run goes to <results>/<run-name>")
    g.add_argument("--run-name", default=None, help="default: l<level>_<ratio>_<YYYYmmdd-HHMMSS>")
    g.add_argument("--resume", type=str2bool, default=True, help="restore the last checkpoint of the run if one exists")
    g.add_argument("--level", type=int, default=4, choices=list(P.LEVELS))
    g.add_argument("--group-size", type=int, default=None, help="N per group (default 32 / 8 / 2 for level 4 / 2 / 1)")
    g.add_argument("--steps", type=int, default=50000, help="total training steps")
    g.add_argument("--val-every", type=int, default=250, help="validate every K steps (0 = never)")
    g.add_argument("--val-groups", type=int, default=None, help="validation groups (default: ceil(n_val / Nv))")
    g.add_argument("--val-group-size", type=int, default=None, help="validation group size (default min(N, n_val))")
    g.add_argument("--val-seed", type=int, default=1234)
    g.add_argument("--log-every", type=int, default=50)
    g.add_argument("--ckpt-every", type=int, default=None, help="save 'last' every K steps (default --val-every)")
    g.add_argument("--val-png", type=str2bool, default=True,
                   help="write <run>/val_png/<task>_step<step>.png at every validation and at the final step")
    g.add_argument("--val-png-k", type=int, default=8, help="images per PNG (all if the group is smaller)")
    g.add_argument("--val-png-group", type=int, default=0, help="validation group index of the PNGs")
    g.add_argument("--val-png-gt-row", type=str2bool, default=True, help="third row: ground-truth alignment")
    g.add_argument("--val-png-mean-col", type=str2bool, default=True, help="last column: mean over the K images")
    g.add_argument("--best-metric", default=None,
                   help="validation key for the 'best' checkpoint (lower is better). 'mean_pair_rms_mm' "
                   "(logged as val/mean_pair_rms_mm) = mean of val_<task>/pair_rms_mm over the trained "
                   "linear tasks. Default: mean_pair_rms_mm when more than one linear task is "
                   "trained, else val_<task>/pair_rms_mm of the linear task; deform-only: "
                   "val_deform/pair_dice_loss. Deform + linear runs also keep ckpt/best_deform "
                   "on val_deform/pair_dice_loss")
    g = p.add_argument_group("optimizer and schedule")
    g.add_argument("--optimizer", default="adam", choices=["sgdw", "sgd", "adam", "adamw"],
                   help="default adam: every real level-4 SGDW run (lr 3e-3, momentum 0.99; clipped or "
                   "unclipped with --loss-scale-mm2 100; ReLU or LeakyReLU) collapsed to the identity "
                   "fixed point, while Adam 3e-4 + LeakyReLU 0.01 learned (milestone-4 report)")
    g.add_argument("--lr", type=float, default=3e-4,
                   help="peak LR (default 3e-4 for Adam; SGDW used 3e-3)")
    g.add_argument("--momentum", type=float, default=0.99)
    g.add_argument("--dampening", type=float, default=0.0)
    g.add_argument("--nesterov", type=str2bool, default=True)
    g.add_argument("--decoupled", type=str2bool, default=False, help="decoupled weight decay (SGDW)")
    g.add_argument("--weight-decay", type=float, default=3e-5,
                   help="used by sgdw and adamw only; adam ignores it (retrain-prereqs design 2)")
    g.add_argument("--exclude-from-weight-decay", type=str2bool, default=True, help="no decay on gamma/beta/bias")
    g.add_argument("--clipnorm", type=float, default=12.0, help="global_clipnorm (<= 0 disables)")
    g.add_argument("--schedule", default="cosine", choices=["cosine", "poly", "cycle", "constant"])
    g.add_argument("--warmup-steps", type=int, default=1000)
    g.add_argument("--min-lr-factor", type=float, default=1e-3)
    g.add_argument("--power", type=float, default=0.9)
    g.add_argument("--cycle-steps", type=int, default=None, help="first cycle length (default (steps - warmup) / 4)")
    g.add_argument("--amp", type=str2bool, default=False, help="mixed_float16 policy + loss scaling")
    g.add_argument("--xla", type=str2bool, default=False, help="tf.config.optimizer.set_jit(True)")
    g.add_argument("--gpu-memory-limit-mb", type=int, default=0,
                   help="cap TF's GPU memory (logical device limit) instead of memory growth; 0 = off. "
                   "Needed on 8 GB WSL GPUs, where growing into the last GB pages GPU memory to host RAM")
    g = p.add_argument_group("tasks and losses")
    g.add_argument("--task-ratio", default="rigid:1", help="e.g. 'rigid:1,affine:1' or 'rigid:1,affine:1,deform:2'")
    g.add_argument("--task-start-step", default=None, metavar="SPEC",
                   help="delayed task start (retrain-prereqs design 5): comma list 'task:step', e.g. "
                   "'deform:3000'; tasks must be in --task-ratio, steps integers >= 0 and < --steps; "
                   "tasks not listed start at 0 and at least one task must start at 0. Before its "
                   "start a task is never drawn (the others share the ratio). Default: all at 0")
    g.add_argument("--task-start-ramp-steps", type=int, default=0, metavar="W",
                   help="linear LR ramp on a delayed task's steps s in [start, start + W): lr x "
                   "(s - start + 1) / W (tasks starting at 0 never get it). 0 = no ramp (default); "
                   "> 0 needs a --task-start-step entry > 0")
    g.add_argument("--lambda-pair", type=float, default=1.0)
    g.add_argument("--loss-scale-mm2", type=float, default=1.0,
                   help="divide the training objective (center + lambda_pair * pair, mm^2) by this "
                   "(> 0). 1 = unscaled. E.g. 100 makes the objective O(1-20) at init, so the "
                   "gradients are not permanently clipped by --clipnorm. Logged losses and RMS "
                   "stay in unscaled mm^2 / mm")
    g.add_argument("--task-loss-weights", default=None,
                   help="per-task objective multipliers, e.g. 'deform:4' or 'rigid:1,affine:1,deform:2' "
                   "(finite, > 0; tasks not named = 1; default all 1 = unchanged). Applied after "
                   "--loss-scale-mm2 (linear: objective = w * loss / loss_scale_mm2; deform: w * "
                   "loss). Balances the tasks' gradients on the shared encoder through the one Adam "
                   "(train_<task>/diag_enc_grad_norm_{raw,eff}). Logged losses stay unweighted")
    g.add_argument("--task-grad-norm", type=float, default=0.0,
                   help="per-task gradient normalisation target: each step's (unweighted) gradient "
                   "is rescaled to this global norm before the optimizer, then multiplied by its "
                   "--task-loss-weights weight (so weights become ratios of applied norms; the "
                   "weight is then not in the objective and train_<task>/grad_norm is the "
                   "unweighted raw norm); 0 = off (default, bit-identical); steps whose raw norm "
                   "is below --task-grad-norm-min are not rescaled. With target <= --clipnorm the "
                   "global clip is a no-op")
    g.add_argument("--task-grad-norm-min", type=float, default=1e-3,
                   help="raw global norm below which a step is left unscaled (scale 1); >= 0. "
                   "Default 1e-3 = the collapse detector's zero-gradient threshold")
    g.add_argument("--p-pair", type=float, default=0.1)
    g.add_argument("--min-pairs", choices=["1", "n"], default="1",
                   help="minimum sampled ordered pairs per training step for the pairwise losses "
                   "(linear --p-pair and deform --p-pdice, incl. pair LNCC): 1 = today; n = the group "
                   "size N (k = min(max(N, round(p N (N-1))), N (N-1)); k == N samples a random "
                   "N-cycle so every image is once source and once target). Validation pairs are "
                   "unaffected")
    g.add_argument("--max-pairs", type=int, default=0,
                   help="cap on the sampled training pairs per step (linear pairwise loss and deform "
                   "pairwise Dice/LNCC), applied after --min-pairs (k = min(K, max(floor, "
                   "round(p N (N-1))))), so a K below the min-pairs floor wins; 0 = no cap "
                   "(default). Validation pairs (--val-deform-max-pairs) are unaffected")
    g.add_argument("--flip-prob", type=float, default=0.5, help="per-axis group flip probability")
    g.add_argument("--target-iters", type=int, default=10)
    g = p.add_argument_group("deformable task (milestone 6; 'deform' in --task-ratio)")
    g.add_argument("--lambda-pdice", type=float, default=1.0, help="weight of the pairwise soft Dice loss")
    g.add_argument("--p-pdice", type=float, default=0.1,
                   help="fraction of the ordered pairs of a group in the pairwise Dice loss (>= 1 pair)")
    g.add_argument("--lambda-dice-template", type=float, default=1.0,
                   help="weight of the template soft Dice loss (0 with --lambda-pdice 0: LNCC-only ablation)")
    g.add_argument("--lambda-ncc-template", type=float, default=0.0,
                   help="weight of 1 - LNCC of each warped image vs the leave-one-out intensity template "
                   "(design 6.2 v3.9; 0 = off)")
    g.add_argument("--lambda-ncc-pair", type=float, default=0.0,
                   help="weight of 1 - LNCC on the pairwise-Dice pairs (0 = off)")
    g.add_argument("--ncc-window", type=int, default=None,
                   help="LNCC box window in level voxels (odd, >= 3; default per level: %s)"
                   % ", ".join("%d at level %d" % (P.NCC_WINDOW_DEFAULT[lv], lv) for lv in P.LEVELS))
    g.add_argument("--lambda-smooth", type=float, default=0.5, help="weight of the displacement smoothness loss")
    g.add_argument("--smooth-order", type=int, default=1, choices=[1, 2],
                   help="1: mean squared forward differences of u; 2: bending energy")
    g.add_argument("--integration-steps", type=int, default=_MC.integration_steps,
                   help="scaling-and-squaring steps of the SVF integration (ModelConfig)")
    g.add_argument("--decoder-widths", type=int_list, default=None,
                   help="deform decoder widths D5..D1 (5 values; default half the matching encoder widths, "
                   "128,96,64,32,16 with the default --filters). D1 = the full-resolution stage, D2 = half "
                   "resolution at level 1; the SVF norm-act follows D1 (no width of its own). Do not pass "
                   "the explicit default list to a cascade from a run that used the default: config.json "
                   "stores None, which is not equal to the explicit list (see models/width_presets.py)")
    g.add_argument("--deform-decoder", default="auto", choices=["auto", "true", "false"],
                   help="build the deform decoder: auto = iff 'deform' is in --task-ratio; true also "
                   "for linear runs that will warm-start a deform run")
    g.add_argument("--deform-residual-affine", type=str2bool, default=False,
                   help="small random residual affine in the deformable pipeline (images linear, "
                   "labels nearest, same matrix)")
    g.add_argument("--deform-group-size", type=int, default=None, help="deform group size (default --group-size)")
    g.add_argument("--gradient-checkpointing", default="none",
                   choices=["none", "integrator", "decoder", "both", "full"],
                   help="tf.recompute_grad around the SVF integrator and/or the deform decoder (memory). "
                   "'full' (milestone 9): encoder, deform decoder and the two integrator blocks "
                   "exp(v) / exp(-v), with the BN moving statistics updated exactly once per step "
                   "(decoder / both update the decoder's statistics twice); deform task only")
    g.add_argument("--lean-sampler", type=str2bool, default=False,
                   help="memory knob (milestone 9): custom-gradient trilinear sampler that keeps no "
                   "corner tensors under the tape (same forward values); deform task only")
    g.add_argument("--lean-losses", type=str2bool, default=False,
                   help="memory knob (milestone 9): Dice without materialised slices / broadcast and "
                   "LNCC under tf.recompute_grad; deform task only")
    g.add_argument("--pair-recompute", type=str2bool, default=False,
                   help="memory knob (tf-intensity-aug addendum): each sampled deform pair's warp, "
                   "pairwise soft Dice and pairwise LNCC under tf.recompute_grad, one pair alive at a "
                   "time in forward and backward (same values and gradients); deform task only. "
                   "Level-1 option only: it unrolls one serialized block per pair, and at level 4 "
                   "with N 48 (226 pairs) graph construction ran ~2 h (cluster job 10519650)")
    g.add_argument("--deform-warmup-step", type=str2bool, default=False,
                   help="memory knob (ablation-oom-fixes): before training (after resume / BN "
                   "recalibration, also on every resume) run ONE deform train step on the next "
                   "deform batch and discard it completely (weights, BN statistics, optimizer, "
                   "loss scale, step, RNGs restored; the batch is replayed to the first real deform "
                   "step), so the GPU allocator is laid out for the deform step first. For runs "
                   "whose deform task starts after a linear-only phase (from-scratch level 1 OOMed "
                   "at its first deform step after a validation pass). Needs 'deform' in --task-ratio")
    g.add_argument("--split-group-conv", type=str2bool, default=False,
                   help="memory knob (milestone 9): group blocks compute conv(x) + conv(group mean) "
                   "instead of conv(concat(x, mean)); same variables and checkpoints")
    g.add_argument("--fp16-act-clip", type=float, default=0.0,
                   help="float16 overflow mitigation a1 (nonfinite-fixes; 0 = off): clip the float16 "
                   "outputs of the group conv blocks (both split-conv terms and their sum) and the "
                   "BatchNorm layers to [-C, C], C in (0, 32000] (two clipped terms stay < 65504). "
                   "Needs --amp true. Clipped voxels get zero gradient (symptom treatment; the m9 "
                   "level-1 deform NaN was an fp16 overflow, .agents/tasks/m9-level1-nan/report.md)")
    g.add_argument("--fp16-act-clip-scope", default="deform_decoder", choices=["deform_decoder", "all"],
                   help="where --fp16-act-clip acts: deform_decoder (default: d5..d1, svf_norm_act and "
                   "their BN; needs 'deform' in --task-ratio; linear tasks unchanged) or all (also "
                   "the encoder and linear decoder, so the linear tasks change too)")
    g.add_argument("--deform-decoder-dtype", default="policy",
                   choices=["policy", "float16", "float32", "float32_fine"],
                   help="float16 overflow mitigation a2: compute dtype of the deform decoder. policy "
                   "(default) = the global policy; float32 runs the decoder in float32 under --amp "
                   "(fp16 skips cast up; same variables and checkpoints; ~2x decoder activation "
                   "memory); float32_fine = only the full- and half-resolution decoder stages d2, d1 "
                   "(+ upsamples) and the SVF norm/head in float32, d5..d3 stay float16. Frozen "
                   "cascade stages are always float32. float16 / float32 / float32_fine need --amp "
                   "true; float32 / float32_fine need 'deform' in --task-ratio")
    g.add_argument("--bn-epsilon-override", type=float, default=0.0,
                   help="float16 overflow mitigation a3 (0 = off): epsilon of every BatchNorm of the "
                   "trainable model (not LayerNorm / InstanceNorm, not frozen cascade stages, not a "
                   "ModelConfig field). Bounds the frozen-BN gain 1/sqrt(var + eps) when a "
                   "recalibrated variance is ~0. Pass it again on resume")
    g.add_argument("--overfit-dice-threshold", type=float, default=0.9,
                   help="overfit stop for deform: window mean soft template Dice >= this ...")
    g.add_argument("--overfit-fold-max", type=float, default=0.001,
                   help="... and window mean folding fraction (J <= 0) < this")
    g.add_argument("--val-deform-max-pairs", type=int, default=64,
                   help="deform validation: all ordered pairs of a group if at most this many, else a "
                   "fixed seeded subset of this size")
    g.add_argument("--val-pair-chunk", type=int, default=16,
                   help="deform validation: pairs evaluated per chunk (>= 1; default 16 = the "
                   "milestone-6 value). Smaller values lower the validation memory peak (level-2 "
                   "fallback, design §11) without changing the metrics")
    g.add_argument("--val-image-chunk", type=int, default=0,
                   help="deform validation: > 0 computes the metrics (warped one-hot / images, LNCC, "
                   "Jacobian, inverse consistency) this many images at a time, the one-hot built per "
                   "chunk (level-1 validation memory; same metrics up to float summation order); "
                   "0 = unchunked (default)")
    g = p.add_argument_group("augmentation (half-widths of uniform ranges)")
    for task in TRAIN_TASKS:
        d = P.DEFAULT_LINEAR_RANGES[task]
        g.add_argument("--%s-rotation-deg" % task, type=float, default=d["rotation_deg"],
                       help="(with --curriculum: the end value, likewise the other range flags)")
        g.add_argument("--%s-translation-mm" % task, type=float, default=d["translation_mm"])
        g.add_argument("--%s-log-scale" % task, type=float, default=d["log_scale"])
        g.add_argument("--%s-shear" % task, type=float, default=d["shear"])
    g.add_argument("--intensity-aug", type=str2bool, default=True)
    g.add_argument("--intensity-aug-device", choices=list(P.INTENSITY_AUG_DEVICES), default="dali",
                   help="where the intensity augmentation runs: 'dali' (in the DALI pipelines, "
                   "default) or 'tf' (DALI without it, the same chain in the TF post-process; "
                   "frees ~9.5 GB of DALI device memory at level 1). Not with --overfit-one-group")
    g.add_argument("--lowres-method", choices=list(P.LOWRES_METHODS), default="nn",
                   help="simulated low-res of the intensity augmentation (retrain-prereqs design "
                   "section 3): 'nn' (NN down + linear up, default, as DALI) or 'tent' "
                   "(triangle-filtered down + linear up, shift-free; needs --intensity-aug-device tf)")
    g.add_argument("--synth-prob", type=float, default=0.0,
                   help="synthetic contrast (synth-contrast design 5.4): probability in [0, 1] that "
                   "a training group is fully synthetic (one SynthMorph-style contrast per group, "
                   "rendered from the --synth-label-set labels); 0 = off (default, no op added). "
                   "> 0 needs --intensity-aug-device tf or --intensity-aug false, not with "
                   "--overfit-one-group or --shuffle-mode buffer")
    g.add_argument("--synth-jitter", type=float, default=0.08,
                   help="synthetic contrast (design 5.4): per-image, per-label relative jitter of "
                   "the group's label means / stds, in [0, 0.5]")
    g.add_argument("--synth-device", choices=list(P.SYNTH_DEVICES), default="gpu",
                   help="synthetic contrast (design 5.4 / 6.4): where the synthesis runs ('gpu' "
                   "default; 'cpu' = memory fallback, same values)")
    g.add_argument("--synth-label-set", default=P.SYNTH_LABEL_SET_DEFAULT,
                   help="synthetic contrast (design 5.4 / 3.1): label set of the manifest read as "
                   "the fine labels (labels_<set>_<k>.npy), name matching ^[A-Za-z0-9_-]+$")
    g.add_argument("--synth-hier-dev-cortex", type=float, default=0.25,
                   help="synthetic contrast (design 5.4, orchestrator OD1): half-width of the "
                   "per-parcel mean deviation of the cortical fine labels (other labels 0.1), "
                   "in [0, 0.5]")
    g = p.add_argument_group("curriculum and global transform (design 3.2 v3.5; both default off)")
    g.add_argument("--curriculum", type=str2bool, default=False,
                   help="linear ramp of the per-image ranges from the --<task>-*-start values to "
                   "the --<task>-* values (the end values) over --curriculum-ramp-steps steps")
    g.add_argument("--curriculum-ramp-steps", type=int, default=2000)
    for task in TRAIN_TASKS:
        d = CURRICULUM_START_DEFAULTS[task]
        g.add_argument("--%s-rotation-deg-start" % task, type=float, default=d["rotation_deg"])
        g.add_argument("--%s-translation-mm-start" % task, type=float, default=d["translation_mm"])
        g.add_argument("--%s-log-scale-start" % task, type=float, default=d["log_scale"],
                       help=None if d["log_scale"] is not None else "default: --%s-log-scale" % task)
        g.add_argument("--%s-shear-start" % task, type=float, default=d["shear"],
                       help=None if d["shear"] is not None else "default: --%s-shear" % task)
    g.add_argument("--global-transform", type=str2bool, default=False,
                   help="one shared random rigid G per group (all images of a batch), composed "
                   "last: T_i = G Rt_i S_i; the network undoes G and Rt_i. Adds val_<task>_g sets")
    g.add_argument("--global-rot-max-deg", type=float, default=45.0,
                   help="G angle U(-max, max) about an axis uniform on the sphere")
    g.add_argument("--global-trans-max-mm", type=float, default=10.0, help="G translation U(-max, max) mm per axis")
    g.add_argument("--global-resample-every", type=int, default=5, help="draw a new G every K steps")
    g.add_argument("--global-start-step", type=int, default=0,
                   help="G warm-up: G = identity (ranges 0) before this step. On real data, G from "
                   "step 0 collapsed a level-4 rigid run to the identity fixed point (milestone 5); "
                   "enable G after the per-image task is learned")
    g.add_argument("--global-ramp-steps", type=int, default=0,
                   help="then ramp the G ranges linearly from 0 to --global-rot-max-deg / "
                   "--global-trans-max-mm over this many steps (0 = full ranges at once)")
    g.add_argument("--init-weights", default=None,
                   help="warm start: load ONLY the model weights from another run (a checkpoint "
                   "prefix, or a run's ckpt/best or ckpt/last directory = its latest checkpoint). "
                   "Same ModelConfig required (checked against the source run's config.json if "
                   "present), except the deform-decoder fields (deform_decoder, decoder_widths, "
                   "integration_steps): then only the encoder + linear heads are restored and the "
                   "deform decoder stays freshly initialised (e.g. a linear-only run into a "
                   "three-task run). Fresh optimizer, step 0; not allowed when this run dir "
                   "already has a checkpoint and --resume is on. A level-4 source into a --level 2 "
                   "run copies the weights across levels (no-cascade baseline)")
    g = p.add_argument_group("level cascade (milestone 8; all off by default)")
    g.add_argument("--cascade-from", default=None,
                   help="train --level 2 as the second stage of a cascade: a FROZEN level-4 model "
                   "restored from this level-4 run's checkpoint (prefix, or a ckpt/best or ckpt/last "
                   "directory) runs on the 2x2x2-pooled group, pre-warps the level-2 images, and the "
                   "trainable level-2 model (a verbatim copy of the same weights) predicts a "
                   "residual composed with the frozen estimate. Needs --level 2, the identical "
                   "model flags of the source run and --deform-residual-affine false; excludes "
                   "--init-weights. On a resume the path is not read (the frozen weights come "
                   "from the run's checkpoint). --level 1 (milestone 9): the path is a level-2 "
                   "CASCADE run's checkpoint; its level-2 model and its stored frozen level-4 "
                   "stage form a frozen 4 -> 2 chain in front of the trainable level-1 model "
                   "(a verbatim copy of the level-2 weights)")
    g.add_argument("--level1-init", default=None, metavar="PATH",
                   help="level-1 fine-tune (learned-template design 6.1): after the --cascade-from "
                   "level-2 chain is built and copied, restore the level-1 model strictly from this "
                   "finished LEVEL-1 run's checkpoint (prefix, or a ckpt/last / ckpt/best directory); "
                   "its recorded frozen-stage fingerprints must match the chain, its BN freeze is "
                   "inherited. Fresh optimizer, step 0. Needs --level 1, --cascade-from and "
                   "--bn-recal-batches 0; not read on a resume. Default: off")
    g.add_argument("--train-parts", default="all", choices=list(TRAIN_PARTS),
                   help="variables the deform step trains (learned-template design 6.2): 'all' "
                   "(default, every trainable variable, today); 'deform' = the deform decoder only "
                   "(encoder, linear decoder and BN statistics stay bitwise unchanged); "
                   "'template_head' = the template head only. Non-'all' needs --level 1, "
                   "--cascade-from, --level1-init and a deform-only --task-ratio")
    g.add_argument("--cascade-skip-prob", type=float, default=0.0,
                   help="level skipping: probability per step (= per group) that the frozen stage "
                   "is skipped (A_prev = I, U = 0) in training; at level 1 the LAST frozen stage "
                   "(level 2) is skipped (A_prev = A4, U = U4 of the level-4 stage); in [0, 1), > 0 "
                   "needs --cascade-from; 0 = off (default, no skip ops built). Validation never skips")
    g.add_argument("--cascade-skip-linear", default=None, metavar="SPEC",
                   help="per-stage skip of the frozen stages for the LINEAR tasks (rigid and affine "
                   "share it; retrain-prereqs design 4): comma list level:prob over the run's frozen "
                   "levels (--level 2: 4; --level 1: 4, 2), e.g. '4:0,2:0.15'; p in [0, 1), unlisted "
                   "levels 0. A skipped stage contributes the identity and later stages still run; "
                   "independent draws per stage, task and step; validation never skips. Needs "
                   "--cascade-from; excludes --cascade-skip-prob > 0. Default: off")
    g.add_argument("--cascade-skip-deform", default=None, metavar="SPEC",
                   help="per-stage skip of the frozen stages for the deform task (same format and "
                   "rules as --cascade-skip-linear), e.g. '4:0.15,2:0.15'. Default: off")
    g.add_argument("--frozen-integration-grid", default=None, choices=list(FROZEN_INTEGRATION_GRIDS),
                   help="grid the frozen stages' SVFs are integrated on (fine-grid-integration): "
                   "'native' = each on its own level's grid, fields upsampled (today's behaviour); "
                   "'current' = upsampled to the grid of the level being trained and integrated + "
                   "composed there. 'current' needs --cascade-from. Default (unset) = inherit: a "
                   "fresh level-2 run uses 'native'; a fresh level-1 run uses the value its level-2 "
                   "source was trained with (an explicit different value is an error: the frozen "
                   "level-2 stage would see inputs it never saw); a resume keeps the saved value "
                   "(an explicit different value is an error). config.json records the resolved "
                   "value (args and cascade.frozen_integration_grid)")
    g.add_argument("--bn-recal-batches", type=int, default=0,
                   help="BN recalibration of the trainable level-2 (or level-1) stage at the start of a fresh "
                   "cascade run: this many forward-only training batches (split over the tasks "
                   "by --task-ratio, >= one per task), exact average of the batch statistics; "
                   "0 = off (default). > 0 needs --cascade-from and --norm batch; never repeated "
                   "on a resume")
    g.add_argument("--bn-recal-freeze", type=str2bool, default=True,
                   help="freeze the BN statistics after the recalibration (ignored when "
                   "--bn-recal-batches is 0)")
    g.add_argument("--bn-recal-validate", type=str2bool, default=True,
                   help="run the bnrecal_pre / bnrecal_post validation passes around the BN "
                   "recalibration (default true); false skips them (the recalibration still runs, "
                   "no bn gap metrics are logged)")
    g = p.add_argument_group("learned template (learned-template design 4 / 5 / 11; all off by default)")
    g.add_argument("--template-head", default="none", choices=list(TEMPLATE_HEADS),
                   help="template head: 'none' (default; with --lambda-fwd-ncc > 0 the forward template "
                   "is the Jacobian-weighted A_J, arm V1) or 'h1' (A_J + Delta from the H1 head, "
                   "V2 / V3; needs --lambda-fwd-ncc > 0)")
    g.add_argument("--template-head-channels", type=int, default=16,
                   help="H1 hidden channels, 8-16 (default 16 = 16,033 parameters)")
    g.add_argument("--template-head-dtype", default="float32", choices=list(TEMPLATE_HEAD_DTYPES),
                   help="H1 hidden-layer dtype: float32 (default) or float16 (memory fallback, "
                   "mixed_float16 hidden convs, float32 output conv; needs --amp true)")
    g.add_argument("--lambda-fwd-ncc", type=float, default=0.0,
                   help="weight of the forward template loss mean_i (1 - LNCC(T o psi_i, I_i)) in the "
                   "level-1 deform step (0 = off; > 0 needs --level 1, --cascade-from, 'deform' in "
                   "--task-ratio and --train-parts deform or template_head)")
    g.add_argument("--lambda-fwd-dice", type=float, default=0.0,
                   help="weight of the optional forward soft Dice of the Jacobian-weighted label "
                   "template (0 = off; not with --train-parts template_head)")
    g.add_argument("--lambda-template-anchor", type=float, default=0.1,
                   help="weight of the head anchor mean (Delta / s)^2 over the support (used only "
                   "with a head; default 0.1)")
    g.add_argument("--template-fwd-mode", default="loo", choices=list(TEMPLATE_FWD_MODES),
                   help="forward template of subject i in training: 'loo' (default, from the other "
                   "members; needs --deform-group-size >= 3) or 'inclusive' (whole group, >= 2)")
    g.add_argument("--template-jacobian-grad", type=str2bool, default=True,
                   help="gradient through the Jacobian weights of A_J (default true); false = "
                   "stop-gradient on the weights (memory fallback)")
    g.add_argument("--template-reg-chunk", type=int, default=0,
                   help="V3 only (--train-parts template_head): images per chunk of the chunked "
                   "full-resolution eval forward (0 = unchunked, default; <= 9; required above "
                   "--deform-group-size 9, which allows N <= 19)")
    g = p.add_argument_group("DALI")
    g.add_argument("--num-threads", type=int, default=4)
    g.add_argument("--prefetch", type=int, default=1)
    g.add_argument("--shuffle-mode", default="epoch", choices=["epoch", "buffer"])
    g = p.add_argument_group("model (models.config.ModelConfig)")
    g.add_argument("--group-config", default=_MC.group_config, choices=list(GROUP_CONFIGS),
                   help="where the group blocks are: A everywhere (stem/encoder + both decoders), "
                   "B both decoders only, E stem/encoder only, none nowhere (group coupling only "
                   "via centering, losses and train-mode BN); default A")
    g.add_argument("--block", default=_MC.block, choices=["single", "residual"])
    g.add_argument("--norm", default=_MC.norm, choices=["batch", "instance", "none"])
    g.add_argument("--dense-norm", default=_MC.dense_norm, choices=["layer", "batch", "none"],
                   help="norm of the dense blocks and the pre-head norm-act (default layer). 'batch' "
                   "is ablation-only: over one group it is group-relative in training mode and "
                   "breaks eval mode (milestone-4 report)")
    g.add_argument("--head-activation", default=_MC.head_activation, choices=["relu", "none"],
                   help="activation of the pre-head norm-act: 'relu' (default, follows "
                   "--negative-slope) or 'none' (norm only)")
    g.add_argument("--filters", type=int_list, default=_MC.filters,
                   help="encoder widths, 6 values: stem, L2..L6 (default 32,64,128,192,256,384); the stem "
                   "width is the full-resolution encoder stage. Named width presets (flag lines): "
                   "models/width_presets.py")
    g.add_argument("--reductions", type=int_list, default=_MC.reductions)
    g.add_argument("--dense", type=int_list, default=_MC.dense)
    g.add_argument("--dropout", type=float, default=None, help="default 0.15, or 0.0 with --overfit-one-group")
    g.add_argument("--dense-group-concat-first", type=str2bool, default=_MC.dense_group_concat_first)
    g.add_argument("--linear-pool", default=_MC.linear_pool, choices=list(LINEAR_POOLS),
                   help="bottleneck -> dense vector of the rigid/affine decoder: 'flatten' (default; "
                   "1x1 --reductions, then flatten 5x7x6 x last reduction) or 'gap' (global average "
                   "pooling of the encoder bottleneck over 5x7x6 -> filters[-1] values; no "
                   "reductions built, --reductions ignored; no coordinate channels). A cascade "
                   "uses the same value at every level")
    g.add_argument("--negative-slope", type=float, default=_MC.negative_slope)
    g.add_argument("--translation-scale", type=float, default=_MC.translation_scale)
    g.add_argument("--centering-iters", type=int, default=_MC.centering_iters)
    g.add_argument("--bn-momentum", type=float, default=_MC.bn_momentum)
    g = p.add_argument_group("misc and modes")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--nonfinite-patience", type=int, default=20, help="raise after this many consecutive skipped steps")
    g.add_argument("--nonfinite-patience-task", type=int, default=20,
                   help="per-task non-finite guard (nonfinite-fixes): raise after this many consecutive "
                   "non-finite steps of ONE task; only a finite step of the same task resets the count "
                   "(in mixed runs finite linear steps reset --nonfinite-patience, so that guard never "
                   "tripped in job 10518952). 0 = off; then a task stuck in a permanent hard-failure "
                   "streak defers every ckpt/last save, including the final one, for the rest of the "
                   "run (ckpt_last_deferred / ckpt_last_skipped_final events) and a resume rewinds to "
                   "the pre-streak state: keep the guard on or restart from ckpt/best*")
    g.add_argument("--quiet", type=str2bool, default=False)
    g.add_argument("--log-backend", default="auto", choices=["auto", "dllogger", "jsonl"])
    g.add_argument("--dry-run", action="store_true", help="build everything, run 2 steps + 1 validation group, exit")
    g.add_argument("--overfit-one-group", action="store_true",
                   help="one fixed group of N training images per trained task (rigid: fixed pure-rigid "
                   "transforms; affine: fixed transforms from the --affine-* ranges; deform: a fixed "
                   "group of --deform-group-size images with labels, synthetic = a label phantom "
                   "deformed by random diffeomorphisms), TF-side warp (no DALI); stops when every "
                   "linear task's 10-step mean center RMS is below the threshold and the deform "
                   "window passes --overfit-dice-threshold / --overfit-fold-max")
    g.add_argument("--overfit-synthetic", action="store_true", help="overfit on a synthetic phantom (no data needed)")
    g.add_argument("--overfit-threshold-mm", type=float, default=1.0)
    g.add_argument("--overfit-max-steps", type=int, default=1500)
    del a
    return p


def parse_args(argv=None):
    """Parse and validate; resolves group size, dropout, run name and checkpoint cadence."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.task_ratio_parsed = parse_task_ratio(args.task_ratio)
        args.task_loss_weights_parsed = parse_task_loss_weights(args.task_loss_weights)
    except ValueError as e:
        parser.error(str(e))
    lin = linear_tasks(args)
    deform = DEFORM_TASK in args.task_ratio_parsed
    if args.data is None and not (args.overfit_one_group and args.overfit_synthetic):
        parser.error("--data is required unless --overfit-one-group --overfit-synthetic is given")
    if args.overfit_synthetic and not args.overfit_one_group:
        parser.error("--overfit-synthetic needs --overfit-one-group")
    if args.intensity_aug_device == "tf" and args.overfit_one_group:
        parser.error("--intensity-aug-device tf needs the DALI training path (--overfit-one-group "
                     "has no intensity augmentation)")
    if args.lowres_method == "tent" and intensity_aug_device(args) == "dali":
        parser.error("--lowres-method tent needs --intensity-aug-device tf (DALI only has nn)")
    # Synthetic contrast (synth-contrast design 5.4).
    for flag, val, hi in (("--synth-prob", args.synth_prob, 1.0),
                          ("--synth-jitter", args.synth_jitter, 0.5),
                          ("--synth-hier-dev-cortex", args.synth_hier_dev_cortex, 0.5)):
        if not (math.isfinite(val) and 0.0 <= val <= hi):
            parser.error("%s must be finite and in [0, %g], got %r" % (flag, hi, val))
    if not SYNTH_LABEL_SET_RE.fullmatch(args.synth_label_set):
        parser.error("--synth-label-set must match ^[A-Za-z0-9_-]+$, got %r" % args.synth_label_set)
    if args.synth_prob > 0:
        if intensity_aug_device(args) not in ("tf", "off"):
            parser.error("--synth-prob > 0 needs --intensity-aug-device tf or --intensity-aug false "
                         "(the DALI-side augmentation would be overwritten by the synthesis)")
        if args.overfit_one_group:
            parser.error("--synth-prob > 0 cannot be combined with --overfit-one-group")
        if args.shuffle_mode == "buffer":
            parser.error("--synth-prob > 0 needs --shuffle-mode epoch (aligned image / label "
                         "readers)")
    if args.group_size is None:
        args.group_size = DEFAULT_GROUP_SIZE[args.level]
    if not (math.isfinite(args.loss_scale_mm2) and args.loss_scale_mm2 > 0):
        parser.error("--loss-scale-mm2 must be finite and > 0, got %r" % args.loss_scale_mm2)
    for flag, val in (("--task-grad-norm", args.task_grad_norm),
                      ("--task-grad-norm-min", args.task_grad_norm_min)):
        if not (math.isfinite(val) and val >= 0):
            parser.error("%s must be finite and >= 0, got %r" % (flag, val))
    if not (math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error("--weight-decay must be finite and >= 0, got %r" % args.weight_decay)
    if args.val_png_k < 1 or args.val_png_group < 0:
        parser.error("--val-png-k must be >= 1 and --val-png-group >= 0")
    if args.group_size < 2:
        parser.error("--group-size must be >= 2 (pairwise loss), got %d" % args.group_size)
    if args.deform_group_size is None:
        args.deform_group_size = args.group_size
    if args.deform_group_size < 2:
        parser.error("--deform-group-size must be >= 2 (pairwise loss), got %d" % args.deform_group_size)
    if deform and args.deform_decoder == "false":
        parser.error("'deform' in --task-ratio needs the deform decoder (--deform-decoder auto or true)")
    if not deform:
        if args.gradient_checkpointing == "full":
            parser.error("--gradient-checkpointing full needs 'deform' in --task-ratio")
        for flag in ("lean_sampler", "lean_losses", "pair_recompute", "deform_warmup_step"):
            if getattr(args, flag):
                parser.error("--%s needs 'deform' in --task-ratio" % flag.replace("_", "-"))
    if len(args.filters) != 6 or any(w < 1 for w in args.filters):
        parser.error("--filters needs 6 values >= 1 (stem, L2..L6), got %r" % (args.filters,))
    for flag, vals in (("--reductions", args.reductions), ("--dense", args.dense)):
        if not vals or any(w < 1 for w in vals):
            parser.error("%s needs at least one value, all >= 1, got %r" % (flag, vals))
    if args.decoder_widths is not None and (len(args.decoder_widths) != 5
                                            or any(w < 1 for w in args.decoder_widths)):
        parser.error("--decoder-widths needs 5 positive values (D5..D1), got %r" % (args.decoder_widths,))
    if args.integration_steps < 0:
        parser.error("--integration-steps must be >= 0, got %d" % args.integration_steps)
    if args.val_deform_max_pairs < 1:
        parser.error("--val-deform-max-pairs must be >= 1, got %d" % args.val_deform_max_pairs)
    if args.max_pairs < 0:
        parser.error("--max-pairs must be >= 0 (0 = no cap), got %d" % args.max_pairs)
    if args.val_pair_chunk < 1:
        parser.error("--val-pair-chunk must be >= 1, got %d" % args.val_pair_chunk)
    if args.val_image_chunk < 0:
        parser.error("--val-image-chunk must be >= 0 (0 = unchunked), got %d" % args.val_image_chunk)
    # Non-finite guard and opt-in float16 overflow mitigations (nonfinite-fixes plan D1, D8-D10).
    if args.nonfinite_patience_task < 0:
        parser.error("--nonfinite-patience-task must be >= 0 (0 = off), got %d"
                     % args.nonfinite_patience_task)
    clip = args.fp16_act_clip
    if not (math.isfinite(clip) and (clip == 0 or 0 < clip <= 32000)):
        parser.error("--fp16-act-clip must be 0 (off) or in (0, 32000], got %r" % clip)
    if clip > 0 and not args.amp:
        parser.error("--fp16-act-clip > 0 needs --amp true (it clips float16 activations only)")
    if clip > 0 and args.fp16_act_clip_scope == "deform_decoder" and not deform:
        parser.error("--fp16-act-clip with --fp16-act-clip-scope deform_decoder needs 'deform' in "
                     "--task-ratio")
    if args.deform_decoder_dtype != "policy" and not args.amp:
        parser.error("--deform-decoder-dtype %s needs --amp true" % args.deform_decoder_dtype)
    if args.deform_decoder_dtype in ("float32", "float32_fine") and not deform:
        parser.error("--deform-decoder-dtype %s needs 'deform' in --task-ratio"
                     % args.deform_decoder_dtype)
    eps = args.bn_epsilon_override
    if not (math.isfinite(eps) and eps >= 0):
        parser.error("--bn-epsilon-override must be finite and >= 0 (0 = off), got %r" % eps)
    # Level cascade (milestone 8, design §10). Resolution of the --cascade-from path, the source
    # level and the config equality are checked in main.py (fresh runs only).
    cascade = args.cascade_from is not None
    if cascade:
        if args.level not in (2, 1):
            parser.error("--cascade-from needs --level 2 or --level 1 (the cascade is level 4 -> "
                         "level 2, or level 4 -> 2 -> 1), got --level %d" % args.level)
        if args.init_weights is not None:
            parser.error("--cascade-from and --init-weights are mutually exclusive (the cascade "
                         "copies the source weights into the level-2 model itself)")
        if args.deform_residual_affine:
            parser.error("--cascade-from needs --deform-residual-affine false")
    if args.frozen_integration_grid == "current" and not cascade:
        parser.error("--frozen-integration-grid current needs --cascade-from")
    p_skip = args.cascade_skip_prob
    if not (math.isfinite(p_skip) and 0.0 <= p_skip < 1.0):
        parser.error("--cascade-skip-prob must be finite and in [0, 1), got %r" % p_skip)
    if p_skip > 0 and not cascade:
        parser.error("--cascade-skip-prob > 0 needs --cascade-from")
    # Per-task, per-stage skip (retrain-prereqs design 4.2): the --cascade-from check first, so
    # --level 4 always gets this message.
    skip_specs = (("--cascade-skip-linear", args.cascade_skip_linear),
                  ("--cascade-skip-deform", args.cascade_skip_deform))
    for flag, spec in skip_specs:
        if spec is not None and not cascade:
            parser.error("%s needs --cascade-from" % flag)
    frozen_levels = [4] if args.level == 2 else [4, 2]
    parsed_specs = {}
    for flag, spec in skip_specs:
        try:
            parsed_specs[flag] = {} if spec is None else parse_skip_spec(spec, flag, frozen_levels)
        except ValueError as e:
            parser.error(str(e))
    if p_skip > 0 and any(p > 0 for d in parsed_specs.values() for p in d.values()):
        parser.error("--cascade-skip-prob and --cascade-skip-linear / --cascade-skip-deform are "
                     "mutually exclusive")
    args.cascade_skip_stage_parsed = {}
    for task in args.task_ratio_parsed:
        flag = "--cascade-skip-deform" if task == DEFORM_TASK else "--cascade-skip-linear"
        args.cascade_skip_stage_parsed[task] = dict(parsed_specs[flag])
    k_recal = args.bn_recal_batches
    if k_recal < 0:
        parser.error("--bn-recal-batches must be >= 0, got %d" % k_recal)
    if k_recal > 0:
        if not cascade:
            parser.error("--bn-recal-batches > 0 needs --cascade-from (BN recalibration is defined "
                         "for the level-transfer cascade only)")
        if k_recal < len(args.task_ratio_parsed):
            parser.error("--bn-recal-batches %d is fewer than the %d trained tasks (>= one batch per "
                         "task)" % (k_recal, len(args.task_ratio_parsed)))
        if args.norm != "batch":
            parser.error("--bn-recal-batches > 0 needs --norm batch, got --norm %s" % args.norm)
        if args.dry_run:
            parser.error("--bn-recal-batches > 0 cannot be combined with --dry-run")
    # Level-1 fine-tune (learned-template design 6.1 / 6.2 / 11). The source checks (level,
    # ModelConfig, grid, fingerprints, BN record) are in main.py (fresh runs only).
    if args.level1_init is not None:
        if args.level != 1:
            parser.error("--level1-init needs --level 1, got --level %d" % args.level)
        if not cascade:
            parser.error("--level1-init needs --cascade-from (the level-2 chain the level-1 source "
                         "was trained on)")
        if k_recal != 0:
            parser.error("--level1-init needs --bn-recal-batches 0 (the BN statistics and their "
                         "freeze are inherited from the level-1 source), got %d" % k_recal)
    if args.train_parts != "all":
        tp = "--train-parts %s" % args.train_parts
        if args.level != 1:
            parser.error("%s needs --level 1, got --level %d" % (tp, args.level))
        if not cascade:
            parser.error("%s needs --cascade-from" % tp)
        if args.level1_init is None:
            parser.error("%s needs --level1-init (also on a resume: the path is not read then)" % tp)
        if list(args.task_ratio_parsed) != [DEFORM_TASK]:
            parser.error("%s needs a deform-only --task-ratio (e.g. deform:1), got %s"
                         % (tp, args.task_ratio))
        if args.train_parts == "template_head":
            pd = args.cascade_skip_stage_parsed.get(DEFORM_TASK, {})
            if any(float(p) > 0 for p in pd.values()):
                parser.error("%s needs no deform stage skip with p > 0 (--cascade-skip-deform %s)"
                             % (tp, args.cascade_skip_deform))
            if args.template_head != "h1":
                parser.error("%s needs --template-head h1 (it trains the head only)" % tp)
    _check_template_args(parser, args, cascade, deform)
    if not (0.0 < args.p_pair <= 1.0):
        parser.error("--p-pair must be in (0, 1], got %r" % args.p_pair)
    if not (0.0 < args.p_pdice <= 1.0):
        parser.error("--p-pdice must be in (0, 1], got %r" % args.p_pdice)
    sim = ("lambda_dice_template", "lambda_pdice", "lambda_ncc_template", "lambda_ncc_pair")
    for name in sim:
        v = getattr(args, name)
        if not (math.isfinite(v) and v >= 0):
            parser.error("--%s must be finite and >= 0, got %r" % (name.replace("_", "-"), v))
    if deform and all(getattr(args, name) == 0 for name in sim):
        parser.error("'deform' is trained but every similarity weight (--lambda-dice-template, "
                     "--lambda-pdice, --lambda-ncc-template, --lambda-ncc-pair) is 0")
    if args.ncc_window is None:
        args.ncc_window = P.ncc_window_for_level(args.level)
    if (args.ncc_window < 3 or args.ncc_window % 2 == 0
            or args.ncc_window > min(P.LEVEL_SHAPE[args.level])):
        parser.error("--ncc-window must be odd, >= 3 and <= %d at level %d, got %d"
                     % (min(P.LEVEL_SHAPE[args.level]), args.level, args.ncc_window))
    if args.dropout is None:
        args.dropout = 0.0 if args.overfit_one_group else _MC.dropout
    if args.ckpt_every is None:
        args.ckpt_every = args.val_every
    if args.run_name is None:
        ratio = "-".join("%s%g" % (k, v) for k, v in args.task_ratio_parsed.items())
        args.run_name = "l%d_%s_%s" % (args.level, ratio, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    if args.overfit_one_group:
        args.steps = args.overfit_max_steps
    # Delayed task start (retrain-prereqs design 5.2), after the final --steps is known.
    try:
        args.task_start_steps_parsed = dict(parse_task_start_steps(args.task_start_step,
                                                                   args.task_ratio_parsed))
    except ValueError as e:
        parser.error(str(e))
    for task, start in args.task_start_steps_parsed.items():
        if start >= args.steps:
            parser.error("--task-start-step %s:%d >= --steps %d: the task would never train"
                         % (task, start, args.steps))
    if all(args.task_start_steps_parsed.get(t, 0) > 0 for t in args.task_ratio_parsed):
        parser.error("--task-start-step: at least one task of --task-ratio must start at step 0")
    if args.task_start_ramp_steps < 0:
        parser.error("--task-start-ramp-steps must be >= 0, got %d" % args.task_start_ramp_steps)
    if args.task_start_ramp_steps > 0 and not any(v > 0 for v in args.task_start_steps_parsed.values()):
        parser.error("--task-start-ramp-steps needs a --task-start-step entry > 0")
    for task in TRAIN_TASKS:
        for k in ("log_scale", "shear"):
            name = "%s_%s_start" % (task, k)
            if getattr(args, name) is None:
                setattr(args, name, float(getattr(args, "%s_%s" % (task, k))))
    if args.curriculum or args.global_transform:
        if args.overfit_one_group:
            parser.error("--curriculum / --global-transform need the DALI pipeline (not --overfit-one-group)")
        if not lin:
            parser.error("--curriculum / --global-transform act on the linear tasks only; "
                         "--task-ratio %s has none" % args.task_ratio)
    if args.curriculum:
        if args.curriculum_ramp_steps < 0:
            parser.error("--curriculum-ramp-steps must be >= 0, got %d" % args.curriculum_ramp_steps)
        for task in lin:
            for k in RANGE_KEYS:
                s = getattr(args, "%s_%s_start" % (task, k))
                e = getattr(args, "%s_%s" % (task, k))
                if not (math.isfinite(s) and 0 <= s <= e):
                    parser.error("--%s-%s-start must be in [0, --%s-%s = %g], got %g"
                                 % (task, k.replace("_", "-"), task, k.replace("_", "-"), e, s))
    if args.global_transform:
        for name in ("global_rot_max_deg", "global_trans_max_mm"):
            v = getattr(args, name)
            if not (math.isfinite(v) and v >= 0):
                parser.error("--%s must be finite and >= 0, got %r" % (name.replace("_", "-"), v))
        if args.global_resample_every < 1:
            parser.error("--global-resample-every must be >= 1, got %d" % args.global_resample_every)
        if args.global_start_step < 0 or args.global_ramp_steps < 0:
            parser.error("--global-start-step and --global-ramp-steps must be >= 0")
    if args.best_metric is None:
        args.best_metric = default_best_metric(args.task_ratio_parsed)
    elif args.best_metric == "mean_pair_rms_mm":
        args.best_metric = MEAN_PAIR_METRIC
    elif args.best_metric.startswith("val_rigid/") and "rigid" not in args.task_ratio_parsed and lin:
        args.best_metric = args.best_metric.replace("val_rigid/", "val_%s/" % lin[0])
    return args


def deform_decoder_from_args(args):
    """--deform-decoder: auto -> True iff 'deform' is in the task ratio; true / false as given."""
    if args.deform_decoder == "auto":
        return DEFORM_TASK in args.task_ratio_parsed
    return args.deform_decoder == "true"


def model_config_from_args(args):
    return ModelConfig(filters=args.filters, reductions=args.reductions, dense=args.dense,
                       dropout=args.dropout, group_config=args.group_config,
                       dense_group_concat_first=args.dense_group_concat_first,
                       linear_pool=args.linear_pool, norm=args.norm,
                       dense_norm=args.dense_norm, head_activation=args.head_activation,
                       block=args.block,
                       negative_slope=args.negative_slope, bn_momentum=args.bn_momentum,
                       centering_iters=args.centering_iters,
                       translation_scale=args.translation_scale, seed=args.seed,
                       deform_decoder=deform_decoder_from_args(args),
                       decoder_widths=args.decoder_widths,
                       integration_steps=args.integration_steps)


def ranges_from_args(args):
    """{task: dict(rotation_deg, translation_mm, log_scale, shear)} from the --<task>-* flags."""
    out = {}
    for task in TRAIN_TASKS:
        out[task] = {k: float(getattr(args, "%s_%s" % (task, k)))
                     for k in ("rotation_deg", "translation_mm", "log_scale", "shear")}
    return out


def curriculum_start_from_args(args):
    """{task: dict(rotation_deg, translation_mm, log_scale, shear)} from the --<task>-*-start flags."""
    return {task: {k: float(getattr(args, "%s_%s_start" % (task, k))) for k in RANGE_KEYS}
            for task in TRAIN_TASKS}


def controls_enabled(args):
    """True if a control file is needed (--curriculum or --global-transform)."""
    return bool(args.curriculum or args.global_transform)


def task_controls_from_args(args, seed_offset=None):
    """{task: `runtime.curriculum.TaskControl`} for the ratio's LINEAR tasks (the deformable task
    has no control file), or {} when both features are off. G uses seed ``args.seed +
    seed_offset[task]`` (default rigid 0, affine 1). The writers are attached by the caller
    (`LinearDataModule.control_writers`)."""
    if not controls_enabled(args):
        return {}
    from runtime.curriculum import GlobalTransformSampler, LinearCurriculum, TaskControl
    seed_offset = seed_offset or {"rigid": 0, "affine": 1}
    end = ranges_from_args(args)
    start = curriculum_start_from_args(args)
    out = {}
    for task in linear_tasks(args):
        cur = (LinearCurriculum(start[task], end[task], args.curriculum_ramp_steps)
               if args.curriculum else None)
        smp = (GlobalTransformSampler(args.global_rot_max_deg, args.global_trans_max_mm,
                                      args.global_resample_every, seed=args.seed + seed_offset[task],
                                      start_step=args.global_start_step,
                                      ramp_steps=args.global_ramp_steps)
               if args.global_transform else None)
        out[task] = TaskControl(end[task], cur, smp)
    return out


def schedule_config_from_args(args):
    from runtime.schedulers import ScheduleConfig
    return ScheduleConfig(name=args.schedule, base_lr=args.lr, total_steps=max(1, args.steps),
                          warmup_steps=args.warmup_steps, min_lr_factor=args.min_lr_factor,
                          power=args.power, cycle_steps=args.cycle_steps)


def train_config_from_args(args):
    """`runtime.run.TrainConfig` (imports TF lazily). ``val_png_dir`` stays None: main.py sets it
    from the run directory when --val-png is on."""
    from runtime.run import TrainConfig
    return TrainConfig(level=args.level, group_size=args.group_size, steps=args.steps,
                       val_every=args.val_every, log_every=args.log_every,
                       ckpt_every=args.ckpt_every, task_ratio=dict(args.task_ratio_parsed),
                       lambda_pair=args.lambda_pair, loss_scale_mm2=args.loss_scale_mm2,
                       task_loss_weights=dict(args.task_loss_weights_parsed),
                       task_grad_norm=args.task_grad_norm, task_grad_norm_min=args.task_grad_norm_min,
                       p_pair=args.p_pair,
                       flip_prob=0.0 if args.overfit_one_group else args.flip_prob,
                       target_iters=args.target_iters, amp=args.amp, seed=args.seed,
                       schedule=schedule_config_from_args(args),
                       nonfinite_patience=args.nonfinite_patience,
                       nonfinite_patience_task=args.nonfinite_patience_task,
                       best_metric=args.best_metric,
                       overfit=args.overfit_one_group,
                       overfit_threshold_mm=args.overfit_threshold_mm,
                       val_png_k=args.val_png_k, val_png_group=args.val_png_group,
                       val_png_gt_row=args.val_png_gt_row, val_png_mean_col=args.val_png_mean_col,
                       lambda_pdice=args.lambda_pdice, p_pdice=args.p_pdice,
                       lambda_smooth=args.lambda_smooth, smooth_order=args.smooth_order,
                       lambda_dice_tmpl=args.lambda_dice_template, lambda_ncc_tmpl=args.lambda_ncc_template,
                       lambda_ncc_pair=args.lambda_ncc_pair, ncc_window=args.ncc_window,
                       deform_residual_affine=args.deform_residual_affine,
                       deform_group_size=args.deform_group_size,
                       overfit_dice_threshold=args.overfit_dice_threshold,
                       overfit_fold_max=args.overfit_fold_max,
                       val_deform_max_pairs=args.val_deform_max_pairs,
                       cascade_skip_prob=args.cascade_skip_prob,
                       cascade_skip_stage={t: dict(d) for t, d in
                                           getattr(args, "cascade_skip_stage_parsed", {}).items()},
                       val_pair_chunk=args.val_pair_chunk,
                       val_image_chunk=args.val_image_chunk,
                       lean_sampler=bool(args.lean_sampler), lean_losses=bool(args.lean_losses),
                       min_pairs=args.min_pairs, max_pairs=int(args.max_pairs),
                       intensity_aug_tf=intensity_aug_tf(args),
                       pair_recompute=bool(args.pair_recompute),
                       task_start_steps=dict(getattr(args, "task_start_steps_parsed", {})),
                       task_start_ramp_steps=int(getattr(args, "task_start_ramp_steps", 0)),
                       synth=synth_config_from_args(args),
                       train_parts=getattr(args, "train_parts", "all"),
                       template=template_config_from_args(args))


def template_on(args):
    """Learned template on (review NIT N2-3): --template-head != none or --lambda-fwd-ncc > 0 or
    --lambda-fwd-dice > 0. Missing fields (older config.json Namespaces) count as off."""
    return (getattr(args, "template_head", "none") != "none"
            or float(getattr(args, "lambda_fwd_ncc", 0.0)) > 0
            or float(getattr(args, "lambda_fwd_dice", 0.0)) > 0)


def template_config_from_args(args):
    """`models.template_config.TemplateConfig` from the template flags, or None when the template
    is off (default; `template_on`). The H1 head config takes channels / dtype from the flags and
    seed = --seed."""
    if not template_on(args):
        return None
    head = getattr(args, "template_head", "none")
    head_cfg = None
    if head == "h1":
        head_cfg = TemplateHeadConfig(channels=int(getattr(args, "template_head_channels", 16)),
                                      dtype=getattr(args, "template_head_dtype", "float32"),
                                      seed=int(getattr(args, "seed", 0)))
    return TemplateConfig(head=head, head_config=head_cfg,
                          lambda_fwd_ncc=float(getattr(args, "lambda_fwd_ncc", 0.0)),
                          lambda_fwd_dice=float(getattr(args, "lambda_fwd_dice", 0.0)),
                          lambda_anchor=float(getattr(args, "lambda_template_anchor", 0.1)),
                          fwd_mode=getattr(args, "template_fwd_mode", "loo"),
                          jacobian_grad=bool(getattr(args, "template_jacobian_grad", True)),
                          train_parts=getattr(args, "train_parts", "all"),
                          reg_chunk=int(getattr(args, "template_reg_chunk", 0)))


def template_record_from_args(args):
    """The config.json ``template`` record (design 6.3) or None when the template is off."""
    cfg = template_config_from_args(args)
    return None if cfg is None else cfg.to_record()


def _check_template_args(parser, args, cascade, deform):
    """Learned-template flag rules (design 11, NIT N2-3; parser.error = exit 2 before TF)."""
    lo, hi = HEAD_CHANNELS_RANGE
    if not lo <= args.template_head_channels <= hi:
        parser.error("--template-head-channels must be in [%d, %d], got %d" % (lo, hi, args.template_head_channels))
    if args.template_head_dtype == "float16" and not args.amp:
        parser.error("--template-head-dtype float16 needs --amp true")
    for flag, v in (("--lambda-fwd-ncc", args.lambda_fwd_ncc), ("--lambda-fwd-dice", args.lambda_fwd_dice),
                    ("--lambda-template-anchor", args.lambda_template_anchor)):
        if not (math.isfinite(v) and v >= 0):
            parser.error("%s must be finite and >= 0, got %r" % (flag, v))
    if args.template_reg_chunk < 0:
        parser.error("--template-reg-chunk must be >= 0 (0 = unchunked), got %d" % args.template_reg_chunk)
    if args.template_reg_chunk > 0 and args.train_parts != "template_head":
        parser.error("--template-reg-chunk > 0 needs --train-parts template_head")
    if args.template_head == "h1" and not args.lambda_fwd_ncc > 0:
        parser.error("--template-head h1 needs --lambda-fwd-ncc > 0 (the head gets no gradient otherwise)")
    if not template_on(args):
        return
    what = "the learned template (--template-head / --lambda-fwd-ncc / --lambda-fwd-dice)"
    if args.level != 1:
        parser.error("%s needs --level 1, got --level %d" % (what, args.level))
    if not cascade:
        parser.error("%s needs --cascade-from" % what)
    if not deform:
        parser.error("%s needs 'deform' in --task-ratio" % what)
    if args.train_parts not in ("deform", "template_head"):
        parser.error("%s needs --train-parts deform or template_head, got %s" % (what, args.train_parts))
    if args.lambda_fwd_dice > 0 and args.train_parts == "template_head":
        parser.error("--lambda-fwd-dice > 0 is not available with --train-parts template_head (the "
                     "forward Dice gives the head no gradient)")
    need = 3 if args.template_fwd_mode == "loo" else 2
    if args.deform_group_size < need:
        parser.error("--template-fwd-mode %s needs --deform-group-size >= %d, got %d"
                     % (args.template_fwd_mode, need, args.deform_group_size))
    if args.train_parts == "template_head":
        # Design K8 / 8.2-8.3 (level 1, d12hs widths): the unchunked deform forward hits TF's int32
        # per-tensor element limit above N 9 (d1 concat [N, V, 32]); the chunked forward holds
        # the stem [N, V, 16] for all N (N <= 19) and d1 per chunk (chunk <= 9).
        lim = TEMPLATE_UNCHUNKED_MAX_N
        if args.deform_group_size > lim and args.template_reg_chunk == 0:
            parser.error("--train-parts template_head with --deform-group-size %d > %d needs "
                         "--template-reg-chunk > 0 (the unchunked level-1 deform forward exceeds the "
                         "int32 per-tensor element limit above N %d)" % (args.deform_group_size, lim, lim))
        if args.template_reg_chunk > lim:
            parser.error("--template-reg-chunk must be <= %d (one chunk's d1 input must stay below the "
                         "int32 element limit), got %d" % (lim, args.template_reg_chunk))
        if args.template_reg_chunk > 0 and args.deform_group_size > TEMPLATE_CHUNKED_MAX_N:
            parser.error("--train-parts template_head: the chunked forward holds the stem output of all "
                         "images (int32 limit): --deform-group-size must be <= %d, got %d"
                         % (TEMPLATE_CHUNKED_MAX_N, args.deform_group_size))


def synth_config_from_args(args):
    """`params.SynthConfig` from the --synth-* flags (synth-contrast design 5.4), or None when
    --synth-prob is 0 (default; also for a Namespace without synth fields, e.g. an older
    config.json), so the default path builds no new object."""
    prob = float(getattr(args, "synth_prob", 0.0))
    if prob == 0:
        return None
    return P.SynthConfig(prob=prob, jitter=float(getattr(args, "synth_jitter", 0.08)),
                         device=getattr(args, "synth_device", "gpu"),
                         label_set=getattr(args, "synth_label_set", P.SYNTH_LABEL_SET_DEFAULT),
                         hier_dev_cortex=float(getattr(args, "synth_hier_dev_cortex", 0.25)))


def intensity_aug_device(args):
    """'off' (--intensity-aug false), else the --intensity-aug-device value ('dali' / 'tf')."""
    return getattr(args, "intensity_aug_device", "dali") if args.intensity_aug else "off"


def intensity_aug_tf(args):
    """`IntensityAugConfig` for the TF post-process (--intensity-aug-device tf), else None."""
    if intensity_aug_device(args) == "tf" and not args.overfit_one_group:
        return P.IntensityAugConfig(low_res_method=getattr(args, "lowres_method", "nn"))
    return None


def args_to_dict(args):
    out = {}
    for k, v in sorted(vars(args).items()):
        if isinstance(v, tuple):
            v = list(v)
        elif isinstance(v, collections.OrderedDict):
            v = dict(v)
        out[k] = v
    return out
