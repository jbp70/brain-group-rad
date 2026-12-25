"""Train Atlas-GAN (Dey, Ren, Dalca, Gerig, ICCV 2021), unconditional method "Ours", on the npy export (LUMIR).

Paper configuration (defaults; sources in .agents/tasks/atlasgan-baseline/plan.md D4): generator
gen_config 'ours' (learned template branch + registration U-Net, SVF at half resolution, 5 scaling and
squaring steps, x2 rescale), clip mask (linear average > 1e-2), no InstanceNorm, g_ch 32, d_ch 64;
squared local NCC 9^3, lambda_GAN 0.1, lambda_reg 1 (smoothness 1, moving average 1, magnitude 0.01),
TV 0, R1 gamma 5e-4; Adam lr 1e-4, betas (0.5, 0.999) for generator and discriminator; discriminator
augmentation = flips + translation +-5 %; batch 1, seed 33; 200 epochs x 1000 steps = 200,000
iterations; template branch input = linear average of 100 random training images.

Iteration t = one discriminator step (when t >= --start-step) then one generator step
(baselines/atlasgan/steps.py, transcribed from upstream train_script.py). Every random draw of
iteration t comes from np.random.RandomState([seed, t]) (baselines/atlasgan/data.py), so a resumed
run repeats the uninterrupted one exactly.

Outputs in --run-dir: config.json, linear_average.{npy,json,nii.gz}, metrics.jsonl (records train,
ckpt, ckpt_keep, val, resume, abort), ckpt/ (tf.train.CheckpointManager: prefix ckpt-<iteration>, the
latest 2 kept; objects generator, discriminator, generator_optimizer, discriminator_optimizer,
iteration) + ckpt/state.json, ckpt_keep/ckpt-<iteration:07d> (permanent copy every --keep-every),
template/template_iter_<iteration:07d>.nii.gz (every validation), template_final.nii.gz and done.json
at the end. Validation (every --val-every iterations and at the end; monitoring only, never used for
selection: inference uses the last checkpoint) runs through model.TemplateFields, a generator
sub-model without the MeanStream layer, so it never changes training state.

A run resumes from its latest checkpoint (settings must match, except the RESUME_IGNORE ones, unless
--force-resume; the linear average must be the one the run started with). Exit codes: 0 done or
stopped at --max-iters; 2 bad arguments, settings mismatch, --conditional; 3 --max-hours reached
(checkpoint saved: resubmit the identical command); 4 probe out of memory, or non-finite training
(nothing saved); 1 other errors.

    python baselines/atlasgan/train_atlasgan.py --export-root $PROJ/data/npy_v3 --run-dir RUN
    python baselines/atlasgan/train_atlasgan.py ... --probe-iters 10 --probe-json P.json   # memory probe
"""
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from baselines.atlasgan import tfenv  # noqa: E402  (imports tensorflow)
from baselines.atlasgan import convert as C  # noqa: E402
from baselines.atlasgan import data as D  # noqa: E402
from baselines.atlasgan import model as M  # noqa: E402
from baselines.atlasgan import steps as S  # noqa: E402
from baselines.atlasgan import vxm_ops as V  # noqa: E402
from baselines.atlasgan.third_party.atlasgan_neeldey import UPSTREAM_COMMIT, UPSTREAM_URL  # noqa: E402

# Settings that may change between a run and its resumption.
RESUME_IGNORE = ("export_root", "run_dir", "max_iters", "max_hours", "workers", "force_resume", "probe_iters",
                 "probe_json", "device", "log_every", "val_max")
CONDITIONAL_MSG = ("--conditional is not supported: the conditional Atlas-GAN needs per-image covariates (age, sex) "
                   "for every training image, and the npy export has none; see section 7 of the report "
                   ".agents/tasks/atlasgan-baseline/report.md")
CLIP_THRESHOLD = 1e-2  # networks.py: template masked where the linear average > 1e-2 (also the validation mask)
VAL_LABELS = tuple(range(1, 19))  # train18 foreground labels


def str2bool(s):
    v = str(s).strip().lower()
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true or false, got %r" % s)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--export-root", required=True, help="npy export (export_manifest.csv), e.g. $PROJ/data/npy_v3")
    p.add_argument("--run-dir", required=True)
    g = p.add_argument_group("schedule (upstream train_script.py defaults)")
    g.add_argument("--epochs", type=int, default=200)
    g.add_argument("--steps-per-epoch", type=int, default=1000)
    g.add_argument("--batch-size", type=int, default=1)
    g = p.add_argument_group("optimisers (paper, unconditional; the code defaults are the conditional TTUR "
                             "1e-4 / 3e-4 with betas 0 / 0.9)")
    g.add_argument("--lr-g", type=float, default=1e-4)
    g.add_argument("--lr-d", type=float, default=1e-4)
    g.add_argument("--beta1-g", type=float, default=0.5)
    g.add_argument("--beta2-g", type=float, default=0.999)
    g.add_argument("--beta1-d", type=float, default=0.5)
    g.add_argument("--beta2-d", type=float, default=0.999)
    g = p.add_argument_group("losses")
    g.add_argument("--reg-loss", default="NCC", choices=["NCC", "NonSquareNCC"])
    g.add_argument("--losswt-reg", type=float, default=1.0)
    g.add_argument("--losswt-gan", type=float, default=0.1)
    g.add_argument("--losswt-tv", type=float, default=0.0)
    g.add_argument("--losswt-gp", type=float, default=5e-4,
                   help="R1 gamma (paper: 5e-4 for Predict-HD adult T1 like LUMIR; code default 1e-3 = dHCP)")
    g = p.add_argument_group("architecture")
    g.add_argument("--gen-config", default="ours", choices=["ours"])
    g.add_argument("--g-ch", type=int, default=32)
    g.add_argument("--d-ch", type=int, default=64)
    g.add_argument("--init", default="default", choices=["default", "orthogonal"])
    g.add_argument("--clip", type=str2bool, default=True, help="template foreground mask (linear average > 1e-2)")
    g.add_argument("--d-snout", type=str2bool, default=False, help="spectral norm on the discriminator output")
    g.add_argument("--start-step", type=int, default=0,
                   help="registration-only iterations before the adversarial part (not used in the paper)")
    g.add_argument("--lazy-reg", type=int, default=1, help="R1 penalty every N iterations")
    g.add_argument("--rng-seed", type=int, default=33)
    g.add_argument("--avg-n", type=int, default=100, help="linear average of N random training images (0 = all)")
    g.add_argument("--conditional", action="store_true", help="refused with exit 2 (needs covariates)")
    g.add_argument("--gen-outside-tape", action="store_true",
                   help="discriminator step: generator forward outside the gradient tape (same numbers, less memory)")
    g = p.add_argument_group("monitoring and checkpoints")
    g.add_argument("--val-every", type=int, default=10000, help="0 = only at the end")
    g.add_argument("--val-max", type=int, default=0, help="0 = all validation images")
    g.add_argument("--val-dice", type=str2bool, default=True, help="Dice through a majority-vote template segmentation")
    g.add_argument("--ckpt-every", type=int, default=1000)
    g.add_argument("--keep-every", type=int, default=50000, help="permanent copy in ckpt_keep/ (0 = none)")
    g.add_argument("--log-every", type=int, default=50)
    g = p.add_argument_group("job control")
    g.add_argument("--max-iters", type=int, default=0, help="stop (checkpoint saved) at this iteration, exit 0")
    g.add_argument("--max-hours", type=float, default=0.0,
                   help="save a checkpoint and exit 3 once this many hours have passed (0 = no limit)")
    g.add_argument("--max-nonfinite", type=int, default=20,
                   help="exit 4 (nothing saved) after this many consecutive iterations with non-finite losses")
    g.add_argument("--probe-iters", type=int, default=0, help="memory / speed probe: N iterations only")
    g.add_argument("--probe-json", default=None)
    g.add_argument("--workers", type=int, default=2, help="image loading threads (0 = synchronous)")
    g.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    g.add_argument("--force-resume", action="store_true")
    p.add_argument("--shape", default=None, help=argparse.SUPPRESS)  # test override, e.g. 32x48x32
    return p


def check_args(a):
    """Error message for invalid numeric settings, else None."""
    for name in ("epochs", "steps_per_epoch", "batch_size", "g_ch", "d_ch", "lazy_reg", "ckpt_every", "log_every",
                 "max_nonfinite"):
        if getattr(a, name) < 1:
            return "--%s must be >= 1" % name.replace("_", "-")
    for name in ("avg_n", "val_every", "val_max", "keep_every", "max_iters", "start_step", "workers", "probe_iters",
                 "rng_seed"):
        if getattr(a, name) < 0:
            return "--%s must be >= 0" % name.replace("_", "-")
    if a.max_hours < 0:
        return "--max-hours must be >= 0"
    if a.probe_iters > 0 and not a.probe_json:
        return "--probe-iters needs --probe-json"
    return None


class Logger(object):
    """Prints messages; appends records to <run>/metrics.jsonl (nothing written when disabled)."""

    def __init__(self, run_dir, enabled=True):
        self.path = os.path.join(run_dir, "metrics.jsonl") if enabled else None

    def __call__(self, msg):
        print(msg, flush=True)

    def record(self, rec):
        if self.path is not None:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")


def _num(x):
    """float, or None when not finite (records stay strict JSON)."""
    x = float(x)
    return x if np.isfinite(x) else None


def write_json(path, obj):
    """Atomic JSON write (tmp file + os.replace)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def save_nii(arr, affine, path):
    nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), affine), path)


def arch_of(args):
    """Architecture record of config.json (keys of model.ARCH_DEFAULTS); predict_atlasgan.py rebuilds the
    generator from it."""
    return dict(gen_config=args.gen_config, g_ch=int(args.g_ch), d_ch=int(args.d_ch), clip=bool(args.clip),
                norm_reg=False, d_snout=bool(args.d_snout), init=args.init, int_steps=M.ARCH_DEFAULTS["int_steps"],
                zoom=M.ARCH_DEFAULTS["zoom"])


def all_finite(models):
    """(True, None) when every variable of ``models`` is finite, else (False, first bad variable name)."""
    for m in models:
        for v in m.variables:
            if not np.all(np.isfinite(v.numpy())):
                return False, v.name
    return True, None


def one_iteration(t, draws, d_target, d_real, g_target, avg_b, disc_step, gen_step, start_step):
    """Iteration t: disc_step (if t >= start_step) then gen_step -> (D losses or None, G losses, D s, G s);
    the step times include fetching the returned scalars (GPU sync)."""
    import tensorflow as tf
    step = tf.constant(int(t), tf.int64)
    dl, d_s = None, 0.0
    if t >= start_step:
        ta = time.time()
        out = disc_step(tf.convert_to_tensor(d_target), avg_b, tf.convert_to_tensor(d_real), step,
                        tf.constant(draws["real_choice"]), tf.constant(draws["fake_choice"]),
                        tf.constant(draws["lr_u"]), tf.constant(draws["shifts"]))
        dl = {k: float(v) for k, v in out.items()}
        d_s = time.time() - ta
    ta = time.time()
    out = gen_step(tf.convert_to_tensor(g_target), avg_b, step)
    gl = {k: float(v) for k, v in out.items()}
    return dl, gl, d_s, time.time() - ta


def _median_after_first(vals):
    v = vals[1:] if len(vals) > 1 else vals
    return float(np.median(v)) if v else None


def run_probe(args, shape, arch, rows, avg_b, disc_step, gen_step):
    """--probe-iters N: N training iterations from iteration 0 (no checkpoint, validation or run-dir
    files) -> JSON {status ok|oom|error, ..., medians of iterations >= 2}. Exit 0 / 4 (OOM) / 1."""
    import tensorflow as tf
    vers = tfenv.versions()
    out = {"status": "ok", "config": dict(vars(args)), "arch": arch, "shape": list(shape), "n_iters": 0,
           "d_step_s": None, "g_step_s": None, "iter_s": None, "data_wait_s": None, "peak_mib": None,
           "gpu": vers.get("gpu"), "versions": vers}
    tfenv.reset_peak()
    d_t, g_t, it_t, w_t = [], [], [], []
    rc = 0
    pf = D.Prefetcher(rows, args.rng_seed, 0, args.probe_iters, shape, args.batch_size, args.workers)
    try:
        while True:
            ta = time.time()
            try:
                t, draws, d_target, d_real, g_target = next(pf)
            except StopIteration:
                break
            wait = time.time() - ta
            dl, gl, d_s, g_s = one_iteration(t, draws, d_target, d_real, g_target, avg_b, disc_step, gen_step,
                                             args.start_step)
            w_t.append(wait)
            d_t.append(d_s)
            g_t.append(g_s)
            it_t.append(time.time() - ta)
            out["n_iters"] = t + 1
            print("probe iter %d: %.3f s (D %.3f s, G %.3f s, data %.3f s) g_total %.5f d_total %s"
                  % (t + 1, it_t[-1], d_s, g_s, wait, gl["g_total"], "-" if dl is None else "%.5f" % dl["d_total"]),
                  flush=True)
    except tf.errors.ResourceExhaustedError as e:
        out["status"], rc = "oom", 4
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:2000])
    except Exception as e:  # noqa: BLE001  (recorded in the probe JSON)
        out["status"], rc = "error", 1
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:2000])
    finally:
        pf.close()
    out.update(d_step_s=_median_after_first(d_t), g_step_s=_median_after_first(g_t), iter_s=_median_after_first(it_t),
               data_wait_s=_median_after_first(w_t), iters_s=it_t, peak_mib=tfenv.gpu_peak_mib())
    d = os.path.dirname(os.path.abspath(args.probe_json))
    os.makedirs(d, exist_ok=True)
    write_json(args.probe_json, out)
    print("probe %s: %d iterations, iter %s s (D %s s, G %s s), peak %s MiB"
          % (out["status"], out["n_iters"], out["iter_s"], out["d_step_s"], out["g_step_s"], out["peak_mib"]),
          flush=True)
    return rc


def validate(tfields, gen, avg, val, affine, val_dice):
    """Monitoring validation on ``val`` (list of (image, labels, subject_dir)) -> (record, template).

    Per image: TemplateFields.fields; squared local NCC 9^3 (vxm_ops) of the moved template vs the image;
    folding % (det J <= 0) of fwd and inv and mean |fwd|, |inv| in mm inside the mask (linear average >
    1e-2). Dice (val_dice): pass 1 pulls every label map into template space with fwd (nearest),
    atlas_seg = majority vote; pass 2 recomputes the fields and Dice(atlas_seg pulled back with inv,
    labels) over labels 1..18 (mean over the labels present). Template statistics inside the mask; the
    MeanStream state (read after the validation calls: unchanged by them)."""
    import tensorflow as tf
    from evaluation import fields as F
    from evaluation import metrics as EM
    spacing = C.spacing_of(affine)
    mask = avg > CLIP_THRESHOLD
    ncc = V.NCC(win=[9] * 3)
    use_dice = bool(val_dice) and all(lab is not None for _, lab, _ in val)
    per, warped = [], []
    for img, lab, _ in val:
        fd = tfields.fields(img, avg)
        cc = float(ncc.ncc(tf.constant(fd["moved_template"][None, ..., None]), tf.constant(img[None, ..., None]))[0])
        per.append({"ncc": cc,
                    "fold_fwd_pct": EM.folding_pct(F.jacobian_det(fd["fwd_vox"]), mask),
                    "fold_inv_pct": EM.folding_pct(F.jacobian_det(fd["inv_vox"]), mask),
                    "disp_fwd_mm": float(F.norm_mm(fd["fwd_vox"], spacing)[mask].mean()),
                    "disp_inv_mm": float(F.norm_mm(fd["inv_vox"], spacing)[mask].mean())})
        if use_dice:
            warped.append(F.warp(lab, fd["fwd_vox"], 0))
        del fd
    if use_dice:
        atlas_seg = EM.MajorityVote(np.stack(warped)).full()
        del warped
        for (img, lab, _), rec in zip(val, per):
            fd = tfields.fields(img, avg)
            d = EM.dice_per_label(F.warp(atlas_seg, fd["inv_vox"], 0), lab, VAL_LABELS)
            d = d[np.isfinite(d)]
            rec["dice"] = float(d.mean()) if d.size else float("nan")
            del fd
    template = tfields.template(avg)
    tm = template[mask]
    grad = np.gradient(template.astype(np.float64), *[float(s) for s in spacing])
    gmag = np.sqrt(sum(g * g for g in grad))[mask]
    ms = gen.get_layer("mean_stream")
    rec = {"type": "val", "n": len(val)}
    for k in ("ncc", "fold_fwd_pct", "fold_inv_pct", "disp_fwd_mm", "disp_inv_mm") + (("dice",) if use_dice else ()):
        v = np.array([r[k] for r in per], np.float64)
        rec[k] = _num(np.mean(v))
        rec[k + ("_max" if k.startswith(("fold", "disp")) else "_min")] = _num(
            np.max(v) if k.startswith(("fold", "disp")) else np.min(v))
    if not use_dice:
        rec["dice"] = None
    rec.update(template_min=_num(tm.min()), template_max=_num(tm.max()), template_mean=_num(tm.mean()),
               template_std=_num(tm.std()), template_frac_neg=_num(np.mean(tm < 0)), template_grad=_num(gmag.mean()),
               mean_stream_abs=_num(np.mean(np.abs(ms.mean.numpy()))), mean_stream_count=_num(ms.count.numpy()[0]))
    return rec, template


def _window():
    return {"n": 0, "n_g": 0, "n_d": 0, "n_d_run": 0, "d_s": 0.0, "g_s": 0.0, "wait": 0.0, "nonfinite": 0,
            "sum": dict.fromkeys(S.G_LOSS_KEYS + S.D_LOSS_KEYS, 0.0)}


def main(argv=None):
    t_start = time.time()
    args = build_parser().parse_args(argv)
    if args.conditional:
        print(CONDITIONAL_MSG, file=sys.stderr)
        return 2
    msg = check_args(args)
    if msg:
        print(msg, file=sys.stderr)
        return 2
    try:
        shape = M.check_shape(D.parse_shape(args.shape)) if args.shape else D.FULL_SHAPE
    except ValueError as e:
        print("--shape: %s" % e, file=sys.stderr)
        return 2
    tfenv.setup()
    try:
        scope = tfenv.device_scope(args.device)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.rng_seed)  # python, numpy, TF: reproducible initialisation
    with scope:
        return _train(args, shape, t_start)


def _train(args, shape, t_start):
    import tensorflow as tf
    probe = args.probe_iters > 0
    run_dir = os.path.abspath(args.run_dir)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    state_path = os.path.join(ckpt_dir, "state.json")
    log = Logger(run_dir, enabled=not probe)
    try:
        train_rows = D.read_rows(args.export_root, "train", shape=shape)
        val_rows = [] if probe else D.read_rows(args.export_root, "val", shape=shape, need_labels=args.val_dice)
    except (OSError, KeyError, ValueError) as e:
        print("cannot use the export %s: %s" % (args.export_root, e), file=sys.stderr)
        return 2
    affine = train_rows[0]["affine"]
    total = int(args.epochs) * int(args.steps_per_epoch)
    arch = arch_of(args)

    # ---- resume: settings check before anything is written
    latest = None if probe else tf.train.latest_checkpoint(ckpt_dir)
    resume = latest is not None
    old_cfg, diff, want_sha = None, [], None
    if resume:
        cfg_path = os.path.join(run_dir, "config.json")
        if not os.path.isfile(cfg_path):
            print("%s exists but %s is missing" % (latest, cfg_path), file=sys.stderr)
            return 2
        with open(cfg_path) as f:
            old_cfg = json.load(f)
        old = {k: v for k, v in old_cfg["args"].items() if k not in RESUME_IGNORE}
        new = {k: v for k, v in vars(args).items() if k not in RESUME_IGNORE}
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if diff:
            msg = "settings differ from %s: %s" % (cfg_path, ", ".join(
                "%s %r -> %r" % (k, old.get(k), new.get(k)) for k in diff))
            if not args.force_resume:
                print(msg + " (use --force-resume to continue anyway)", file=sys.stderr)
                return 2
            log("WARNING " + msg)
        want_sha = old_cfg.get("linear_average", {}).get("sha256")
        if os.path.isfile(state_path):
            with open(state_path) as f:
                want_sha = json.load(f).get("linear_average_sha256", want_sha)

    # ---- linear average (cached in the run dir; never written in probe mode)
    avg_npy, avg_json = os.path.join(run_dir, "linear_average.npy"), os.path.join(run_dir, "linear_average.json")
    planned = D.average_indices(len(train_rows), args.avg_n, args.rng_seed)
    avg, avg_info = None, None
    if not probe and os.path.isfile(avg_npy) and os.path.isfile(avg_json):
        cached = np.load(avg_npy)
        with open(avg_json) as f:
            info = json.load(f)
        if (cached.shape == tuple(shape) and cached.dtype == np.float32 and info.get("indices") == planned and
                info.get("subject_dirs") == [train_rows[i]["subject_dir"] for i in planned] and
                info.get("sha256") == D.array_sha256(cached)):
            avg, avg_info = cached, info
            log("linear average of %d training images loaded from %s" % (info["n"], avg_npy))
        elif resume:
            print("%s does not match the run's settings and training rows" % avg_npy, file=sys.stderr)
            return 2
    if avg is None:
        if resume:
            print("%s is missing (cannot resume %s)" % (avg_npy, latest), file=sys.stderr)
            return 2
        ta = time.time()
        avg, avg_info = D.linear_average(train_rows, args.avg_n, args.rng_seed)
        log("linear average of %d training images (%.0f s)" % (avg_info["n"], time.time() - ta))
        if not probe:
            os.makedirs(run_dir, exist_ok=True)
            np.save(avg_npy + ".tmp.npy", avg)
            os.replace(avg_npy + ".tmp.npy", avg_npy)
            write_json(avg_json, avg_info)
            save_nii(avg, affine, os.path.join(run_dir, "linear_average.nii.gz"))
    if resume and avg_info["sha256"] != want_sha:
        print("linear average sha256 %s != %s recorded by the run" % (avg_info["sha256"], want_sha), file=sys.stderr)
        return 2
    if not probe and not resume:
        os.makedirs(ckpt_dir, exist_ok=True)
        write_json(os.path.join(run_dir, "config.json"), {
            "args": vars(args), "arch": arch, "shape": list(shape), "affine": affine.tolist(),
            "n_train": len(train_rows), "n_val": len(val_rows) if not args.val_max else min(args.val_max, len(val_rows)),
            "total_iterations": total, "upstream": {"url": UPSTREAM_URL, "commit": UPSTREAM_COMMIT},
            "repo_sha": os.environ.get("BGR_REPO_SHA"), "versions": tfenv.versions(),
            "linear_average": avg_info, "val_labels": list(VAL_LABELS)})

    # ---- models, optimisers, steps
    gen = M.build_generator(shape, g_ch=args.g_ch, gen_config=args.gen_config, clip=args.clip, init=args.init)
    disc = M.build_discriminator(shape, d_ch=args.d_ch, d_snout=args.d_snout, init=args.init)
    g_opt, d_opt = S.get_optimizers(args.lr_g, args.beta1_g, args.beta2_g, args.lr_d, args.beta1_d, args.beta2_d)
    disc_step, gen_step = S.make_steps(gen, disc, g_opt, d_opt, loss_wts=(args.losswt_gan, args.losswt_reg,
                                                                          args.losswt_tv),
                                       reg_loss=args.reg_loss, lambda_gp=args.losswt_gp, lazy_reg=args.lazy_reg,
                                       start_step=args.start_step, batch_size=args.batch_size,
                                       gen_outside_tape=args.gen_outside_tape)
    avg_b = tf.constant(np.repeat(avg[None, ..., None], args.batch_size, axis=0))
    if probe:
        return run_probe(args, shape, arch, train_rows, avg_b, disc_step, gen_step)
    iteration = tf.Variable(0, dtype=tf.int64, trainable=False, name="iteration")
    ckpt = tf.train.Checkpoint(generator=gen, discriminator=disc, generator_optimizer=g_opt,
                               discriminator_optimizer=d_opt, iteration=iteration)
    manager = tf.train.CheckpointManager(ckpt, ckpt_dir, max_to_keep=2, checkpoint_name="ckpt")
    st = {"last_saved": None}
    if resume:
        # Adam slots do not exist yet: they are restored when created (first apply_gradients)
        ckpt.restore(latest).assert_existing_objects_matched()
        if diff:  # --force-resume: the checkpointed optimiser hyper-parameters take the new values
            for opt, lr, b1, b2 in ((g_opt, args.lr_g, args.beta1_g, args.beta2_g),
                                    (d_opt, args.lr_d, args.beta1_d, args.beta2_d)):
                opt.learning_rate.assign(lr)
                opt.beta_1.assign(b1)
                opt.beta_2.assign(b2)
        st["last_saved"] = int(iteration.numpy())
        log("resumed from %s at iteration %d" % (latest, st["last_saved"]))
        log.record({"type": "resume", "iteration": st["last_saved"], "checkpoint": os.path.relpath(latest, run_dir),
                    "forced": diff, "time": time.time()})
    t0 = int(iteration.numpy())
    tfields = M.TemplateFields(gen, int_steps=arch["int_steps"], zoom=arch["zoom"])
    val = D.load_val(val_rows, args.val_max)
    sha = avg_info["sha256"]
    log("train %d / val %d images, grid %s, iterations %d -> %d of %d, device %s, gen outside tape %s"
        % (len(train_rows), len(val), "x".join(map(str, shape)), t0, min(total, args.max_iters or total), total,
           args.device, args.gen_outside_tape))

    def finite_or_abort(it, what):
        ok, bad = all_finite((gen, disc))
        if not ok:
            log("non-finite weight %s at iteration %d: %s NOT saved, stopping" % (bad, it, what))
            log.record({"type": "abort", "iteration": it, "reason": "non-finite weight %s" % bad, "time": time.time()})
        return ok

    def save(it):
        if not finite_or_abort(it, "checkpoint"):
            return 4
        ta = time.time()
        path = manager.save(checkpoint_number=it)
        rel = os.path.relpath(path, run_dir)
        write_json(state_path, {"iteration": it, "path": rel, "linear_average_sha256": sha, "time": time.time()})
        log.record({"type": "ckpt", "iteration": it, "path": rel, "save_s": time.time() - ta, "time": time.time()})
        st["last_saved"] = it
        return 0

    def keep(it):
        if not finite_or_abort(it, "permanent checkpoint"):
            return 4
        os.makedirs(os.path.join(run_dir, "ckpt_keep"), exist_ok=True)
        path = ckpt.write(os.path.join(run_dir, "ckpt_keep", "ckpt-%07d" % it))
        log.record({"type": "ckpt_keep", "iteration": it, "path": os.path.relpath(path, run_dir), "time": time.time()})
        return 0

    def run_validation(it):
        ta = time.time()
        rec, template = validate(tfields, gen, avg, val, affine, args.val_dice)
        rec.update(iteration=it, val_s=time.time() - ta)
        log.record(rec)
        os.makedirs(os.path.join(run_dir, "template"), exist_ok=True)
        save_nii(template, affine, os.path.join(run_dir, "template", "template_iter_%07d.nii.gz" % it))
        log("val @ %d: NCC %s Dice %s fold fwd %s %% inv %s %%, |fwd| %s mm, template [%s, %s] grad %s, MeanStream "
            "count %s (%.0f s)" % (it, rec["ncc"], rec["dice"], rec["fold_fwd_pct"], rec["fold_inv_pct"],
                                   rec["disp_fwd_mm"], rec["template_min"], rec["template_max"], rec["template_grad"],
                                   rec["mean_stream_count"], rec["val_s"]))
        return template

    def finish():
        if st["last_saved"] != total:
            rc = save(total)
            if rc:
                return rc
        template = run_validation(total)
        save_nii(template, affine, os.path.join(run_dir, "template_final.nii.gz"))
        write_json(os.path.join(run_dir, "done.json"), {
            "iteration": total, "checkpoint": "ckpt/ckpt-%d" % total, "template_final": "template_final.nii.gz",
            "elapsed_h": (time.time() - t_start) / 3600.0, "time": time.time()})
        log("done: %d iterations (%.2f h this job)" % (total, (time.time() - t_start) / 3600.0))
        return 0

    if t0 >= total:
        if os.path.isfile(os.path.join(run_dir, "done.json")):
            log("already done (%d iterations)" % total)
            return 0
        return finish()
    stop = min(total, args.max_iters) if args.max_iters else total
    if t0 >= stop:
        log("stopped at --max-iters %d (checkpoint at iteration %d)" % (args.max_iters, t0))
        return 0

    pf = D.Prefetcher(train_rows, args.rng_seed, t0, stop, shape, args.batch_size, args.workers)
    win = _window()
    consecutive = 0
    it = t0
    try:
        while True:
            ta = time.time()
            try:
                t, draws, d_target, d_real, g_target = next(pf)
            except StopIteration:
                break
            wait = time.time() - ta
            dl, gl, d_s, g_s = one_iteration(t, draws, d_target, d_real, g_target, avg_b, disc_step, gen_step,
                                             args.start_step)
            it = t + 1
            iteration.assign(it)
            g_ok = all(np.isfinite(v) for v in gl.values())
            d_ok = dl is None or all(np.isfinite(v) for v in dl.values())
            win["n"] += 1
            win["g_s"] += g_s
            win["wait"] += wait
            if dl is not None:
                win["n_d_run"] += 1
                win["d_s"] += d_s
            if g_ok and d_ok:
                consecutive = 0
                win["n_g"] += 1
                for k in S.G_LOSS_KEYS:
                    win["sum"][k] += gl[k]
                if dl is not None:
                    win["n_d"] += 1
                    for k in S.D_LOSS_KEYS:
                        win["sum"][k] += dl[k]
            else:
                consecutive += 1
                win["nonfinite"] += 1
                if consecutive >= args.max_nonfinite:
                    log("%d consecutive iterations with non-finite losses at iteration %d: stopping, nothing saved"
                        % (consecutive, it))
                    log.record({"type": "abort", "iteration": it, "reason": "non-finite losses", "time": time.time()})
                    return 4
            if it % args.log_every == 0 or it == stop:
                rec = {"type": "train", "iteration": it, "n": win["n"]}
                for k in S.G_LOSS_KEYS:
                    rec[k] = win["sum"][k] / win["n_g"] if win["n_g"] else None
                for k in S.D_LOSS_KEYS:
                    rec[k] = win["sum"][k] / win["n_d"] if win["n_d"] else None
                rec.update(d_step_s=win["d_s"] / win["n_d_run"] if win["n_d_run"] else None,
                           g_step_s=win["g_s"] / win["n"], data_wait_s=win["wait"] / win["n"],
                           nonfinite=win["nonfinite"], gpu_peak_mib=tfenv.gpu_peak_mib(),
                           elapsed_h=(time.time() - t_start) / 3600.0)
                log.record(rec)
                log("iter %d/%d  G %s (gan %s sim %s smooth %s)  D %s (gp %s)  D %s s  G %.3f s  data %.3f s  "
                    "nonfinite %d  peak %s MiB" % (
                        it, total, _fmt(rec["g_total"]), _fmt(rec["g_gan"]), _fmt(rec["g_sim"]), _fmt(rec["g_smooth"]),
                        _fmt(rec["d_total"]), _fmt(rec["d_gp"]), _fmt(rec["d_step_s"], "%.3f"), rec["g_step_s"],
                        rec["data_wait_s"], rec["nonfinite"],
                        None if rec["gpu_peak_mib"] is None else int(rec["gpu_peak_mib"])))
                win = _window()
            if it % args.ckpt_every == 0 or it == total:
                rc = save(it)
                if rc:
                    return rc
            if args.keep_every and it % args.keep_every == 0:
                rc = keep(it)
                if rc:
                    return rc
            if it == total:
                break
            if args.val_every and it % args.val_every == 0:
                run_validation(it)
            if args.max_hours and (time.time() - t_start) > args.max_hours * 3600.0:
                if st["last_saved"] != it:
                    rc = save(it)
                    if rc:
                        return rc
                log("stopped after --max-hours %.2f at iteration %d: resubmit the identical command" %
                    (args.max_hours, it))
                return 3
    finally:
        pf.close()
    if it == total:
        return finish()
    if st["last_saved"] != it:
        rc = save(it)
        if rc:
            return rc
    log("stopped at --max-iters %d (checkpoint saved)" % args.max_iters)
    return 0


def _fmt(v, fmt="%.5f"):
    return "-" if v is None else fmt % v


if __name__ == "__main__":
    sys.exit(main())
