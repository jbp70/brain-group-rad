"""Train AtlasMorph-Uncond (Rakic et al., MedIA 2026; unconditional template creation of Dalca et al.,
NeurIPS 2019, with a jointly learned label-map template) on the npy export (LUMIR, full resolution
160x224x192, TF 2.10 / Keras). ``--seg-weight 0`` = AtlasMorph-Uncond-no-Seg (no label template).

Defaults (plan D3, see config.py): lambda_img 20 x MSE, lambda_seg 0.2 x categorical cross-entropy of the
warped label template, lambda_c 0.1 x MSE(0, MeanStream(neg_flow, cap 100)), lambda_a 1 x
Grad('l2', loss_mult=2)(pos_flow); Adam lr 1e-4 (constant), batch 3, 400,000 iterations; initial
intensity template = mean of the first 100 training images, initial label template = their per-voxel
class frequencies (logits log(p + 1e-3)); batches drawn with replacement, stateless per iteration.

Outputs in --run-dir: config.json, initial_atlas.nii.gz, initial_atlas_seg.nii.gz (argmax), metrics.jsonl
(train records every 100 iterations, val records), atlas/atlas_iter_XXXXXXX.nii.gz (every validation),
ckpt/ (tf.train.CheckpointManager, ckpt-<iteration> every --ckpt-every iterations (default 1000),
max_to_keep 1; model incl. both templates and the MeanStream state, Adam state, iteration),
atlas_final.nii.gz, atlas_seg_final.nii.gz and done.json at the end. A run resumes from ckpt/ (same
settings required unless --force-resume).
Exit codes: 0 done (or stopped by --max-iters), 1 non-finite step (nothing saved) / other errors,
2 bad arguments / config mismatch, 3 --max-hours reached (resubmit the identical command), 4 probe OOM.

    python baselines/atlasmorph/train_atlasmorph.py --export-root $PROJ/data/npy_v3 --run-dir RUN
    python baselines/atlasmorph/train_atlasmorph.py ... --probe-iters 10 --probe-json P.json   # memory probe
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from baselines.atlasmorph import config as CFG  # noqa: E402
from baselines.atlasmorph import data as D  # noqa: E402

LOG_EVERY = 100
TERMS = ("total", "image", "seg", "mean", "grad")


class Logger(object):
    def __init__(self, run_dir):
        self.path = None if run_dir is None else os.path.join(run_dir, "metrics.jsonl")

    def __call__(self, msg):
        print(msg, flush=True)

    def record(self, rec):
        if self.path is None:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def save_nii(arr, affine, path, dtype=np.float32):
    tmp = path + ".tmp.nii.gz"
    nib.save(nib.Nifti1Image(np.asarray(arr, dtype), affine), tmp)
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def check_args(args):
    """Error message for invalid arguments (None when fine)."""
    for name in ("batch_size", "iters", "val_every", "ckpt_every", "init_n", "mean_cap"):
        if getattr(args, name) < 1:
            return "--%s must be >= 1" % name.replace("_", "-")
    for name in ("num_workers", "max_iters", "probe_iters", "val_max"):
        if getattr(args, name) < 0:
            return "--%s must be >= 0" % name.replace("_", "-")
    if args.max_hours < 0:
        return "--max-hours must be >= 0"
    if args.lr <= 0:
        return "--lr must be > 0"
    if args.probe_iters > 0 and not args.probe_json:
        return "--probe-iters needs --probe-json"
    try:
        CFG.LossConfig.from_args(args)
    except ValueError as e:
        return str(e)
    if args.shape:
        try:
            shape = D.parse_shape(args.shape)
        except ValueError:
            return "--shape must look like 32x48x32, got %r" % args.shape
        if len(shape) != 3 or any(s < CFG.SHAPE_MULTIPLE or s % CFG.SHAPE_MULTIPLE for s in shape):
            return "--shape sizes must be multiples of %d, got %r" % (CFG.SHAPE_MULTIPLE, args.shape)
    return None


def global_ncc(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def mean_dice(pred, true, n_classes):
    """Mean Dice over the foreground classes 1..n_classes-1 present in ``true``."""
    vals = []
    for c in range(1, int(n_classes)):
        t = true == c
        nt = int(t.sum())
        if nt == 0:
            continue
        p = pred == c
        vals.append(2.0 * float(np.logical_and(p, t).sum()) / float(nt + int(p.sum())))
    return float(np.mean(vals)) if vals else float("nan")


def validate(core, model, val, spacing):
    """LUMIR val: Dice of argmax(y_seg) vs train18 (mean over present foreground classes; skipped
    without a label template), global NCC and MSE of y_source (template warped to the image) vs the
    image, folding % of fwd (= neg_flow) and mean |fwd| in mm."""
    dice, ncc, mse, fold, fwd_mm = [], [], [], [], []
    for img, lab, _ in val:
        out = core.val_forward(model, img)
        ys = out["y_source"]
        ncc.append(global_ncc(ys, img))
        mse.append(float(np.mean((ys.astype(np.float64) - img) ** 2)))
        fold.append(core.fold_pct(out["neg"]))
        fwd_mm.append(float(np.mean(core.F.norm_mm(out["neg"], spacing))))
        if out["seg_prob"] is not None:
            dice.append(mean_dice(np.argmax(out["seg_prob"], -1), lab, model.n_classes))
    return {"dice": float(np.mean(dice)) if dice else None, "ncc": float(np.mean(ncc)), "mse": float(np.mean(mse)),
            "fold_pct": float(np.mean(fold)), "fold_pct_max": float(np.max(fold)),
            "fwd_mm_mean": float(np.mean(fwd_mm)), "n": len(val)}


def term_floats(terms):
    return {k: float(v.numpy()) for k, v in terms.items()}


def run_probe(args, core, tf, shape, n_classes, train_rows, cfg):
    """--probe-iters N: N training iterations (no validation / checkpoint / config) -> JSON."""
    out = {"status": "ok", "args": vars(args), "n_iters": int(args.probe_iters), "shape": list(shape),
           "n_classes": n_classes, "versions": core.versions(), "peak_mib": None, "step_s": None,
           "step_s_mean": None, "data_wait_s": None, "steps_s": [], "waits_s": []}
    rc = 0
    pf = None
    try:
        tf.keras.utils.set_random_seed(args.seed)
        core.gpu_reset()
        model = core.AtlasMorphModel(shape, n_classes=n_classes, mean_cap=args.mean_cap)
        mean, prob, _ = D.initial_templates(train_rows, args.init_n, n_classes)
        model.set_templates(mean, prob)
        opt = tf.keras.optimizers.Adam(learning_rate=args.lr)
        step = core.make_train_step(model, opt, cfg)
        pf = D.Prefetcher(train_rows, args.batch_size, args.seed, 0, args.num_workers, labels=n_classes > 0,
                          n_classes=n_classes or None, end=int(args.probe_iters))
        for i in range(int(args.probe_iters)):
            t0 = time.time()
            imgs, labs = pf.get(i)
            t1 = time.time()
            terms, finite = step(tf.constant(imgs), None if labs is None else tf.constant(labs))
            vals = term_floats(terms)
            finite = bool(finite.numpy())
            t2 = time.time()
            out["waits_s"].append(t1 - t0)
            out["steps_s"].append(t2 - t1)
            print("probe iter %d: %.3f s (data %.3f s) loss %.6f finite %s peak %s MiB"
                  % (i + 1, t2 - t1, t1 - t0, vals["total"], finite, core.gpu_peak_mib()), flush=True)
    except Exception as e:  # noqa: BLE001  (OOM is the expected failure mode of a probe)
        out["status"] = "oom" if core.is_oom(e) else "error"
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:2000])
        rc = 4 if out["status"] == "oom" else 1
    finally:
        if pf is not None:
            pf.close()
    steps, waits = out["steps_s"], out["waits_s"]
    later = steps[1:] if len(steps) > 1 else steps
    if later:
        out["step_s"] = float(np.median(later))
        out["step_s_mean"] = float(np.mean(later))  # the statistic of the training records (window means)
        out["data_wait_s"] = float(np.median(waits[1:] if len(waits) > 1 else waits))
    out["peak_mib"] = core.gpu_peak_mib()
    d = os.path.dirname(os.path.abspath(args.probe_json))
    os.makedirs(d, exist_ok=True)
    write_json(args.probe_json, out)
    print("probe %s: step %s s (mean %s s), data %s s, peak %s MiB, GPU %s"
          % (out["status"], out["step_s"], out["step_s_mean"], out["data_wait_s"], out["peak_mib"],
             out["versions"].get("gpu_name")), flush=True)
    return rc


def main(argv=None):
    args = CFG.build_train_parser().parse_args(argv)
    err = check_args(args)
    if err:
        print(err, file=sys.stderr)
        return 2
    shape = D.parse_shape(args.shape) if args.shape else D.FULL_SHAPE
    cfg = CFG.LossConfig.from_args(args)
    n_classes = CFG.N_CLASSES if cfg.seg_weight > 0 else 0
    probe = args.probe_iters > 0

    import tensorflow as tf
    from baselines.atlasmorph import core
    try:
        visible = core.setup_device(args.device)
    except RuntimeError as e:
        print("device setup failed: %s" % e, file=sys.stderr)
        return 2
    try:
        train_rows = D.read_rows(args.export_root, "train", shape=shape, need_labels=n_classes > 0)
        val_rows = D.read_rows(args.export_root, "val", shape=shape, need_labels=True)
    except (OSError, KeyError, ValueError) as e:
        print("cannot read the export: %s" % e, file=sys.stderr)
        return 2
    if args.val_max > 0:
        val_rows = val_rows[:args.val_max]
    affine = train_rows[0]["affine"]
    spacing = tuple(float(s) for s in np.sqrt((affine[:3, :3] ** 2).sum(0)))
    if probe:
        return run_probe(args, core, tf, shape, n_classes, train_rows, cfg)

    run_dir = os.path.abspath(args.run_dir)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    cfg_path = os.path.join(run_dir, "config.json")
    resume_path = core.latest_checkpoint(ckpt_dir)
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(run_dir)
    config = {"args": vars(args), "loss_config": cfg.as_dict(), "shape": list(shape), "affine": affine.tolist(),
              "spacing": list(spacing), "n_train": len(train_rows), "n_val": len(val_rows), "n_classes": n_classes,
              "variant": "AtlasMorph-Uncond" if n_classes else "AtlasMorph-Uncond-no-Seg",
              "constants": {"enc_nf": CFG.ENC_NF, "dec_nf": CFG.DEC_NF, "int_steps": CFG.INT_STEPS,
                            "int_resolution": CFG.INT_RESOLUTION, "n_classes": CFG.N_CLASSES,
                            "logit_eps": core.LOGIT_EPS, "log_every": LOG_EVERY},
              "upstream": CFG.UPSTREAM, "papers": CFG.PAPERS, "versions": core.versions(),
              "visible_devices": visible, "repo_sha": os.environ.get("BGR_REPO_SHA"), "time": time.time()}
    if resume_path:
        if not os.path.isfile(cfg_path):
            print("%s has a checkpoint but no config.json: cannot check the settings" % run_dir, file=sys.stderr)
            return 2
        with open(cfg_path) as f:
            old_cfg = json.load(f)
        old = {k: v for k, v in old_cfg["args"].items() if k not in CFG.RESUME_IGNORE}
        new = {k: v for k, v in vars(args).items() if k not in CFG.RESUME_IGNORE}
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if diff:
            msg = "settings differ from the checkpoint run: %s" % ", ".join(
                "%s %r -> %r" % (k, old.get(k), new.get(k)) for k in diff)
            if not args.force_resume:
                print(msg + " (use --force-resume to continue anyway)", file=sys.stderr)
                return 2
            log("WARNING " + msg)
    else:
        write_json(cfg_path, config)

    tf.keras.utils.set_random_seed(args.seed)
    model = core.AtlasMorphModel(shape, n_classes=n_classes, mean_cap=args.mean_cap)
    opt = tf.keras.optimizers.Adam(learning_rate=args.lr)
    iteration = tf.Variable(0, dtype=tf.int64, trainable=False, name="iteration")
    core.ensure_optimizer_slots(opt, model.train_model.trainable_variables)
    ckpt = core.make_checkpoint(model, opt, iteration)
    mgr = core.checkpoint_manager(ckpt, run_dir)
    if resume_path:
        core.restore(ckpt, resume_path)
        opt.learning_rate = args.lr  # the current --lr (equal unless --force-resume changed it)
        log("resumed from %s at iteration %d" % (resume_path, int(iteration.numpy())))
        log.record({"type": "resume", "iteration": int(iteration.numpy()), "checkpoint": resume_path,
                    "time": time.time()})
    else:
        t0 = time.time()
        mean, prob, n_used = D.initial_templates(train_rows, args.init_n, n_classes)
        model.set_templates(mean, prob)
        save_nii(mean, affine, os.path.join(run_dir, "initial_atlas.nii.gz"))
        if prob is not None:
            save_nii(np.argmax(prob, -1), affine, os.path.join(run_dir, "initial_atlas_seg.nii.gz"), np.uint8)
        log("initial templates = mean image%s of the first %d training cases (%.0f s)"
            % (" + label frequencies" if prob is not None else "", n_used, time.time() - t0))
        del mean, prob

    total = int(args.iters)
    state = {"saved_at": int(iteration.numpy()) if resume_path else None}

    def save():
        it = int(iteration.numpy())
        mgr.save(checkpoint_number=it)
        state["saved_at"] = it

    def finish():
        save_nii(model.template(), affine, os.path.join(run_dir, "atlas_final.nii.gz"))
        if model.seg_layer is not None:
            save_nii(np.argmax(model.seg_prob(), -1), affine, os.path.join(run_dir, "atlas_seg_final.nii.gz"),
                     np.uint8)
        write_json(os.path.join(run_dir, "done.json"), {"iteration": int(iteration.numpy()), "time": time.time()})
        log("done: %d iterations" % int(iteration.numpy()))

    start = int(iteration.numpy())
    if start >= total:
        if state["saved_at"] != start:
            save()
        finish()
        return 0
    val = D.load_val(val_rows, CFG.N_CLASSES)
    step = core.make_train_step(model, opt, cfg)
    log("train %d / val %d images, grid %s, iterations %d -> %d, batch %d, %s, %s, devices %s"
        % (len(train_rows), len(val), "x".join(map(str, shape)), start, total, args.batch_size,
           config["variant"], cfg, visible))
    pf = D.Prefetcher(train_rows, args.batch_size, args.seed, start, args.num_workers, labels=n_classes > 0,
                      n_classes=n_classes or None, end=total)
    t_start = time.time()
    win = {"n": 0, "step": 0.0, "wait": 0.0}
    win.update((k, 0.0) for k in TERMS)
    try:
        while True:
            it = int(iteration.numpy())
            if it >= total:
                break
            if args.max_iters and it >= args.max_iters:
                if state["saved_at"] != it:
                    save()
                log("stopped at --max-iters %d (checkpoint saved)" % args.max_iters)
                return 0
            t0 = time.time()
            imgs, labs = pf.get(it)
            t1 = time.time()
            terms, finite = step(tf.constant(imgs), None if labs is None else tf.constant(labs))
            vals = term_floats(terms)
            finite = bool(finite.numpy())
            t2 = time.time()
            if not finite:
                rec = {"type": "nonfinite", "iteration": it + 1, "time": time.time()}
                rec.update(vals)
                log.record(rec)
                log("non-finite loss or gradient at iteration %d (%s): no update applied, nothing saved, exit 1"
                    % (it + 1, vals))
                return 1
            iteration.assign_add(1)
            it += 1
            win["n"] += 1
            win["step"] += t2 - t1
            win["wait"] += t1 - t0
            for k in TERMS:
                win[k] += vals.get(k, 0.0)
            if it % LOG_EVERY == 0 or it == total:
                n = win["n"]
                rec = {"type": "train", "iteration": it, "step_s": win["step"] / n, "data_wait_s": win["wait"] / n,
                       "gpu_peak_mib": core.gpu_peak_mib(), "elapsed_h": (time.time() - t_start) / 3600.0}
                for k in TERMS:
                    rec[k] = win[k] / n if (k != "seg" or n_classes) else None
                log.record(rec)
                log("iter %d/%d total %.6f image %.6f seg %s mean %.3g grad %.4g  step %.2f s data %.2f s  peak %s MiB"
                    % (it, total, rec["total"], rec["image"], "-" if rec["seg"] is None else "%.5f" % rec["seg"],
                       rec["mean"], rec["grad"], rec["step_s"], rec["data_wait_s"],
                       None if rec["gpu_peak_mib"] is None else int(rec["gpu_peak_mib"])))
                win = {"n": 0, "step": 0.0, "wait": 0.0}
                win.update((k, 0.0) for k in TERMS)
            if it % args.val_every == 0 or it == total:
                tv = time.time()
                res = validate(core, model, val, spacing)
                res.update(type="val", iteration=it, val_s=time.time() - tv)
                log.record(res)
                log("val @ %d: Dice %s NCC %.5f MSE %.6f fold %.4f %% |fwd| %.3f mm (%.0f s)"
                    % (it, "-" if res["dice"] is None else "%.5f" % res["dice"], res["ncc"], res["mse"],
                       res["fold_pct"], res["fwd_mm_mean"], res["val_s"]))
                os.makedirs(os.path.join(run_dir, "atlas"), exist_ok=True)
                save_nii(model.template(), affine, os.path.join(run_dir, "atlas", "atlas_iter_%07d.nii.gz" % it))
            if it % args.ckpt_every == 0 or it == total:
                save()
            if args.max_hours and (time.time() - t_start) > args.max_hours * 3600.0 and it < total:
                if state["saved_at"] != it:
                    save()
                log("stopped after --max-hours %.2f at iteration %d: resubmit the identical command"
                    % (args.max_hours, it))
                return 3
    finally:
        pf.close()
    if state["saved_at"] != int(iteration.numpy()):
        save()
    finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
