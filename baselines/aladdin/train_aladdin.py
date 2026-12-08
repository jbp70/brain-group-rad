"""Train Aladdin (Ding & Niethammer, CVPR 2022) with a learned atlas on the npy export (LUMIR).

Strongest published configuration (paper Table 2 row K: learned atlas, NCC, image-space pair
loss on, atlas-space pair loss off; Appx. D.2 hyper-parameters): Adam lr 1e-4, batch 2,
bending energy 1000, similarity 0.3, image-space pair 0.15, atlas SGD lr 1e4, atlas smoothness
0.1, 7 integration steps, seed 2021 (cudnn deterministic). The paper's 500 epochs of 354 images
(177 iterations each) are mapped to 500 atlas periods of K = 177 iterations (88,500 iterations,
500 atlas updates); validation (upstream protocol on the LUMIR val set, train18 labels) and the
best checkpoint every 10 atlas updates. Constant learning rate (as the released code).

Outputs in --run-dir: config.json, initial_atlas.npy/.nii.gz, metrics.jsonl, atlas/
atlas_update_XXXX.nii.gz (every validation), ckpt/last.pt, ckpt/best.pt, atlas_final.nii.gz and
done.json at the end. A run resumes from ckpt/last.pt (same settings required unless
--force-resume). Exit codes: 0 done (or stopped by --max-iters), 2 bad arguments / config
mismatch, 3 --max-hours reached (resubmit the identical command), 4 probe OOM, 1 other errors.

    python baselines/aladdin/train_aladdin.py --export-root $PROJ/data/npy_v3 --run-dir RUN
    python baselines/aladdin/train_aladdin.py ... --probe-iters 10 --probe-json P.json   # memory probe
"""
import argparse
import json
import os
import platform
import sys
import time

import nibabel as nib
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from baselines.aladdin import core  # noqa: E402
from baselines.aladdin import data as D  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import UPSTREAM_COMMIT  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import utils as U  # noqa: E402

# Settings that may change between a run and its resumption.
RESUME_IGNORE = ("export_root", "run_dir", "max_iters", "max_hours", "num_workers", "force_resume",
                 "probe_iters", "probe_json", "device")
LOG_EVERY = 25


def str2bool(s):
    v = str(s).strip().lower()
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true or false, got %r" % s)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--export-root", required=True, help="npy export (export_manifest.csv)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--sim-loss", default="NCC", choices=["NCC", "LNCC", "SSD"])
    p.add_argument("--sim-factor", type=float, default=0.3)
    p.add_argument("--reg-factor", type=float, default=1000.0)
    p.add_argument("--image-pair-sim-factor", type=float, default=0.15)
    p.add_argument("--atlas-pair-sim-factor", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--atlas-lr", type=float, default=1e4)
    p.add_argument("--atlas-smooth", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=2, help="even, >= 2")
    p.add_argument("--iters-per-atlas-update", type=int, default=177)
    p.add_argument("--atlas-updates", type=int, default=500)
    p.add_argument("--val-every-updates", type=int, default=10)
    p.add_argument("--ckpt-every-updates", type=int, default=10)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--deterministic", type=str2bool, default=True,
                   help="true: cudnn.deterministic, benchmark off; false: benchmark on")
    p.add_argument("--amp", action="store_true", help="network body under fp16 autocast (fallback)")
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (fallback)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--init-atlas-max", type=int, default=0, help="0 = mean of all training images")
    p.add_argument("--max-iters", type=int, default=0, help="stop (and save) at this iteration")
    p.add_argument("--max-hours", type=float, default=0.0,
                   help="save and exit 3 at the first atlas update after this many hours")
    p.add_argument("--probe-iters", type=int, default=0, help="memory/speed probe: N iterations only")
    p.add_argument("--probe-json", default=None)
    p.add_argument("--val-max", type=int, default=0, help="0 = all validation images")
    p.add_argument("--force-resume", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--shape", default=None, help=argparse.SUPPRESS)  # test override, e.g. 32x48x32
    return p


class Logger(object):
    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, "metrics.jsonl")

    def __call__(self, msg):
        print(msg, flush=True)

    def record(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def versions():
    v = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
         "nibabel": nib.__version__, "cuda": torch.version.cuda,
         "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        v.update(gpu_name=props.name, gpu_total_mib=props.total_memory / 2.0 ** 20)
    return v


def gpu_peak(device):
    if device.type != "cuda":
        return None, None
    return torch.cuda.max_memory_allocated() / 2.0 ** 20, torch.cuda.max_memory_reserved() / 2.0 ** 20


def save_nii(arr, affine, path):
    nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), affine), path)


def seed_everything(seed, deterministic):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def train_step(model, atlas_state, imgs, cfg, adam, scaler, amp):
    """One iteration. Returns (finite, parts dict of floats, loss scale used)."""
    adam.zero_grad()
    parts = core.train_losses(model, atlas_state.atlas, imgs, cfg, amp=amp)
    loss = parts["loss"]
    scale = float(scaler.get_scale()) if amp else 1.0
    if amp:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    g = atlas_state.atlas.grad
    finite = bool(torch.isfinite(loss.detach()).item()) and (g is None or bool(torch.isfinite(g).all().item()))
    if amp:
        scaler.step(adam)
        scaler.update()
        if float(scaler.get_scale()) < scale:  # scaler skipped the step (inf/nan gradients)
            finite = False
    elif finite:
        adam.step()
    if finite:
        atlas_state.accumulate(scale)
    else:
        atlas_state.discard()
    if imgs.is_cuda:
        torch.cuda.synchronize()
    return finite, {k: float(v.detach()) for k, v in parts.items()}, scale


def validate(model, atlas, val, device, amp, n_class=core.N_CLASS):
    """Upstream validation: atlas seg = mean over val images of the one-hot labels pulled into
    atlas space (Bilinear(onehot_j, neg_j + id)); Dice_j = 1 - DiceLossMultiClass(no_bg)(onehot_j,
    Bilinear(atlas_seg, pos_j + id)). Also global NCC(warped atlas, image_j) and fwd folding %."""
    id_map = model.id_transform[None]
    dice_loss = U.DiceLossMultiClass(n_class=n_class, weight_type="Uniform", no_bg=True)
    ncc_loss = U.NCCLoss()
    tmp = None
    with torch.no_grad():
        for img, lab, _ in val:
            x = img[None].to(device)
            _, neg = core.fields(model, atlas, x, amp)
            w = core.BORDER(core.onehot(lab, n_class, device), neg + id_map)
            tmp = w if tmp is None else tmp + w
            del w, neg
        atlas_seg = tmp / len(val)
        del tmp
        dice, ncc, fold = [], [], []
        for img, lab, _ in val:
            x = img[None].to(device)
            pos, neg = core.fields(model, atlas, x, amp)
            pos_def = pos + id_map
            ws = core.BORDER(atlas_seg, pos_def)
            dice.append(float(1.0 - dice_loss(core.onehot(lab, n_class, device), ws)))
            ncc.append(float(1.0 - ncc_loss(core.BORDER(atlas.detach(), pos_def), x)))
            fold.append(core.fold_pct(neg))
            del pos, neg, pos_def, ws
    return {"dice": float(np.mean(dice)), "ncc": float(np.mean(ncc)), "fold_pct": float(np.mean(fold)),
            "fold_pct_max": float(np.max(fold)), "n": len(val)}


def run_probe(args, model, atlas_state, rows, cfg, adam, scaler, device, config):
    """--probe-iters N: N training iterations (no atlas update / val / ckpt) -> JSON."""
    out = {"status": "ok", "config": config["args"], "n_iters": int(args.probe_iters), "versions": versions(),
           "step_s": None, "data_wait_s": None, "peak_allocated_mib": None, "peak_reserved_mib": None}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rc = 0
    steps, waits = [], []
    try:
        loader, _ = D.train_loader(rows, args.batch_size, args.seed, {"epoch": 0, "batch": 0},
                                   args.num_workers, device.type == "cuda")
        it = iter(loader)
        for i in range(int(args.probe_iters)):
            t0 = time.time()
            imgs = next(it).to(device, non_blocking=True)
            t1 = time.time()
            finite, parts, _ = train_step(model, atlas_state, imgs, cfg, adam, scaler, args.amp)
            t2 = time.time()
            waits.append(t1 - t0)
            steps.append(t2 - t1)
            print("probe iter %d: %.3f s (data %.3f s) loss %.5f finite %s"
                  % (i + 1, t2 - t1, t1 - t0, parts["loss"], finite), flush=True)
        del loader, it
    except Exception as e:  # noqa: BLE001  (OOM is the expected failure mode of a probe)
        out["status"] = "oom" if core.is_oom(e) else "error"
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:2000])
        rc = 4 if out["status"] == "oom" else 1
    later = steps[1:] if len(steps) > 1 else steps
    if later:
        out["step_s"] = float(np.median(later))
        out["data_wait_s"] = float(np.median(waits[1:] if len(waits) > 1 else waits))
    out["steps_s"] = steps
    out["peak_allocated_mib"], out["peak_reserved_mib"] = gpu_peak(device)
    if args.probe_json:
        d = os.path.dirname(os.path.abspath(args.probe_json))
        os.makedirs(d, exist_ok=True)
        with open(args.probe_json, "w") as f:
            json.dump(out, f, indent=2)
    print("probe %s: step %s s, peak allocated %s MiB, reserved %s MiB"
          % (out["status"], out["step_s"], out["peak_allocated_mib"], out["peak_reserved_mib"]), flush=True)
    return rc


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.batch_size < 2 or args.batch_size % 2:
        print("--batch-size must be even and >= 2", file=sys.stderr)
        return 2
    for name in ("iters_per_atlas_update", "atlas_updates", "val_every_updates", "ckpt_every_updates"):
        if getattr(args, name) < 1:
            print("--%s must be >= 1" % name.replace("_", "-"), file=sys.stderr)
            return 2
    if args.probe_iters > 0 and not args.probe_json:
        print("--probe-iters needs --probe-json", file=sys.stderr)
        return 2
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available (use --device cpu)", file=sys.stderr)
        return 2
    if args.amp and device.type != "cuda":
        print("--amp needs a CUDA device", file=sys.stderr)
        return 2
    shape = D.parse_shape(args.shape) if args.shape else D.FULL_SHAPE
    seed_everything(args.seed, args.deterministic)
    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(os.path.join(run_dir, "ckpt"), exist_ok=True)
    log = Logger(run_dir)
    probe = args.probe_iters > 0

    train_rows = D.read_rows(args.export_root, "train", shape=shape)
    val_rows = D.read_rows(args.export_root, "val", shape=shape, need_labels=True)
    if args.val_max > 0:
        val_rows = val_rows[:args.val_max]
    if len(train_rows) < args.batch_size:
        print("%d training images < batch size" % len(train_rows), file=sys.stderr)
        return 2
    affine = train_rows[0]["affine"]
    cfg = core.LossConfig(args.sim_loss, args.sim_factor, args.reg_factor, args.image_pair_sim_factor,
                          args.atlas_pair_sim_factor)
    k = int(args.iters_per_atlas_update)
    total = k * int(args.atlas_updates)
    config = {"args": vars(args), "loss_config": cfg.as_dict(), "shape": list(shape), "affine": affine.tolist(),
              "n_train": len(train_rows), "n_val": len(val_rows), "total_iterations": total,
              "upstream": {"url": "https://github.com/uncbiag/Aladdin", "commit": UPSTREAM_COMMIT},
              "repo_sha": os.environ.get("BGR_REPO_SHA"), "versions": versions(), "int_steps": 7}
    last_path = os.path.join(run_dir, "ckpt", "last.pt")
    best_path = os.path.join(run_dir, "ckpt", "best.pt")
    resume = (not probe) and os.path.isfile(last_path)

    ck = None
    if resume:
        ck = core.load_ckpt(last_path)
        old = {kk: v for kk, v in ck["config"]["args"].items() if kk not in RESUME_IGNORE}
        new = {kk: v for kk, v in vars(args).items() if kk not in RESUME_IGNORE}
        diff = sorted(kk for kk in set(old) | set(new) if old.get(kk) != new.get(kk))
        if diff:
            msg = "settings differ from the checkpoint: %s" % ", ".join(
                "%s %r -> %r" % (kk, old.get(kk), new.get(kk)) for kk in diff)
            if not args.force_resume:
                print(msg + " (use --force-resume to continue anyway)", file=sys.stderr)
                return 2
            log("WARNING " + msg)
    elif not probe:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    # initial atlas: plain mean of the training images (cached in the run dir)
    init_path = os.path.join(run_dir, "initial_atlas.npy")
    if ck is not None:
        init = np.zeros(shape, np.float32)
    elif os.path.isfile(init_path):
        init = np.load(init_path)
        if init.shape != tuple(shape):
            print("%s has shape %s, expected %s" % (init_path, init.shape, shape), file=sys.stderr)
            return 2
        log("initial atlas loaded from %s" % init_path)
    else:
        t0 = time.time()
        init = D.mean_image([r["image"] for r in train_rows], args.init_atlas_max, args.num_workers)
        np.save(init_path + ".tmp.npy", init)
        os.replace(init_path + ".tmp.npy", init_path)
        save_nii(init, affine, os.path.join(run_dir, "initial_atlas.nii.gz"))
        log("initial atlas = mean of %d training images (%.0f s)"
            % (args.init_atlas_max if args.init_atlas_max > 0 else len(train_rows), time.time() - t0))

    model = core.build_model(shape, device, int_steps=7, grad_ckpt=args.grad_ckpt)
    model.train()
    adam = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = core.grad_scaler(args.amp)
    atlas_state = core.AtlasState(init, args.atlas_lr, device)
    state = {"iteration": 0, "atlas_updates": 0, "sampler": {"epoch": 0, "batch": 0},
             "best_score": None, "best_iteration": None}
    if ck is not None:
        model.load_state_dict(ck["model"])
        adam.load_state_dict(ck["adam"])
        scaler.load_state_dict(ck["scaler"])
        atlas_state.load_state_dict(ck["atlas"])
        for kk in state:
            state[kk] = ck[kk]
        core.set_rng_state(ck["rng"])
        log("resumed from %s at iteration %d (%d atlas updates)" % (last_path, state["iteration"],
                                                                     state["atlas_updates"]))
        log.record({"type": "resume", "iteration": state["iteration"], "time": time.time()})
        del ck

    if probe:
        return run_probe(args, model, atlas_state, train_rows, cfg, adam, scaler, device, config)

    val = D.load_val(val_rows)
    log("train %d / val %d images, grid %s, %d iterations (%d atlas updates of %d), device %s, amp %s, "
        "grad ckpt %s" % (len(train_rows), len(val), "x".join(map(str, shape)), total, args.atlas_updates, k,
                          device, args.amp, args.grad_ckpt))

    def snapshot():
        return {"model": model.state_dict(), "adam": adam.state_dict(), "scaler": scaler.state_dict(),
                "atlas": atlas_state.state_dict(), "iteration": state["iteration"],
                "atlas_updates": state["atlas_updates"], "sampler": dict(state["sampler"]),
                "best_score": state["best_score"], "best_iteration": state["best_iteration"],
                "rng": core.rng_state(), "config": config, "shape": list(shape), "affine": affine.tolist(),
                "loss_config": cfg.as_dict(), "amp": bool(args.amp), "int_steps": 7,
                "upstream_commit": UPSTREAM_COMMIT}

    def finish():
        save_nii(atlas_state.numpy(), affine, os.path.join(run_dir, "atlas_final.nii.gz"))
        with open(os.path.join(run_dir, "done.json"), "w") as f:
            json.dump({"iteration": state["iteration"], "atlas_updates": state["atlas_updates"],
                       "best_score": state["best_score"], "best_iteration": state["best_iteration"],
                       "time": time.time()}, f, indent=2)
        log("done: %d iterations, best val Dice %s at iteration %s"
            % (state["iteration"], state["best_score"], state["best_iteration"]))

    if state["iteration"] >= total:
        finish()
        return 0

    loader, sampler = D.train_loader(train_rows, args.batch_size, args.seed, state["sampler"],
                                     args.num_workers, device.type == "cuda")
    data_iter = iter(loader)
    t_start = time.time()
    win = {"n": 0, "step": 0.0, "wait": 0.0, "nonfinite": 0, "loss": 0.0, "sim": 0.0, "reg": 0.0,
           "pair_img": 0.0, "pair_atlas": 0.0}
    saved_at = None
    while state["iteration"] < total:
        if args.max_iters and state["iteration"] >= args.max_iters:
            if saved_at != state["iteration"]:
                core.save_ckpt(last_path, snapshot())
            log("stopped at --max-iters %d (checkpoint saved)" % args.max_iters)
            return 0
        t0 = time.time()
        imgs = next(data_iter).to(device, non_blocking=True)
        t1 = time.time()
        finite, parts, scale = train_step(model, atlas_state, imgs, cfg, adam, scaler, args.amp)
        t2 = time.time()
        state["sampler"] = sampler.advance(state["sampler"])
        state["iteration"] += 1
        it = state["iteration"]
        win["n"] += 1
        win["step"] += t2 - t1
        win["wait"] += t1 - t0
        if finite:
            for kk in ("loss", "sim", "reg", "pair_img", "pair_atlas"):
                win[kk] += parts[kk]
        else:
            win["nonfinite"] += 1
        if it % LOG_EVERY == 0 or it == total:
            nf = max(win["n"] - win["nonfinite"], 1)
            alloc, resv = gpu_peak(device)
            rec = {"type": "train", "iteration": it, "step_s": win["step"] / win["n"],
                   "data_wait_s": win["wait"] / win["n"], "nonfinite": win["nonfinite"], "loss_scale": scale,
                   "gpu_peak_allocated_mib": alloc, "gpu_peak_reserved_mib": resv,
                   "elapsed_h": (time.time() - t_start) / 3600.0}
            for kk in ("loss", "sim", "reg", "pair_img", "pair_atlas"):
                rec[kk] = win[kk] / nf
            log.record(rec)
            log("iter %d/%d loss %.5f sim %.5f reg %.6f pair %.5f  step %.2f s data %.2f s  nonfinite %d  "
                "peak %s MiB" % (it, total, rec["loss"], rec["sim"], rec["reg"], rec["pair_img"], rec["step_s"],
                                 rec["data_wait_s"], rec["nonfinite"], None if alloc is None else int(alloc)))
            win = dict.fromkeys(win, 0.0)
            win["n"] = win["nonfinite"] = 0
        if it % k:
            continue
        # ---- atlas update (once per period of K iterations)
        st = atlas_state.update(args.atlas_smooth, k)
        state["atlas_updates"] += 1
        nu = state["atlas_updates"]
        st.update(type="atlas", iteration=it, atlas_update=nu)
        log.record(st)
        improved = False
        if nu % args.val_every_updates == 0:
            tv = time.time()
            res = validate(model, atlas_state.atlas, val, device, args.amp)
            res.update(type="val", iteration=it, atlas_update=nu, val_s=time.time() - tv)
            if state["best_score"] is None or res["dice"] > state["best_score"]:
                state["best_score"], state["best_iteration"] = res["dice"], it
                improved = True
            res["best_dice"] = state["best_score"]
            log.record(res)
            log("val @ update %d: Dice %.5f NCC %.5f fold %.4f %% (best %.5f @ %d, %.0f s)"
                % (nu, res["dice"], res["ncc"], res["fold_pct"], state["best_score"], state["best_iteration"],
                   res["val_s"]))
            os.makedirs(os.path.join(run_dir, "atlas"), exist_ok=True)
            save_nii(atlas_state.numpy(), affine, os.path.join(run_dir, "atlas", "atlas_update_%04d.nii.gz" % nu))
        if improved:
            core.save_ckpt(best_path, snapshot())
        if nu % args.ckpt_every_updates == 0 or it == total:
            core.save_ckpt(last_path, snapshot())
            saved_at = it
        if args.max_hours and (time.time() - t_start) > args.max_hours * 3600.0 and it < total:
            if saved_at != it:
                core.save_ckpt(last_path, snapshot())
            log("stopped after --max-hours %.2f at iteration %d: resubmit the identical command" % (args.max_hours, it))
            return 3
    if saved_at != state["iteration"]:
        core.save_ckpt(last_path, snapshot())
    finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
