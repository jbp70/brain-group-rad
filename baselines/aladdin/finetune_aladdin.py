"""Test-time fine-tuning of a trained Aladdin model (network + learned atlas) on one test group.

Protocol of the MultiMorph paper for its Aladdin baseline ("1,500 finetuning iterations per
population subgroup to estimate a group atlas at test-time"): start from a train_aladdin.py
checkpoint (network weights, Adam state and learned atlas), run the SAME training iteration
(core.train_losses: NCC sim + bending energy + image-space pair loss, weights of the source run)
on batches drawn from the test group only, and update the atlas once per period of K iterations
(atlas SGD lr and smoothness of the source run). Defaults: 1,500 iterations, K = 25 (60 atlas
updates), network lr / batch size / determinism / AMP of the source run, Adam state continued.

Images only: subjects are the folders of --processed-dir with an image.nii.gz (optional
--subjects-file); no label file is ever opened (nothing is validated against labels). The whole
group is loaded into host RAM once (101 Mindboggle images ~2.8 GB). Label-free monitoring every
--monitor-every-updates atlas updates (and before the first iteration) on the first
--monitor-max subjects: global NCC(warped atlas, image), folding % and mean |displacement|.

Outputs in --out (refused when it exists and is not empty): config.json, subjects.txt,
metrics.jsonl (train / atlas / monitor records), atlas/atlas_update_XXXX.nii.gz (monitor points,
0000 = source atlas), ckpt/last.pt (same layout as a train_aladdin.py checkpoint plus a
'finetune' record; predict_aladdin.py --ckpt accepts it unchanged), atlas_final.nii.gz, done.json.

    python baselines/aladdin/finetune_aladdin.py --ckpt RUN/ckpt/last.pt \\
        --processed-dir .../data/processed/mindboggle --out FT_RUN [--iters 1500] [--device cuda]
Exit status: 0 done, 2 bad arguments / input (grid, shape, existing output, no subjects), 1 other.
"""
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from baselines.aladdin import convert as C  # noqa: E402
from baselines.aladdin import core  # noqa: E402
from baselines.aladdin import data as D  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import UPSTREAM_COMMIT  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import utils as U  # noqa: E402
from baselines.aladdin.train_aladdin import (Logger, gpu_peak, save_nii, seed_everything, str2bool,  # noqa: E402
                                             train_step, versions)

LOG_EVERY = 25
IMAGE_FILE = "image.nii.gz"


class InputError(ValueError):
    """Bad input (main returns exit status 2)."""


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, help="source checkpoint of train_aladdin.py (e.g. ckpt/last.pt)")
    p.add_argument("--processed-dir", required=True, help="folders <subject>/image.nii.gz (one test group)")
    p.add_argument("--out", required=True, help="fine-tune run folder (must not exist or be empty)")
    p.add_argument("--subjects-file", default=None, help="optional list of subject folder names")
    p.add_argument("--max-subjects", type=int, default=0, help="first N subjects only (smoke; 0 = all)")
    p.add_argument("--iters", type=int, default=1500, help="fine-tuning iterations (multiple of K)")
    p.add_argument("--iters-per-atlas-update", type=int, default=25, help="K: one atlas update every K iterations")
    p.add_argument("--adam-state", choices=("reuse", "fresh"), default="reuse",
                   help="reuse = continue the source run's Adam moments (and AMP scaler); fresh = new Adam")
    # None = value of the source run
    p.add_argument("--lr", type=float, default=None, help="network Adam lr (default: source run, 1e-4)")
    p.add_argument("--atlas-lr", type=float, default=None)
    p.add_argument("--atlas-smooth", type=float, default=None)
    p.add_argument("--sim-loss", default=None, choices=["NCC", "LNCC", "SSD"])
    p.add_argument("--sim-factor", type=float, default=None)
    p.add_argument("--reg-factor", type=float, default=None)
    p.add_argument("--image-pair-sim-factor", type=float, default=None)
    p.add_argument("--atlas-pair-sim-factor", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="even, >= 2 (default: source run)")
    p.add_argument("--deterministic", type=str2bool, default=None, help="default: source run")
    p.add_argument("--amp", type=str2bool, default=None, help="default: source run")
    p.add_argument("--grad-ckpt", type=str2bool, default=None, help="default: source run")
    p.add_argument("--seed", type=int, default=2021, help="batch order of the test group")
    p.add_argument("--monitor-every-updates", type=int, default=10, help="0 = no monitoring")
    p.add_argument("--monitor-max", type=int, default=16, help="monitored subjects (first N; 0 = all)")
    p.add_argument("--device", default="cuda")
    return p


# ------------------------------------------------------------------ data (images only)
def find_group(processed_dir, subjects_file=None):
    """Sorted folders of ``processed_dir`` with an image.nii.gz (optional list of folder names,
    ``<name>`` or ``<name>_T1w``, same rule as predict_aladdin.find_subjects). Returns a list of
    dicts (dir, image). Only image.nii.gz paths are looked at."""
    dirs = sorted(d for d in os.listdir(processed_dir)
                  if os.path.isfile(os.path.join(processed_dir, d, IMAGE_FILE)))
    if subjects_file:
        with open(subjects_file) as f:
            want = [ln.strip() for ln in f if ln.strip()]
        keep = []
        for w in want:
            m = [d for d in dirs if d == w or d == w + "_T1w"]
            if not m:
                raise InputError("subject %s not in %s" % (w, processed_dir))
            keep.append(m[0])
        dirs = keep
    return [{"dir": d, "image": os.path.join(processed_dir, d, IMAGE_FILE)} for d in dirs]


def load_group(subs, shape):
    """Images of ``subs`` -> (list of float32 [X, Y, Z] arrays, affine of the first subject, stats).
    Every image must have the grid ``shape`` and the first subject's affine."""
    imgs, affine = [], None
    lo, hi, tot = np.inf, -np.inf, 0.0
    for s in subs:
        if os.path.basename(s["image"]).startswith("labels"):
            raise InputError("refusing to read a label file: %s" % s["image"])
        im = nib.load(s["image"])
        if tuple(im.shape[:3]) != tuple(shape) or int(np.prod(im.shape)) != int(np.prod(shape)):
            raise InputError("%s: grid %s != checkpoint grid %s" % (s["image"], tuple(im.shape), tuple(shape)))
        aff = np.asarray(im.affine, np.float64)
        if affine is None:
            affine = aff
        elif not np.allclose(aff, affine, atol=1e-4):
            raise InputError("%s: affine differs from the first subject" % s["image"])
        a = np.ascontiguousarray(np.asarray(im.dataobj, np.float32).reshape(shape))
        if not np.isfinite(a).all():
            raise InputError("%s: non-finite voxels" % s["image"])
        lo, hi, tot = min(lo, float(a.min())), max(hi, float(a.max())), tot + float(a.mean())
        imgs.append(a)
    return imgs, affine, {"min": lo, "max": hi, "mean_of_means": tot / max(len(imgs), 1)}


# ------------------------------------------------------------------ settings
def resolve(args, ck):
    """Fine-tune settings: CLI value, else the source run's. Returns (settings dict, LossConfig)."""
    src = dict((ck.get("config") or {}).get("args") or {})
    lc = dict(ck.get("loss_config") or core.LossConfig().as_dict())

    def pick(name, default):
        v = getattr(args, name)
        if v is not None:
            return v
        return src.get(name, default)

    st = {"lr": float(pick("lr", 1e-4)), "atlas_lr": float(pick("atlas_lr", 1e4)),
          "atlas_smooth": float(pick("atlas_smooth", 0.1)), "batch_size": int(pick("batch_size", 2)),
          "deterministic": bool(pick("deterministic", True)),
          "amp": bool(args.amp if args.amp is not None else ck.get("amp", src.get("amp", False))),
          "grad_ckpt": bool(pick("grad_ckpt", False)), "int_steps": int(ck.get("int_steps", 7))}
    for k in ("sim_loss", "sim_factor", "reg_factor", "image_pair_sim_factor", "atlas_pair_sim_factor"):
        if getattr(args, k) is not None:
            lc[k] = getattr(args, k)
    cfg = core.LossConfig(lc["sim_loss"], lc["sim_factor"], lc["reg_factor"], lc["image_pair_sim_factor"],
                          lc["atlas_pair_sim_factor"])
    return st, cfg


def monitor(model, atlas, imgs, device, amp):
    """Label-free fit of the current model + atlas on ``imgs``: global NCC(Bilinear(atlas, pos +
    id), image), fwd folding % (from neg) and mean |neg| displacement in voxels."""
    ncc_loss = U.NCCLoss()
    id_map = model.id_transform[None]
    was_training = model.training
    model.eval()
    ncc, fold, disp = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for a in imgs:
            x = torch.from_numpy(a)[None, None].to(device)
            pos, neg = core.fields(model, atlas, x, amp)
            ncc.append(float(1.0 - ncc_loss(core.BORDER(atlas.detach(), pos + id_map), x)))
            fold.append(core.fold_pct(neg))
            v = C.flow_to_vox(neg.cpu().numpy())
            disp.append(float(np.sqrt((v.astype(np.float64) ** 2).sum(-1)).mean()))
            del x, pos, neg
    if was_training:
        model.train()
    return {"ncc": float(np.mean(ncc)), "ncc_min": float(np.min(ncc)), "fold_pct": float(np.mean(fold)),
            "fold_pct_max": float(np.max(fold)), "disp_mean_vox": float(np.mean(disp)), "n": len(imgs),
            "monitor_s": time.time() - t0}


# ------------------------------------------------------------------ main
def main(argv=None):
    args = build_parser().parse_args(argv)
    def log(*m):
        print(*m, flush=True)

    k = int(args.iters_per_atlas_update)
    if k < 1 or args.iters < 0 or args.iters % k:
        print("--iters must be >= 0 and a multiple of --iters-per-atlas-update (>= 1)", file=sys.stderr)
        return 2
    if args.monitor_every_updates < 0 or args.monitor_max < 0 or args.max_subjects < 0:
        print("--monitor-every-updates, --monitor-max and --max-subjects must be >= 0", file=sys.stderr)
        return 2
    out = os.path.abspath(args.out)
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        print("%s exists and is not empty: refusing to overwrite (use a new --out)" % out, file=sys.stderr)
        return 2
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available (use --device cpu)", file=sys.stderr)
        return 2
    if not os.path.isfile(args.ckpt):
        print("missing checkpoint %s" % args.ckpt, file=sys.stderr)
        return 2
    ck = core.load_ckpt(args.ckpt)
    st, cfg = resolve(args, ck)
    if st["batch_size"] < 2 or st["batch_size"] % 2:
        print("batch size must be even and >= 2, got %d" % st["batch_size"], file=sys.stderr)
        return 2
    if st["amp"] and device.type != "cuda":
        log("WARNING: AMP of the source run ignored on %s" % device)
        st["amp"] = False
    shape = tuple(int(s) for s in ck["shape"])
    try:
        subs = find_group(args.processed_dir, args.subjects_file)
        if args.max_subjects:
            subs = subs[:args.max_subjects]
        if len(subs) < st["batch_size"]:
            raise InputError("%d subjects < batch size %d" % (len(subs), st["batch_size"]))
        t0 = time.time()
        imgs, affine, istats = load_group(subs, shape)
    except (InputError, OSError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    log("group %d subjects from %s loaded in %.0f s (intensity min %.3g max %.3g)"
        % (len(subs), args.processed_dir, time.time() - t0, istats["min"], istats["max"]))

    seed_everything(args.seed, st["deterministic"])
    os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
    logger = Logger(out)
    src_atlas = ck["atlas"]["atlas"].detach().float()
    while src_atlas.dim() < 5:
        src_atlas = src_atlas[None]
    if tuple(src_atlas.shape[2:]) != shape:
        print("checkpoint atlas grid %s != checkpoint shape %s" % (tuple(src_atlas.shape[2:]), shape),
              file=sys.stderr)
        return 2
    model = core.build_model(shape, device, int_steps=st["int_steps"], grad_ckpt=st["grad_ckpt"])
    model.load_state_dict(ck["model"])
    model.train()
    adam = torch.optim.Adam(model.parameters(), lr=st["lr"])
    scaler = core.grad_scaler(st["amp"])
    if args.adam_state == "reuse":
        adam.load_state_dict(ck["adam"])
        if st["amp"] and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
    for g in adam.param_groups:  # load_state_dict restores the source lr; use the fine-tune lr
        g["lr"] = st["lr"]
    atlas_state = core.AtlasState(src_atlas[0, 0].numpy(), st["atlas_lr"], device)
    src_n_accum = int(ck["atlas"].get("n_accum", 0))
    finetune = {"source_ckpt": os.path.abspath(args.ckpt), "source_iteration": ck.get("iteration"),
                "source_atlas_updates": ck.get("atlas_updates"),
                "source_discarded_atlas_accum_iters": src_n_accum, "processed_dir": os.path.abspath(args.processed_dir),
                "subjects_file": args.subjects_file, "subjects": [s["dir"] for s in subs], "n_subjects": len(subs),
                "iters": int(args.iters), "iters_per_atlas_update": k, "adam_state": args.adam_state,
                "settings": st, "seed": int(args.seed), "inputs": "images only (image.nii.gz), no labels",
                "source_affine": ck.get("affine")}
    config = {"args": vars(args), "finetune": finetune, "loss_config": cfg.as_dict(), "shape": list(shape),
              "affine": affine.tolist(), "image_stats": istats, "source_config": ck.get("config"),
              "upstream": {"url": "https://github.com/uncbiag/Aladdin", "commit": UPSTREAM_COMMIT},
              "repo_sha": os.environ.get("BGR_REPO_SHA"), "versions": versions(), "int_steps": st["int_steps"]}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out, "subjects.txt"), "w") as f:
        f.write("".join(s["dir"] + "\n" for s in subs))
    del ck
    if src_n_accum:
        log("WARNING: source checkpoint had %d iterations of atlas gradient accumulated; discarded" % src_n_accum)
    log("fine-tune: %d iterations, atlas update every %d (%d updates), lr %g (Adam %s), atlas lr %g, smooth %g, "
        "batch %d, loss %s, amp %s, deterministic %s, device %s"
        % (args.iters, k, args.iters // k, st["lr"], args.adam_state, st["atlas_lr"], st["atlas_smooth"],
           st["batch_size"], cfg.as_dict(), st["amp"], st["deterministic"], device))

    mon_imgs = imgs[:args.monitor_max] if args.monitor_max else imgs
    state = {"iteration": 0, "atlas_updates": 0, "sampler": {"epoch": 0, "batch": 0}}

    def do_monitor():
        nu = state["atlas_updates"]
        if args.monitor_every_updates:
            res = monitor(model, atlas_state.atlas, mon_imgs, device, st["amp"])
            res.update(type="monitor", iteration=state["iteration"], atlas_update=nu)
            logger.record(res)
            log("monitor @ update %d: NCC %.5f (min %.5f) fold %.4f %% |disp| %.3f vox (%d subjects, %.0f s)"
                % (nu, res["ncc"], res["ncc_min"], res["fold_pct"], res["disp_mean_vox"], res["n"], res["monitor_s"]))
        os.makedirs(os.path.join(out, "atlas"), exist_ok=True)
        save_nii(atlas_state.numpy(), affine, os.path.join(out, "atlas", "atlas_update_%04d.nii.gz" % nu))

    sampler = D.ResumableSampler(len(imgs), st["batch_size"], args.seed)
    batches = iter(sampler)
    do_monitor()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    win = {"n": 0, "step": 0.0, "nonfinite": 0, "loss": 0.0, "sim": 0.0, "reg": 0.0, "pair_img": 0.0,
           "pair_atlas": 0.0}
    total = int(args.iters)
    while state["iteration"] < total:
        idx = next(batches)
        x = torch.from_numpy(np.ascontiguousarray(np.stack([imgs[i] for i in idx])[:, None])).to(device)
        t1 = time.time()
        finite, parts, scale = train_step(model, atlas_state, x, cfg, adam, scaler, st["amp"])
        win["step"] += time.time() - t1
        del x
        state["sampler"] = sampler.advance(state["sampler"])
        state["iteration"] += 1
        it = state["iteration"]
        win["n"] += 1
        if finite:
            for kk in ("loss", "sim", "reg", "pair_img", "pair_atlas"):
                win[kk] += parts[kk]
        else:
            win["nonfinite"] += 1
        if it % LOG_EVERY == 0 or it == total:
            nf = max(win["n"] - win["nonfinite"], 1)
            alloc, resv = gpu_peak(device)
            rec = {"type": "train", "iteration": it, "step_s": win["step"] / win["n"], "nonfinite": win["nonfinite"],
                   "loss_scale": scale, "gpu_peak_allocated_mib": alloc, "gpu_peak_reserved_mib": resv,
                   "elapsed_h": (time.time() - t_start) / 3600.0}
            for kk in ("loss", "sim", "reg", "pair_img", "pair_atlas"):
                rec[kk] = win[kk] / nf
            logger.record(rec)
            log("iter %d/%d loss %.5f sim %.5f reg %.6f pair %.5f  step %.2f s  nonfinite %d  peak %s MiB"
                % (it, total, rec["loss"], rec["sim"], rec["reg"], rec["pair_img"], rec["step_s"], rec["nonfinite"],
                   None if alloc is None else int(alloc)))
            win = dict.fromkeys(win, 0.0)
            win["n"] = win["nonfinite"] = 0
        if it % k:
            continue
        stats = atlas_state.update(st["atlas_smooth"], k)
        state["atlas_updates"] += 1
        stats.update(type="atlas", iteration=it, atlas_update=state["atlas_updates"])
        logger.record(stats)
        if (args.monitor_every_updates and state["atlas_updates"] % args.monitor_every_updates == 0) or it == total:
            do_monitor()

    snap = {"model": model.state_dict(), "adam": adam.state_dict(), "scaler": scaler.state_dict(),
            "atlas": atlas_state.state_dict(), "iteration": state["iteration"], "atlas_updates": state["atlas_updates"],
            "sampler": dict(state["sampler"]), "best_score": None, "best_iteration": None, "rng": core.rng_state(),
            "config": config, "shape": list(shape), "affine": affine.tolist(), "loss_config": cfg.as_dict(),
            "amp": bool(st["amp"]), "int_steps": st["int_steps"], "upstream_commit": UPSTREAM_COMMIT,
            "finetune": finetune}
    core.save_ckpt(os.path.join(out, "ckpt", "last.pt"), snap)
    save_nii(atlas_state.numpy(), affine, os.path.join(out, "atlas_final.nii.gz"))
    a0 = src_atlas[0, 0].numpy().astype(np.float64)
    d = atlas_state.numpy().astype(np.float64) - a0
    done = {"iteration": state["iteration"], "atlas_updates": state["atlas_updates"],
            "atlas_change_rms": float(np.sqrt(np.mean(d ** 2))), "atlas_change_max": float(np.abs(d).max()),
            "train_h": (time.time() - t_start) / 3600.0, "time": time.time()}
    with open(os.path.join(out, "done.json"), "w") as f:
        json.dump(done, f, indent=2)
    log("done: %d iterations, %d atlas updates, atlas change rms %.4g max %.4g -> %s"
        % (done["iteration"], done["atlas_updates"], done["atlas_change_rms"], done["atlas_change_max"],
           os.path.join(out, "ckpt", "last.pt")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
