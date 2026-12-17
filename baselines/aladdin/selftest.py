"""Synthetic self-test of the Aladdin baseline (CPU; no data, no weights).

Groups (``--groups g1,g2``, default all):

  convention  flow <-> voxel round trip; a linear SVF integrated by SVF_resid.integrate equals
              matrix_power(I +- L / 2^T, 2^T) (pos / neg maps) in voxel coordinates; Aladdin's own
              warps Bilinear(img, neg + id) / Bilinear(atlas, pos + id) equal
              evaluation.fields.warp with the converted fwd / inv fields (proves roles, axis order,
              units); compose(fwd, inv) ~ 0 for a smooth nonlinear SVF.
  losses      NCC / bending energy / GradLoss sanity values; gradient checkpointing gives the same
              gradients as the plain graph.
  upstream    only with --aladdin-dir <clone of uncbiag/Aladdin at 19eed35>: the vendored model
              (upstream weights loaded strictly), losses, warps and one training iteration's loss
              terms and atlas gradient equal the upstream code (<= 1e-6).
  train       tiny training on a fake npy export: run, resume equality (model, atlas, Adam state),
              config-mismatch refusal, probe JSON.
  predict     predict_aladdin.run on 4 synthetic subjects made from known SVFs (network replaced by
              the true fields): file layout, moved vs atlas, `python -m evaluation check-convention`
              == xyz +++ mm unswapped (unambiguous), `evaluation run --pairs 2 --forward-metrics`;
              then predict_aladdin.main with the tiny trained checkpoint (real network path).
  finetune    finetune_aladdin.main on 6 synthetic processed subjects whose label files are
              unreadable, from the tiny trained checkpoint: --iters 0 == source network / atlas /
              Adam exactly; 1 iteration == a hand-made step from the source; 60 iterations with 60
              atlas updates (every one moves the atlas) open no label file (reads recorded);
              monitor records; the fine-tuned checkpoint runs in predict_aladdin.main; options
              (--adam-state fresh, --lr) and refusals (existing output, iters % K, grid).

    python baselines/aladdin/selftest.py --device cpu [--aladdin-dir <clone>] [--groups convention,losses]
Prints one PASS/FAIL line per check and 'SELF-TEST PASSED' (exit 0) or 'SELF-TEST FAILED' (exit 1).
"""
import argparse
import contextlib
import csv
import importlib
import json
import os
import shutil
import sys
import tempfile
import traceback
import types
import warnings

import numpy as np
from scipy import ndimage

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402
from baselines.aladdin import convert as C  # noqa: E402

GROUPS = ("convention", "losses", "upstream", "train", "predict", "finetune")
SHAPE = (32, 48, 32)  # divisible by 16 (four stride-2 levels)
TRAIN_ARGS = ["--shape", "32x48x32", "--iters-per-atlas-update", "3", "--atlas-updates", "4",
              "--val-every-updates", "2", "--ckpt-every-updates", "1", "--num-workers", "0"]
MANIFEST_COLUMNS = ["dataset", "subject_dir", "subject", "session", "contrast", "split", "npy_dir", "levels",
                    "shape", "image_dtype", "labels", "label_dtypes", "label_levels", "label_luts", "mask",
                    "missing_optional_labels", "image_l1", "shape_l1", "labels_l1", "spacing_l1", "affine_l1",
                    "world_center_l1"]


class Checker(object):
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, cond, val=""):
        cond = bool(cond)
        self.ok &= cond
        self.n += 1
        print("%-66s %s  (%s)" % (name, "PASS" if cond else "FAIL", val), flush=True)
        return cond

    def info(self, name, val=""):
        print("%-66s INFO  (%s)" % (name, val), flush=True)


def _torch():
    import torch
    from baselines.aladdin import core
    return torch, core


# ------------------------------------------------------------------ synthetic data
def smooth_field(rng, shape, amp_vox, sigma=5.0):
    """Smooth random voxel displacement [X, Y, Z, 3] with max |component| = amp_vox."""
    f = np.stack([ndimage.gaussian_filter(rng.normal(size=shape), sigma, mode="wrap") for _ in range(3)], -1)
    return (f * (amp_vox / np.abs(f).max())).astype(np.float32)


def blob_image(rng, shape, n=20):
    """Smooth blob image in [0, 1]."""
    xx = np.indices(shape).astype(np.float32)
    img = np.zeros(shape, np.float32)
    for _ in range(n):
        c = rng.uniform(4, np.array(shape) - 4)
        s = rng.uniform(2.0, 5.0)
        img += np.exp(-((xx - c[:, None, None, None]) ** 2).sum(0) / (2 * s * s)).astype(np.float32)
    return img / img.max()


def brain_like(rng, shape):
    """Textured image in [0, 1], zero outside an ellipsoid (like a skull-stripped brain, so border
    padding modes cannot matter), and labels 1..4 inside (quantiles of its smooth part), 0 outside."""
    xx = np.indices(shape).astype(np.float32)
    c = (np.array(shape, np.float32) - 1) / 2.0
    r = np.sqrt((((xx - c[:, None, None, None]) / (0.38 * np.array(shape))[:, None, None, None]) ** 2).sum(0))
    mask = r < 1.0
    smooth = blob_image(rng, shape, 40)
    tex = ndimage.gaussian_filter(rng.uniform(size=shape), 1.0)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    img = (0.6 * smooth + 0.4 * tex) * mask
    img = (img / img.max()).astype(np.float32)
    q = np.quantile(smooth[mask], [0.25, 0.5, 0.75])
    lab = ((np.digitize(smooth, q) + 1) * mask).astype(np.int32)
    return img, lab


def interior(shape, disp, margin=2):
    """Voxels >= margin from the border whose sample point x + disp stays >= 1 voxel inside."""
    shape = np.asarray(shape)
    g = np.moveaxis(np.indices(tuple(shape)), 0, -1).astype(np.float32)
    m = np.all((g >= margin) & (g <= shape - 1 - margin), -1)
    s = g + disp
    return m & np.all((s >= 1) & (s <= shape - 2), -1)


def make_fake_export(root, shape=SHAPE, n_train=4, n_val=2, seed=0):
    """Fake npy export: export_manifest.csv (real column names) + <dataset>/<case>/{image,
    labels_train18}.npy; images = a blob image warped by random smooth fields, labels 0..4."""
    rng = np.random.RandomState(seed)
    base = blob_image(rng, shape, 25)
    lab0 = np.digitize(base, np.quantile(base, [0.5, 0.7, 0.85, 0.95])).astype(np.uint8)
    half = (np.array(shape) - 1) / 2.0
    affine = "1 0 0 %g 0 1 0 %g 0 0 1 %g 0 0 0 1" % tuple(-half)
    rows = []
    for i in range(n_train + n_val):
        d = smooth_field(rng, shape, 2.0)
        img = np.clip(F.warp(base, d, 1), 0, 1).astype(np.float32)
        lab = F.warp(lab0, d, 0).astype(np.uint8)
        case = "case%03d" % i
        cdir = os.path.join(root, "lumir_ants", case)
        os.makedirs(cdir)
        np.save(os.path.join(cdir, "image.npy"), img)
        np.save(os.path.join(cdir, "labels_train18.npy"), lab)
        row = dict.fromkeys(MANIFEST_COLUMNS, "")
        row.update(dataset="lumir_ants", subject_dir=case, subject=case, contrast="T1w",
                   split="train" if i < n_train else "val", npy_dir="lumir_ants/" + case, levels="1",
                   shape="x".join(map(str, shape)), image_dtype="float32", labels="train18",
                   image_l1="image.npy", shape_l1="x".join(map(str, shape)),
                   labels_l1="labels_train18.npy;labels_synthfine.npy", spacing_l1="1 1 1", affine_l1=affine,
                   world_center_l1="0 0 0")
        rows.append(row)
    with open(os.path.join(root, "export_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return root


def train_args(export, run_dir, device="cpu", extra=()):
    return ["--export-root", export, "--run-dir", run_dir, "--device", device] + TRAIN_ARGS + list(extra)


def tiny_checkpoint(tmp, device="cpu"):
    """Train the tiny model of the train group in ``tmp`` (fake export + 12 iterations) and
    return the path of its ckpt/last.pt (used by the predict tests)."""
    from baselines.aladdin import train_aladdin
    export = make_fake_export(os.path.join(tmp, "export"))
    run = os.path.join(tmp, "run_tiny")
    rc = train_aladdin.main(train_args(export, run, device))
    if rc != 0:
        raise RuntimeError("tiny training failed with exit code %d" % rc)
    return os.path.join(run, "ckpt", "last.pt")


def _state_equal(a, b, atol=1e-6):
    """Max abs difference of two nested state dicts (inf if their structure differs)."""
    torch, _ = _torch()
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float("inf")
        return max([_state_equal(a[k], b[k], atol) for k in a] or [0.0])
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        return max([_state_equal(x, y, atol) for x, y in zip(a, b)] or [0.0])
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape:
            return float("inf")
        return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return 0.0 if a == b else float("inf")


# ------------------------------------------------------------------ groups
def group_convention(chk, device="cpu", **_):
    torch, core = _torch()
    rng = np.random.RandomState(0)
    shape = SHAPE
    # (a) round trip and known value
    flow = rng.normal(0, 0.05, (3,) + shape).astype(np.float32)
    vox = C.flow_to_vox(flow, shape)
    back = C.vox_to_flow(vox, shape)
    chk("convert: flow -> vox -> flow round trip", np.abs(back - flow).max() < 1e-6, "%.1e" % np.abs(back - flow).max())
    ok = all(abs(vox[3, 5, 7, c] - flow[c, 3, 5, 7] * (shape[c] - 1) / 2.0) < 1e-5 for c in range(3))
    chk("convert: voxel displacement = flow_c * (n_c - 1) / 2", ok, "")

    model = core.build_model(shape, device)
    idm = model.id_transform  # [3, X, Y, Z] normalised coordinates, array-axis order
    steps = 2 ** model.int_steps
    # (b) linear SVF v(p) = L p
    L = rng.normal(size=(3, 3))
    L *= 0.2 / np.linalg.norm(L, 2)
    v = torch.einsum("ij,jxyz->ixyz", torch.from_numpy(L).float().to(idm.device), idm)[None]
    with torch.no_grad():
        pos, neg = model.integrate(v)
    S = C.norm_to_vox_matrix(shape)
    Si = np.linalg.inv(S)
    g = np.moveaxis(np.indices(shape), 0, -1).reshape(-1, 3).astype(np.float64)
    pin = np.abs(idm.cpu().numpy()).max(0).reshape(-1) < 0.4
    for name, t, sign in (("pos", pos, 1.0), ("neg", neg, -1.0)):
        M = np.eye(4)
        M[:3, :3] = np.linalg.matrix_power(np.eye(3) + sign * L / steps, steps)
        A = S @ M @ Si
        want = g @ A[:3, :3].T + A[:3, 3] - g
        got = C.flow_to_vox(t.cpu().numpy(), shape).reshape(-1, 3)
        err = np.abs(got - want)[pin].max()
        chk("linear SVF: %s map == matrix_power(I %s L/%d, %d) [vox]" % (name, "+" if sign > 0 else "-", steps, steps),
            err < 1e-3, "max %.2e vox" % err)
    # (c) Aladdin's own warps == evaluation.fields.warp with the converted fields
    vv = smooth_field(rng, shape, 2.0)
    v = torch.from_numpy(C.vox_to_flow(vv, shape))[None].to(device)
    with torch.no_grad():
        pos, neg = model.integrate(v)
    cv = C.aladdin_to_canonical(pos.cpu().numpy(), neg.cpu().numpy(), shape, (1.0, 1.0, 1.0))
    img = blob_image(rng, shape)
    img_t = torch.from_numpy(img)[None, None].to(device)
    id5 = idm[None]
    with torch.no_grad():
        mv_t = core.moved_torch(img_t, neg, id5)[0, 0].cpu().numpy()
        at_t = core.BORDER(img_t, pos + id5)[0, 0].cpu().numpy()
    for name, a, disp in (("Bilinear(img, neg+id) == F.warp(img, fwd)", mv_t, cv["fwd_vox"]),
                          ("Bilinear(atlas, pos+id) == F.warp(atlas, inv)", at_t, cv["inv_vox"])):
        m = interior(shape, disp)
        err = np.abs(a - F.warp(img, disp, 1))[m].max()
        chk(name + " (interior)", err < 1e-4 and m.mean() > 0.5, "max %.2e, %.0f %% voxels" % (err, 100 * m.mean()))
    chk("fwd from neg, inv from pos (aladdin_to_canonical roles)",
        np.array_equal(cv["fwd_vox"], C.flow_to_vox(neg.cpu().numpy())) and
        np.array_equal(cv["inv_vox"], C.flow_to_vox(pos.cpu().numpy())), "")
    # (d) inverse consistency of the smooth nonlinear SVF
    e = F.norm_mm(F.compose(cv["fwd_vox"], cv["inv_vox"]), (1, 1, 1))
    m = interior(shape, cv["fwd_vox"], margin=6)
    chk("|compose(fwd, inv)| interior mean [vox]", e[m].mean() < 0.05, "mean %.3f max %.3f" % (e[m].mean(), e[m].max()))


def group_losses(chk, device="cpu", **_):
    torch, core = _torch()
    from baselines.aladdin.third_party.aladdin_uncbiag import utils as U
    rng = np.random.RandomState(1)
    shape = SHAPE
    x = torch.from_numpy(rng.uniform(0, 1, (2, 1) + shape).astype(np.float32))
    a = float(U.NCCLoss()(x, x))
    b = float(U.NCCLoss()(x, 2 * x + 1))
    chk("NCCLoss(x, x) == 0 and NCCLoss(x, 2x + 1) == 0", abs(a) < 1e-5 and abs(b) < 1e-5, "%.1e, %.1e" % (a, b))
    idm = core.build_model(shape, "cpu").id_transform
    Lm = torch.from_numpy(rng.normal(0, 0.1, (3, 3)).astype(np.float32))
    aff = (torch.einsum("ij,jxyz->ixyz", Lm, idm) + 0.05)[None]
    quad = (idm ** 2 * 10.0)[None]
    be_a, be_q = float(U.BendingEnergyLoss()(aff)), float(U.BendingEnergyLoss()(quad))
    chk("bending energy: affine == 0, quadratic > 0", abs(be_a) < 1e-9 and be_q > 1e-6, "%.1e, %.1e" % (be_a, be_q))
    gl = float(U.GradLoss(penalty="l2")(torch.full((1, 1) + shape, 0.3)))
    chk("GradLoss('l2') of a constant == 0", gl == 0.0, gl)
    cfg = core.LossConfig()
    chk("LossConfig defaults (NCC, 0.3, 1000, 0.15, 0)",
        (cfg.sim_loss, cfg.sim_factor, cfg.reg_factor, cfg.image_pair_sim_factor, cfg.atlas_pair_sim_factor)
        == ("NCC", 0.3, 1000.0, 0.15, 0.0), cfg.as_dict())
    # gradient checkpointing == plain graph
    torch.manual_seed(0)
    model = core.build_model(shape, device)
    atlas = torch.from_numpy(blob_image(rng, shape))[None, None].to(device).requires_grad_(True)
    imgs = torch.from_numpy(np.stack([blob_image(rng, shape) for _ in range(2)])[:, None]).to(device)
    grads = []
    for ck in (False, True):
        model.grad_checkpoint = ck
        model.zero_grad()
        atlas.grad = None
        out = core.train_losses(model, atlas, imgs, cfg)
        out["loss"].backward()
        grads.append([p.grad.detach().clone() for p in model.parameters()] + [atlas.grad.detach().clone()])
    model.grad_checkpoint = False
    rel = max(float((g0 - g1).abs().max()) / max(float(g0.abs().max()), 1e-12) for g0, g1 in zip(*grads))
    chk("grad checkpointing: same gradients (model + atlas)", rel < 1e-5, "max rel %.1e" % rel)


@contextlib.contextmanager
def _upstream_modules(aladdin_dir):
    """Import upstream code/{losses,atlas_utils,atlas_models}.py with SimpleITK stubbed and
    .cuda() a no-op; restore sys.modules / sys.path / torch afterwards."""
    import torch
    code = os.path.join(os.path.abspath(aladdin_dir), "code")
    if not os.path.isfile(os.path.join(code, "atlas_models.py")):
        raise FileNotFoundError("%s has no code/atlas_models.py (clone of uncbiag/Aladdin)" % aladdin_dir)
    names = ("losses", "atlas_utils", "atlas_models", "SimpleITK")
    saved = {n: sys.modules.pop(n, None) for n in names}
    try:
        importlib.import_module("SimpleITK")
    except ImportError:
        sys.modules["SimpleITK"] = types.ModuleType("SimpleITK")
    t_cuda, m_cuda = torch.Tensor.cuda, torch.nn.Module.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    sys.path.insert(0, code)
    try:
        yield (importlib.import_module("atlas_models"), importlib.import_module("atlas_utils"),
               importlib.import_module("losses"))
    finally:
        sys.path.remove(code)
        torch.Tensor.cuda, torch.nn.Module.cuda = t_cuda, m_cuda
        for n in names:
            sys.modules.pop(n, None)
            if saved[n] is not None:
                sys.modules[n] = saved[n]


def group_upstream(chk, device="cpu", aladdin_dir=None, **_):
    if not aladdin_dir:
        chk.info("upstream equivalence", "skipped: no --aladdin-dir")
        return
    torch, core = _torch()
    from baselines.aladdin.third_party.aladdin_uncbiag import utils as U
    rng = np.random.RandomState(2)
    shape = SHAPE
    with _upstream_modules(aladdin_dir) as (um, uu, ul), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # upstream nn.MSELoss(size_average=True)
        torch.manual_seed(3)
        ours = core.build_model(shape, "cpu")
        up = um.SVF_resid(img_sz=np.array(shape), args=types.SimpleNamespace(gpu=0))
        sd = ours.state_dict()
        chk("state_dict keys equal upstream", list(sd.keys()) == list(up.state_dict().keys()), "%d keys" % len(sd))
        up.load_state_dict(sd, strict=True)
        x = torch.from_numpy(np.stack([np.stack([blob_image(rng, shape), blob_image(rng, shape)])
                                       for _ in range(2)]))
        with torch.no_grad():
            p0, n0 = ours(x)
            p1, n1 = up(x)
        d = max(float((p0 - p1).abs().max()), float((n0 - n1).abs().max()))
        chk("SVF_resid forward (pos, neg) == upstream", d <= 1e-6, "max %.1e, |flow| max %.3f" % (d, float(p0.abs().max())))
        a = torch.from_numpy(rng.uniform(0, 1, (2, 1) + shape).astype(np.float32))
        b = torch.from_numpy(rng.uniform(0, 1, (2, 1) + shape).astype(np.float32))
        fl = torch.from_numpy(rng.normal(0, 0.05, (2, 3) + shape).astype(np.float32))
        pairs = (("NCCLoss", U.NCCLoss()(a, b), ul.NCCLoss()(a, b)),
                 ("LNCCLoss", U.LNCCLoss()(a, b), ul.LNCCLoss()(a, b)),
                 ("BendingEnergyLoss", U.BendingEnergyLoss()(fl), ul.BendingEnergyLoss()(fl)),
                 ("GradLoss('l2')", U.GradLoss("l2")(a), ul.GradLoss("l2")(a)),
                 ("get_pair_sim_loss_image_space (NCC)", U.get_pair_sim_loss_image_space(a, b, "NCC"),
                  uu.get_pair_sim_loss_image_space(a, b, "NCC")),
                 ("get_sim_loss (SSD)", U.get_sim_loss(a, b, "SSD"), uu.get_sim_loss(a, b, "SSD")))
        for name, o, u in pairs:
            dd = float((o - u).abs())
            chk("%s == upstream" % name, dd <= 1e-6, "%.6f vs %.6f" % (float(o), float(u)))
        grid = fl + uu.gen_identity_map(shape)[None]
        for zb in (False, True):
            o, u = U.Bilinear(zero_boundary=zb)(a, grid), uu.Bilinear(zero_boundary=zb)(a, grid)
            chk("Bilinear(zero_boundary=%s) == upstream" % zb, float((o - u).abs().max()) <= 1e-6, "")
        # one training iteration: our train_losses vs the upstream script body
        cfg = core.LossConfig()
        atlas0 = blob_image(rng, shape)
        src = torch.from_numpy(np.stack([blob_image(rng, shape) for _ in range(2)])[:, None])
        at_o = torch.from_numpy(atlas0)[None, None].requires_grad_(True)
        ours.zero_grad()
        out = core.train_losses(ours, at_o, src, cfg)
        out["loss"].backward()
        at_u = torch.from_numpy(atlas0)[None, None].requires_grad_(True)
        up.zero_grad()
        batch_sz = 2
        atlas_imgs = at_u.repeat(batch_sz, 1, 1, 1, 1)
        train_identity_map = uu.gen_identity_map(np.array(shape)).unsqueeze(0).repeat(batch_sz, 1, 1, 1, 1)
        bilinear = uu.Bilinear(zero_boundary=False)
        pos_flow, neg_flow = up(torch.cat((atlas_imgs, src), 1))
        pos_deform_field = pos_flow + train_identity_map
        svf_warped_atlas_imgs = bilinear(atlas_imgs, pos_deform_field)
        sec_pos_deform_field = torch.flip(pos_deform_field, dims=[0])
        sec_src_imgs = torch.flip(src, dims=[0])
        warped_img = bilinear(src, (bilinear(neg_flow, sec_pos_deform_field) + sec_pos_deform_field))
        sim_loss = uu.get_sim_loss(svf_warped_atlas_imgs, src, "NCC")
        reg_loss = uu.get_reg_loss(pos_flow)
        pair_sim_loss = uu.get_pair_sim_loss_image_space(warped_img, sec_src_imgs, "NCC")
        loss = cfg.sim_factor * sim_loss + cfg.reg_factor * reg_loss + cfg.image_pair_sim_factor * pair_sim_loss
        loss.backward()
        for name, o, u in (("sim", out["sim"], sim_loss), ("reg", out["reg"], reg_loss),
                           ("pair_img (image-space pair loss)", out["pair_img"], pair_sim_loss),
                           ("total loss", out["loss"], loss)):
            dd = float((o - u).abs())
            chk("train iteration %s == upstream" % name, dd <= 1e-6, "%.6g vs %.6g" % (float(o), float(u)))
        ga, gu = at_o.grad, at_u.grad
        rel = float((ga - gu).abs().max()) / max(float(gu.abs().max()), 1e-30)
        chk("train iteration atlas gradient == upstream", rel <= 1e-6, "max rel %.1e" % rel)
        gm = max(float((p.grad - q.grad).abs().max()) / max(float(q.grad.abs().max()), 1e-30)
                 for p, q in zip(ours.parameters(), up.parameters()))
        chk("train iteration network gradients == upstream", gm <= 1e-6, "max rel %.1e" % gm)
        sm_o = U.get_first_order_reg_loss(at_o.detach())
        sm_u = uu.get_first_order_reg_loss(at_u.detach())
        chk("atlas smoothness (GradLoss l2) == upstream", float((sm_o - sm_u).abs()) <= 1e-6, "%.3g" % float(sm_o))


def group_train(chk, device="cpu", tmp=None, **_):
    torch, core = _torch()
    from baselines.aladdin import train_aladdin
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="aladdin_selftest_")
    nthreads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        export = make_fake_export(os.path.join(tmp, "export"))
        run_a, run_b = os.path.join(tmp, "run_a"), os.path.join(tmp, "run_b")
        rc = train_aladdin.main(train_args(export, run_a, device))
        chk("train: straight run (12 iterations, 4 atlas updates) exit 0", rc == 0 and
            os.path.isfile(os.path.join(run_a, "done.json")), "rc %s" % rc)
        rc1 = train_aladdin.main(train_args(export, run_b, device, ["--max-iters", "6"]))
        ck1 = core.load_ckpt(os.path.join(run_b, "ckpt", "last.pt"))
        chk("train: --max-iters 6 stops with a checkpoint at iteration 6", rc1 == 0 and ck1["iteration"] == 6 and
            not os.path.exists(os.path.join(run_b, "done.json")), "rc %s, iteration %s" % (rc1, ck1["iteration"]))
        rc2 = train_aladdin.main(train_args(export, run_b, device))
        chk("train: resumed run finishes (exit 0)", rc2 == 0 and os.path.isfile(os.path.join(run_b, "done.json")),
            "rc %s" % rc2)
        ca = core.load_ckpt(os.path.join(run_a, "ckpt", "last.pt"))
        cb = core.load_ckpt(os.path.join(run_b, "ckpt", "last.pt"))
        dm = _state_equal(ca["model"], cb["model"])
        da = _state_equal(ca["atlas"]["atlas"], cb["atlas"]["atlas"])
        dad = _state_equal(ca["adam"], cb["adam"])
        chk("train: resumed == uninterrupted (model, atlas, Adam state)", max(dm, da, dad) <= 1e-6,
            "max diff model %.1e atlas %.1e adam %.1e" % (dm, da, dad))
        chk("train: iteration / atlas updates / sampler equal",
            (ca["iteration"], ca["atlas_updates"], ca["sampler"]) == (cb["iteration"], cb["atlas_updates"], cb["sampler"]) ==
            (12, 4, ca["sampler"]), "%s %s %s" % (ca["iteration"], ca["atlas_updates"], ca["sampler"]))
        init = np.load(os.path.join(run_a, "initial_atlas.npy"))
        dch = float(np.abs(ca["atlas"]["atlas"][0, 0].numpy() - init).max())
        chk("train: atlas changed from the initial mean", dch > 1e-6, "max |change| %.3g" % dch)
        recs = [json.loads(ln) for ln in open(os.path.join(run_a, "metrics.jsonl"))]
        vals = [r for r in recs if r.get("type") == "val"]
        chk("train: metrics.jsonl has val records at updates 2 and 4",
            [r["atlas_update"] for r in vals] == [2, 4] and all(np.isfinite(r["dice"]) for r in vals),
            ["%.4f" % r["dice"] for r in vals])
        chk("train: atlas snapshots and best checkpoint written",
            os.path.isfile(os.path.join(run_a, "atlas", "atlas_update_0004.nii.gz")) and
            os.path.isfile(os.path.join(run_a, "ckpt", "best.pt")) and
            os.path.isfile(os.path.join(run_a, "atlas_final.nii.gz")), "")
        with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
            rc3 = train_aladdin.main(train_args(export, run_b, device, ["--lr", "2e-4"]))
        chk("train: resume with different settings refused (exit 2)", rc3 == 2, "rc %s" % rc3)
        pj = os.path.join(tmp, "probe", "probe.json")
        rc4 = train_aladdin.main(train_args(export, os.path.join(tmp, "run_probe"), device,
                                            ["--probe-iters", "3", "--probe-json", pj]))
        st = json.load(open(pj)) if os.path.isfile(pj) else {}
        chk("train: probe mode writes JSON with status ok", rc4 == 0 and st.get("status") == "ok" and
            st.get("step_s") is not None, "rc %s, step %s s" % (rc4, st.get("step_s")))
    finally:
        torch.set_num_threads(nthreads)
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def _load_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _layout(out, dirs):
    want = set(["atlas.nii.gz", "atlas_mean.nii.gz", "atlas_seg.nii.gz", "run_info.json"])
    for d in dirs:
        want.update(d + suf for suf in ("_fwd.nii.gz", "_inv.nii.gz", "_moved.nii.gz", "_moved_seg.nii.gz"))
    have = set(os.listdir(out)) if os.path.isdir(out) else set()
    return want, have


def group_predict(chk, device="cpu", tmp=None, **_):
    import nibabel as nib
    torch, core = _torch()
    from baselines.aladdin import predict_aladdin as P
    from evaluation import evaluate as E
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="aladdin_selftest_predict_")
    try:
        rng = np.random.RandomState(4)
        shape = SHAPE
        model = core.build_model(shape, device)
        idm = model.id_transform[None]
        atlas0, lab0 = brain_like(rng, shape)
        proc, out = os.path.join(tmp, "processed"), os.path.join(tmp, "pred")
        svfs, invs = [], []
        for i in range(4):
            v = torch.from_numpy(C.vox_to_flow(smooth_field(rng, shape, 3.0), shape))[None].to(device)
            with torch.no_grad():
                pos, _neg = model.integrate(v)
                img = core.BORDER(torch.from_numpy(atlas0)[None, None].to(device), pos + idm)[0, 0].cpu().numpy()
            inv_vox = C.flow_to_vox(pos.cpu().numpy())
            svfs.append(v)
            invs.append(inv_vox)
            d = os.path.join(proc, "S%d_T1w" % i)
            os.makedirs(d)
            nib.save(nib.Nifti1Image(img.astype(np.float32), np.eye(4)), os.path.join(d, "image.nii.gz"))
            nib.save(nib.Nifti1Image(F.warp(lab0, inv_vox, 0).astype(np.int32), np.eye(4)),
                     os.path.join(d, "labels_dkt31aseg.nii.gz"))

        def field_fn(i, x):
            with torch.no_grad():
                return model.integrate(svfs[i].to(x.device))

        ck = {"atlas": {"atlas": torch.from_numpy(atlas0)[None, None]}, "shape": list(shape),
              "affine": np.eye(4).tolist(), "amp": False, "int_steps": model.int_steps, "iteration": 0}
        subs = P.find_subjects(proc, "dkt31aseg")
        info = P.run(subs, out, ck, device, field_fn=field_fn, log=lambda *_: None)
        dirs = [s["dir"] for s in subs]
        want, have = _layout(out, dirs)
        chk("predict: files (4 subjects x 4 + atlas, atlas_mean, atlas_seg, run_info.json)", want == have,
            "%d files, missing %s, extra %s" % (len(have), sorted(want - have), sorted(have - want)))
        fwd = nib.load(os.path.join(out, "S1_T1w_fwd.nii.gz"))
        inv = nib.load(os.path.join(out, "S1_T1w_inv.nii.gz"))
        chk("predict: fwd / inv float32 [X, Y, Z, 3]",
            fwd.shape == shape + (3,) and inv.shape == shape + (3,) and fwd.get_data_dtype() == np.float32 and
            inv.get_data_dtype() == np.float32, "%s %s" % (fwd.shape, fwd.get_data_dtype()))
        e_inv = float(np.abs(np.asarray(inv.dataobj) - invs[1]).max())
        chk("predict: inv file == known subject -> atlas field (mm = vox here)", e_inv < 1e-5, "max %.1e" % e_inv)
        at = np.asarray(nib.load(os.path.join(out, "atlas.nii.gz")).dataobj)
        chk("predict: atlas.nii.gz == checkpoint atlas", np.array_equal(at, atlas0.astype(np.float32)), "")
        nccs = []
        for d in dirs:
            mv = np.asarray(nib.load(os.path.join(out, d + "_moved.nii.gz")).dataobj, np.float32)
            fv = np.asarray(nib.load(os.path.join(out, d + "_fwd.nii.gz")).dataobj, np.float32)
            m = interior(shape, fv, margin=4)
            nccs.append(_ncc(mv[m], atlas0[m]))
        chk("predict: moved_i vs atlas interior NCC > 0.98", min(nccs) > 0.98, "min %.4f" % min(nccs))
        chk("predict: moved torch vs scipy (interior) < 1e-4", info["moved_torch_vs_scipy_max"] is not None and
            info["moved_torch_vs_scipy_max"] < 1e-4, "max %.2e" % (info["moved_torch_vs_scipy_max"] or -1))
        cj = os.path.join(tmp, "check_convention.json")
        tpl = os.path.join(out, "{subject_dir}_%s.nii.gz")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = E.main(["check-convention", "--processed-dir", proc, "--n-subjects", "4", "--fwd", tpl % "fwd",
                         "--inv", tpl % "inv", "--moved", tpl % "moved", "--out", cj])
        js = _load_json(cj)
        best = js.get("best", {})
        rk = js.get("ranking", [{}, {}])
        chk("predict: check-convention exit 0, best xyz +++ mm unswapped, unambiguous",
            rc == 0 and js.get("unambiguous") is True and
            best == {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False},
            "rc %s, best %s, ncc %.4f vs second %.4f, identity %.4f" % (
                rc, best, rk[0].get("ncc", float("nan")), rk[1].get("ncc", float("nan")),
                js.get("identity_ncc", float("nan"))))
        ev = os.path.join(tmp, "eval")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = E.main(["run", "--processed-dir", proc, "--method", "aladdin_selftest", "--fwd", tpl % "fwd",
                         "--inv", tpl % "inv", "--atlas", os.path.join(out, "atlas.nii.gz"),
                         "--atlas-seg", os.path.join(out, "atlas_seg.nii.gz"), "--components", "xyz",
                         "--signs", "+++", "--units", "mm", "--pairs", "2", "--forward-metrics", "--out", ev])
        rows = []
        if os.path.isfile(os.path.join(ev, "per_subject.csv")):
            with open(os.path.join(ev, "per_subject.csv")) as f:
                rows = list(csv.DictReader(f))
        fl = [float(r["forward_lncc"]) for r in rows if r.get("forward_lncc") not in (None, "")]
        chk("predict: evaluation run --pairs 2 --forward-metrics exit 0, forward_lncc present",
            rc == 0 and len(fl) == 4 and all(np.isfinite(fl)), "rc %s, forward_lncc %s" % (
                rc, ["%.4f" % x for x in fl]))
        chk("predict: forward_lncc (atlas warped by inv vs subject) > 0.95", len(fl) == 4 and min(fl) > 0.95,
            "min %.4f" % (min(fl) if fl else float("nan")))
        # real network path: the tiny trained checkpoint through predict_aladdin.main
        ckp = tiny_checkpoint(os.path.join(tmp, "tiny"), device)
        out2 = os.path.join(tmp, "pred_tiny")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = P.main(["--ckpt", ckp, "--processed-dir", proc, "--out", out2, "--device", device])
        want, have = _layout(out2, dirs)
        ri = _load_json(os.path.join(out2, "run_info.json"))
        chk("predict main (tiny checkpoint, CPU): exit 0 and the same layout", rc == 0 and want == have,
            "rc %s, %d files" % (rc, len(have)))
        ckd = core.load_ckpt(ckp)
        at2 = np.asarray(nib.load(os.path.join(out2, "atlas.nii.gz")).dataobj)
        chk("predict main: atlas.nii.gz == checkpoint atlas, network from checkpoint",
            np.array_equal(at2, ckd["atlas"]["atlas"][0, 0].numpy()) and ri.get("network") == "checkpoint" and
            ri.get("iteration") == ckd["iteration"], "iteration %s" % ri.get("iteration"))
        chk("predict main: affine mismatch vs training affine recorded as WARNING",
            any("training affine" in w for w in ri.get("warnings", [])), ri.get("warnings"))
        bad = os.path.join(tmp, "processed_bad", "B0_T1w")
        os.makedirs(bad)
        nib.save(nib.Nifti1Image(np.zeros((32, 48, 30), np.float32), np.eye(4)), os.path.join(bad, "image.nii.gz"))
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
            rc = P.main(["--ckpt", ckp, "--processed-dir", os.path.dirname(bad), "--out",
                         os.path.join(tmp, "pred_bad"), "--device", device])
        chk("predict main: grid != checkpoint grid refused (exit 2)", rc == 2, "rc %s" % rc)
    finally:
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _record_reads(paths):
    """Append every path opened through builtins.open / os.open / nibabel.load / numpy.load to
    ``paths`` while active (gzip and torch.load go through builtins.open)."""
    import builtins
    import nibabel as nib
    saved = (builtins.open, os.open, nib.load, np.load)

    def wrap(fn):
        def inner(file, *a, **k):
            paths.append(os.fspath(file) if isinstance(file, (str, bytes, os.PathLike)) else repr(file))
            return fn(file, *a, **k)
        return inner

    builtins.open, os.open, nib.load, np.load = (wrap(f) for f in saved)
    try:
        yield paths
    finally:
        builtins.open, os.open, nib.load, np.load = saved


def _write_group(root, rng, n, shape, labels_garbage):
    """Processed folders <root>/F<i>_T1w/{image.nii.gz, labels_dkt31aseg.nii.gz}; labels are
    unreadable bytes when ``labels_garbage`` (any read would raise)."""
    import nibabel as nib
    for i in range(n):
        d = os.path.join(root, "F%d_T1w" % i)
        os.makedirs(d, exist_ok=True)
        img, lab = brain_like(rng, shape)
        nib.save(nib.Nifti1Image(img, np.eye(4)), os.path.join(d, "image.nii.gz"))
        lp = os.path.join(d, "labels_dkt31aseg.nii.gz")
        if labels_garbage:
            with open(lp, "wb") as f:
                f.write(b"not a nifti file: fine-tuning must never read labels\n")
        else:
            nib.save(nib.Nifti1Image(lab.astype(np.int32), np.eye(4)), lp)


def group_finetune(chk, device="cpu", tmp=None, **_):
    import nibabel as nib
    torch, core = _torch()
    from baselines.aladdin import finetune_aladdin as FT
    from baselines.aladdin import predict_aladdin as P
    from baselines.aladdin import data as D
    from baselines.aladdin import train_aladdin
    own = tmp is None
    tmp = tmp or tempfile.mkdtemp(prefix="aladdin_selftest_ft_")
    nthreads = torch.get_num_threads()
    torch.set_num_threads(1)
    quiet = contextlib.ExitStack
    try:
        rng = np.random.RandomState(5)
        src = tiny_checkpoint(os.path.join(tmp, "tiny"), device)
        sck = core.load_ckpt(src)
        proc = os.path.join(tmp, "group")
        _write_group(proc, rng, 6, SHAPE, labels_garbage=True)
        base = ["--ckpt", src, "--processed-dir", proc, "--device", device]

        def ft(out, *extra):
            with quiet() as st:
                dn = st.enter_context(open(os.devnull, "w"))
                st.enter_context(contextlib.redirect_stdout(dn))
                st.enter_context(contextlib.redirect_stderr(dn))
                return FT.main(base + ["--out", out] + list(extra))

        # (a) 0 iterations: the saved checkpoint IS the source network, atlas and Adam state
        o0 = os.path.join(tmp, "ft0")
        rc = ft(o0, "--iters", "0")
        c0 = core.load_ckpt(os.path.join(o0, "ckpt", "last.pt")) if rc == 0 else {}
        d = (_state_equal(c0.get("model"), sck["model"]), _state_equal(c0["atlas"]["atlas"], sck["atlas"]["atlas"])
             if c0 else float("inf"), _state_equal(c0.get("adam"), sck["adam"]))
        chk("finetune --iters 0: checkpoint == source network, atlas, Adam state (exact)", rc == 0 and max(d) == 0.0,
            "rc %s, max diff model %.1e atlas %.1e adam %.1e" % ((rc,) + d))
        fs = (c0.get("finetune") or {}).get("settings", {})
        scfg = sck["config"]["args"]
        chk("finetune: settings taken from the source run (lr, atlas lr/smooth, batch, loss weights)",
            c0 and (fs.get("lr"), fs.get("atlas_lr"), fs.get("atlas_smooth"), fs.get("batch_size"),
                    fs.get("deterministic")) == (scfg["lr"], scfg["atlas_lr"], scfg["atlas_smooth"], scfg["batch_size"],
                                                 scfg["deterministic"]) and c0["loss_config"] == sck["loss_config"],
            "%s %s" % (fs, c0.get("loss_config") if c0 else None))
        # (b) one iteration + one atlas update == the same step done by hand from the source checkpoint
        o1 = os.path.join(tmp, "ft1")
        rc = ft(o1, "--iters", "1", "--iters-per-atlas-update", "1", "--monitor-every-updates", "0")
        c1 = core.load_ckpt(os.path.join(o1, "ckpt", "last.pt")) if rc == 0 else {}
        train_aladdin.seed_everything(2021, scfg["deterministic"])
        model = core.build_model(SHAPE, device)
        model.load_state_dict(sck["model"])
        model.train()
        adam = torch.optim.Adam(model.parameters(), lr=scfg["lr"])
        adam.load_state_dict(sck["adam"])
        scaler = core.grad_scaler(False)
        atl = core.AtlasState(sck["atlas"]["atlas"][0, 0].numpy(), scfg["atlas_lr"], device)
        cfg = core.LossConfig(**sck["loss_config"])
        names = sorted(n for n in os.listdir(proc) if os.path.isfile(os.path.join(proc, n, "image.nii.gz")))
        idx = D.ResumableSampler(len(names), 2, 2021).order(0)[:2]
        x = torch.from_numpy(np.ascontiguousarray(np.stack([np.asarray(nib.load(os.path.join(
            proc, names[i], "image.nii.gz")).dataobj, np.float32) for i in idx])[:, None])).to(device)
        train_aladdin.train_step(model, atl, x, cfg, adam, scaler, False)
        atl.update(scfg["atlas_smooth"], 1)
        d1 = (_state_equal(c1.get("model"), model.state_dict()), _state_equal(c1["atlas"]["atlas"], atl.state_dict()["atlas"])
              if c1 else float("inf"), _state_equal(c1.get("adam"), adam.state_dict()))
        chk("finetune --iters 1: == one hand-made step from the source (model, atlas, Adam)", rc == 0 and max(d1) <= 1e-6,
            "rc %s, max diff model %.1e atlas %.1e adam %.1e" % ((rc,) + d1))
        # (c) 60 iterations, atlas update every iteration (60 updates), every opened path recorded
        o60 = os.path.join(tmp, "ft60")
        opened = []
        with _record_reads(opened):
            rc = ft(o60, "--iters", "60", "--iters-per-atlas-update", "1", "--monitor-every-updates", "20")
        lab_reads = [p for p in opened if "labels" in os.path.basename(str(p))]
        img_reads = [p for p in opened if str(p).endswith("image.nii.gz")]
        chk("finetune 60 iterations / 60 atlas updates exit 0, done.json written",
            rc == 0 and os.path.isfile(os.path.join(o60, "done.json")), "rc %s" % rc)
        chk("finetune: no label file opened (open / os.open / nib.load / np.load recorded)",
            not lab_reads and len(set(img_reads)) == 6, "%d label reads, %d distinct images read, %d paths"
            % (len(lab_reads), len(set(img_reads)), len(opened)))
        c60 = core.load_ckpt(os.path.join(o60, "ckpt", "last.pt")) if rc == 0 else {}
        recs = []
        if rc == 0:
            with open(os.path.join(o60, "metrics.jsonl")) as f:
                recs = [json.loads(ln) for ln in f]
        at = [r for r in recs if r.get("type") == "atlas"]
        mon = [r for r in recs if r.get("type") == "monitor"]
        chk("finetune: 60 atlas updates, every one moves the atlas (delta_rms > 0)",
            len(at) == 60 and all(r["delta_rms"] > 0 for r in at) and c60 and c60["atlas_updates"] == 60 and
            c60["iteration"] == 60, "%d updates, min delta_rms %.3g" % (len(at), min([r["delta_rms"] for r in at] or [0])))
        if c60:
            dch = float((c60["atlas"]["atlas"].double() - sck["atlas"]["atlas"].double()).abs().max())
            dnet = _state_equal(c60["model"], sck["model"])
        else:
            dch = dnet = 0.0
        chk("finetune: atlas and network changed from the source", dch > 1e-6 and dnet > 1e-8,
            "atlas max |change| %.3g, network max |change| %.3g" % (dch, dnet))
        chk("finetune: label-free monitor records at updates 0, 20, 40, 60, finite NCC",
            [r["atlas_update"] for r in mon] == [0, 20, 40, 60] and all(np.isfinite(r["ncc"]) for r in mon),
            ["%.4f" % r["ncc"] for r in mon])
        chk("finetune: atlas snapshots 0000 (= source) and 0060, atlas_final == checkpoint atlas",
            c60 and np.array_equal(np.asarray(nib.load(os.path.join(o60, "atlas", "atlas_update_0000.nii.gz")).dataobj),
                                   sck["atlas"]["atlas"][0, 0].numpy()) and
            os.path.isfile(os.path.join(o60, "atlas", "atlas_update_0060.nii.gz")) and
            np.array_equal(np.asarray(nib.load(os.path.join(o60, "atlas_final.nii.gz")).dataobj),
                           c60["atlas"]["atlas"][0, 0].numpy()), "")
        # (d) the fine-tuned checkpoint through predict_aladdin.main (now with readable labels)
        _write_group(proc, np.random.RandomState(5), 6, SHAPE, labels_garbage=False)
        po = os.path.join(tmp, "pred_ft")
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            rc = P.main(["--ckpt", os.path.join(o60, "ckpt", "last.pt"), "--processed-dir", proc, "--out", po,
                         "--device", device])
        ri = _load_json(os.path.join(po, "run_info.json"))
        want, have = _layout(po, ["F%d_T1w" % i for i in range(6)])
        chk("finetune -> predict_aladdin.main: exit 0, full layout, atlas == fine-tuned atlas",
            rc == 0 and want == have and c60 and
            np.array_equal(np.asarray(nib.load(os.path.join(po, "atlas.nii.gz")).dataobj),
                           c60["atlas"]["atlas"][0, 0].numpy()) and ri.get("iteration") == 60 and
            not ri.get("warnings"), "rc %s, %d files, iteration %s, warnings %s"
            % (rc, len(have), ri.get("iteration"), ri.get("warnings")))
        # (e) options and refusals
        of = os.path.join(tmp, "ft_fresh")
        rc = ft(of, "--iters", "0", "--adam-state", "fresh", "--lr", "3e-5")
        cf = core.load_ckpt(os.path.join(of, "ckpt", "last.pt")) if rc == 0 else {}
        chk("finetune --adam-state fresh --lr 3e-5: empty Adam state, lr 3e-5",
            cf and not cf["adam"]["state"] and [g["lr"] for g in cf["adam"]["param_groups"]] == [3e-5],
            "rc %s" % rc)
        rcs = (ft(o60, "--iters", "0"), ft(os.path.join(tmp, "ft_bad_k"), "--iters", "10"))
        bad = os.path.join(tmp, "group_bad")
        _write_group(bad, rng, 2, (32, 48, 30), labels_garbage=True)
        ob = os.path.join(tmp, "ft_bad_grid")
        with quiet() as st:
            dn = st.enter_context(open(os.devnull, "w"))
            st.enter_context(contextlib.redirect_stdout(dn))
            st.enter_context(contextlib.redirect_stderr(dn))
            rcb = FT.main(["--ckpt", src, "--processed-dir", bad, "--out", ob, "--device", device, "--iters", "0"])
        chk("finetune refuses: existing output, --iters not a multiple of K, grid != checkpoint (exit 2, nothing written)",
            rcs == (2, 2) and rcb == 2 and not os.path.exists(ob) and not os.path.exists(os.path.join(tmp, "ft_bad_k")),
            "rc %s %s %s" % (rcs + (rcb,)))
    finally:
        torch.set_num_threads(nthreads)
        if own:
            shutil.rmtree(tmp, ignore_errors=True)


GROUP_FN = {"convention": group_convention, "losses": group_losses, "upstream": group_upstream,
            "train": group_train, "predict": group_predict, "finetune": group_finetune}


def run_groups(groups=GROUPS, device="cpu", aladdin_dir=None):
    """Run the named groups; returns True when every check passed (a crash counts as a FAIL)."""
    chk = Checker()
    for g in groups:
        if g not in GROUP_FN:
            raise ValueError("unknown group %r (groups: %s)" % (g, ", ".join(GROUPS)))
        print("== group %s" % g, flush=True)
        try:
            GROUP_FN[g](chk, device=device, aladdin_dir=aladdin_dir)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            chk("group %s ran without an exception" % g, False, "see traceback")
    return chk.ok


def main(argv=None):
    p = argparse.ArgumentParser(description="Aladdin baseline self-test (synthetic, CPU)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--aladdin-dir", default=None, help="clone of https://github.com/uncbiag/Aladdin at 19eed35")
    p.add_argument("--groups", default=",".join(GROUPS))
    a = p.parse_args(argv)
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    ok = run_groups(groups, a.device, a.aladdin_dir)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
