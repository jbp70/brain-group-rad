"""Aladdin core (PyTorch): model, training losses, learned-atlas update, fields, checkpoints.

Reproduces the loop body of upstream code/SVF_train_forward_atlas_parameterized.py (commit
19eed35) with the vendored modules of third_party/aladdin_uncbiag:

    atlas_b = atlas.repeat(B, 1, 1, 1, 1)           # gradient reaches the atlas leaf
    pos, neg = model(cat([atlas_b, imgs], 1))       # body (optionally under autocast), integration fp32
    sim  = get_sim_loss(Bilinear(border)(atlas_b, pos + id), imgs, sim_loss)
    reg  = get_reg_loss(pos)                        # bending energy of pos_flow
    pair_img (gamma_2 != 0): sec = flip(pos + id, [0]);
          get_pair_sim_loss_image_space(Bilinear(imgs, Bilinear(neg, sec) + sec), flip(imgs, [0]))
    pair_atlas (gamma_1 != 0): get_pair_sim_loss(Bilinear(imgs, neg + id))
    loss = sim_f * sim + reg_f * reg [+ g1 * pair_atlas] [+ g2 * pair_img]

The atlas gradient of every iteration is accumulated (AtlasState.accumulate) and, once per atlas
period of K iterations, divided by K; the gradient of smooth_factor * GradLoss('l2')(atlas) is
added and one SGD step (lr 1e4, no weight decay) is taken (AtlasState.update), as upstream does
once per epoch. Conventions of the flows: see convert.py.
"""
import os
import random
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import fields as F  # noqa: E402  (numpy/scipy only)
from baselines.aladdin import convert as C  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import UPSTREAM_COMMIT  # noqa: E402,F401
from baselines.aladdin.third_party.aladdin_uncbiag import svf_model as SM  # noqa: E402
from baselines.aladdin.third_party.aladdin_uncbiag import utils as U  # noqa: E402

N_CLASS = 19  # train18 labels + background
BORDER = U.Bilinear(zero_boundary=False)  # upstream training/validation warp (border padding)


# ------------------------------------------------------------------ torch 1.8 .. 2.x compatibility
def autocast(enabled, device_type="cuda"):
    """Autocast context (torch.autocast if present, else torch.cuda.amp.autocast)."""
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device_type, enabled=bool(enabled))
    return torch.cuda.amp.autocast(enabled=bool(enabled))


def grad_scaler(enabled):
    """GradScaler (torch.amp.GradScaler('cuda') if present, else torch.cuda.amp.GradScaler)."""
    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
        return amp_mod.GradScaler("cuda", enabled=bool(enabled))
    return torch.cuda.amp.GradScaler(enabled=bool(enabled))


checkpoint = SM.checkpoint


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location=map_location)


def is_oom(exc):
    return "out of memory" in str(exc).lower()


# ------------------------------------------------------------------ model / losses
def build_model(shape, device, int_steps=7, grad_ckpt=False):
    """Upstream SVF_resid (bn False) with upstream weights_init, on ``device``."""
    m = SM.SVF_resid(tuple(int(s) for s in shape), bn=False, int_steps=int_steps)
    m.weights_init()
    m.grad_checkpoint = bool(grad_ckpt)
    return m.to(device)


class LossConfig(object):
    """Loss weights; defaults = paper Table 2 row K / Appx. D.2 (NCC)."""

    def __init__(self, sim_loss="NCC", sim_factor=0.3, reg_factor=1000.0, image_pair_sim_factor=0.15,
                 atlas_pair_sim_factor=0.0):
        if sim_loss not in ("NCC", "LNCC", "SSD"):
            raise ValueError("sim_loss must be NCC, LNCC or SSD, got %r" % sim_loss)
        self.sim_loss = sim_loss
        self.sim_factor = float(sim_factor)
        self.reg_factor = float(reg_factor)
        self.image_pair_sim_factor = float(image_pair_sim_factor)
        self.atlas_pair_sim_factor = float(atlas_pair_sim_factor)

    def as_dict(self):
        return dict(sim_loss=self.sim_loss, sim_factor=self.sim_factor, reg_factor=self.reg_factor,
                    image_pair_sim_factor=self.image_pair_sim_factor,
                    atlas_pair_sim_factor=self.atlas_pair_sim_factor)


def train_losses(model, atlas, imgs, cfg, id_map=None, amp=False):
    """One upstream training iteration's losses. atlas [1, 1, X, Y, Z] (requires grad), imgs
    [B, 1, X, Y, Z]. Returns dict(loss, sim, reg, pair_img, pair_atlas) of scalar tensors
    (disabled terms are 0 and not added)."""
    b = imgs.shape[0]
    if id_map is None:
        id_map = model.id_transform[None]
    atlas_b = atlas.repeat(b, 1, 1, 1, 1)
    cat_input = torch.cat((atlas_b, imgs), 1)
    with autocast(amp, cat_input.device.type):
        pos_flow, neg_flow = model(cat_input)
    pos_deform_field = pos_flow + id_map
    neg_deform_field = neg_flow + id_map

    sim_loss = U.get_sim_loss(BORDER(atlas_b, pos_deform_field), imgs, cfg.sim_loss)
    reg_loss = U.get_reg_loss(pos_flow)
    zero = sim_loss.new_zeros(())
    pair_atlas, pair_img = zero, zero
    if cfg.atlas_pair_sim_factor != 0.0:
        pair_atlas = U.get_pair_sim_loss(BORDER(imgs, neg_deform_field), cfg.sim_loss)
    if cfg.image_pair_sim_factor != 0.0:
        sec_pos_deform_field = torch.flip(pos_deform_field, dims=[0])
        sec_src_imgs = torch.flip(imgs, dims=[0])
        warped = BORDER(imgs, (BORDER(neg_flow, sec_pos_deform_field) + sec_pos_deform_field))
        pair_img = U.get_pair_sim_loss_image_space(warped, sec_src_imgs, cfg.sim_loss)

    loss = cfg.sim_factor * sim_loss + cfg.reg_factor * reg_loss
    if cfg.atlas_pair_sim_factor != 0.0:
        loss = loss + cfg.atlas_pair_sim_factor * pair_atlas
    if cfg.image_pair_sim_factor != 0.0:
        loss = loss + cfg.image_pair_sim_factor * pair_img
    return {"loss": loss, "sim": sim_loss, "reg": reg_loss, "pair_img": pair_img, "pair_atlas": pair_atlas}


# ------------------------------------------------------------------ learned atlas
class AtlasState(object):
    """Learned atlas [1, 1, X, Y, Z] float32 leaf, its SGD optimiser and the gradient
    accumulated over the current atlas period."""

    def __init__(self, init, lr, device):
        a = torch.from_numpy(np.ascontiguousarray(init, np.float32)).to(device)
        while a.dim() < 5:
            a = a[None]
        self.atlas = a.detach().clone().requires_grad_(True)
        self.opt = torch.optim.SGD([self.atlas], lr=float(lr), weight_decay=0)
        self.accum = torch.zeros_like(self.atlas, requires_grad=False)
        self.n_accum = 0

    def accumulate(self, scale=1.0):
        """Add atlas.grad / scale (AMP loss scale) to the period sum and clear atlas.grad."""
        with torch.no_grad():
            if self.atlas.grad is not None:
                if scale == 1.0:
                    self.accum += self.atlas.grad
                else:
                    self.accum += self.atlas.grad / float(scale)
        self.atlas.grad = None
        self.n_accum += 1

    def discard(self):
        """Drop atlas.grad of a skipped (non-finite) iteration."""
        self.atlas.grad = None

    def update(self, smooth_factor, k):
        """atlas.grad = accum / k, + grad of smooth_factor * GradLoss('l2')(atlas), one SGD step.
        Returns statistics of the update."""
        before = self.atlas.detach().clone()
        with torch.no_grad():
            self.atlas.grad = self.accum / int(k)
        smooth = smooth_factor * U.get_first_order_reg_loss(self.atlas)
        smooth.backward()
        g = self.atlas.grad.detach()
        stats = {"grad_rms": float(torch.sqrt(torch.mean(g.double() ** 2))),
                 "smooth_loss": float(smooth.detach()), "n_accum": int(self.n_accum)}
        self.opt.step()
        self.atlas.grad = None
        with torch.no_grad():
            self.accum.zero_()
            a = self.atlas.detach().double()
            d = a - before.double()
            stats.update(delta_rms=float(torch.sqrt(torch.mean(d ** 2))), delta_max=float(d.abs().max()),
                         mean=float(a.mean()), std=float(a.std()), min=float(a.min()), max=float(a.max()))
        self.n_accum = 0
        return stats

    def numpy(self):
        return self.atlas.detach()[0, 0].float().cpu().numpy()

    def state_dict(self):
        return {"atlas": self.atlas.detach().cpu().clone(), "sgd": self.opt.state_dict(),
                "accum": self.accum.detach().cpu().clone(), "n_accum": int(self.n_accum)}

    def load_state_dict(self, st):
        dev = self.atlas.device
        with torch.no_grad():
            self.atlas.copy_(st["atlas"].to(dev))
            self.accum.copy_(st["accum"].to(dev))
        self.opt.load_state_dict(st["sgd"])
        self.n_accum = int(st["n_accum"])
        self.atlas.grad = None


# ------------------------------------------------------------------ inference helpers
def fields(model, atlas, img, amp=False):
    """No-grad (pos_flow, neg_flow) float32 of img [B, 1, X, Y, Z] against atlas [1, 1, X, Y, Z]."""
    with torch.no_grad():
        a = atlas.detach().to(img.dtype).repeat(img.shape[0], 1, 1, 1, 1)
        x = torch.cat((a, img), 1)
        with autocast(amp, x.device.type):
            pos, neg = model(x)
    return pos.float(), neg.float()


def moved_torch(img, neg_flow, id_map):
    """Aladdin's own warp of an image into atlas space: Bilinear(border)(img, neg_flow + id)."""
    with torch.no_grad():
        return BORDER(img, neg_flow + id_map)


def onehot(lab, n_class, device):
    """labels [X, Y, Z] (int) -> float32 one-hot [1, n_class, X, Y, Z] on device."""
    idx = lab.to(device).long()[None, None]
    if int(idx.max()) >= n_class or int(idx.min()) < 0:
        raise ValueError("label values outside 0..%d" % (n_class - 1))
    out = torch.zeros((1, n_class) + tuple(lab.shape), dtype=torch.float32, device=device)
    return out.scatter_(1, idx, 1.0)


def fold_pct(neg_flow):
    """% of atlas-grid voxels with det(Jacobian) <= 0 of the canonical fwd field (from neg_flow)."""
    fwd = C.flow_to_vox(neg_flow.detach().float().cpu().numpy())
    return 100.0 * float(np.mean(F.jacobian_det(fwd) <= 0))


# ------------------------------------------------------------------ RNG / checkpoints
def rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_ckpt(path, state):
    """torch.save to ``path`` atomically (temporary file + os.replace)."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, map_location="cpu"):
    return torch_load(path, map_location=map_location)
