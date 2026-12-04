"""Differentiable Jacobian-weighted template, H1 head application and the forward template loss.

Learned-template design (`.agents/tasks/learned-template/design.md` v1.2) sections 2, 4.2, 5 and
13 ("Validation during training"); review NIT N2-4 (block signatures). All template tensors are
float32 whatever the AMP policy. The Trainer calls `forward_terms` under the name scope
`NAME_SCOPE` ('learned_template'; not 'template', which would collide with existing op names such
as template_dice) only when the template is on, so default graphs contain none of these ops.

Group sums of n members (atlas grid, [1, X, Y, Z, 1]): S_w = sum w_i, S_wW = sum w_i W_i (with
gradient), S_W = sum W_i, S_WW = sum W_i^2, S_l = sum l_i, S_c = sum c_i (stop-gradient), where
W_i = warped image I_i o phi_i, J_i = det D phi_i (`diffeo.jacobian_determinant_full`),
w_i = relu(J_i) (stop-gradient with ``jacobian_grad`` False), c_i = [W_i > 0], l_i = log(max(J_i,
1e-3)). `group_stats`: A_J = S_wW / S_w where S_w > 1e-6 else S_W / n (scripts/atlas_jacw.py
rule, `tf.where` with a safe denominator so no NaN gradient leaks), M = S_W / n, SD unbiased
(max(n - 1, 1)), L = S_l / n, support = S_c / n, mask = support >= 0.5. LOO for member i: the sums
minus member i's contributions, n' = N - 1.

`apply_head` (shared by training, validation and inference): x = concat[(sg(A) - m)/s,
(M - m)/s, SD/s, clip(L, -3, 3)] with m / s = masked mean / max(masked std, 1e-3) of sg(A);
Delta = s * head(x) * support (0 without a head); T = A + Delta.

`forward_terms` (design 4.2 steps 1-5): J inside one tf.recompute_grad block; then a static
per-subject chain of tf.recompute_grad blocks (the `losses.pair_terms_recompute` pattern:
pass-through identities FIRST, the subject index as a float block input, gathers from the block
ARGUMENTS, a data-dependent zero added to the last block's result). Block arguments
(``grad_fields``): True (V1 / V2) -> (S2 = concat[S_wW, S_w], W, w, u_inv[, S_wP, P], idx);
False (V3, N2-4) -> (S2[, S_wP], idx) with W, w, u_inv, P captured as stop-gradient constants.
Per block: LOO (or inclusive) statistics, head, F_i = warp(T, u_inv_i) (lean sampler, gradient
to T and u_inv_i), lncc_i = masked mean squared LNCC of F_i vs I_i over ncc_roi(labels_i > 0),
signed LNCC (no gradient), anchor_i = sum(support (Delta/s)^2) / max(sum(support), 1), optional
forward soft Dice of warp((S_wP - w_i P_i) / max(S_w - w_i, 1e-6), u_inv_i) vs one-hot_i.
`forward_terms_reference` computes the same terms without recompute and without the chain (tests).

`validation_metrics`: eager, image by image, inclusive and LOO forward LNCC with the mean M, A_J
and (head) T_G, delta_rms_rel and overshoot_frac, plus the inclusive volumes for the PNG.
"""
import numpy as np
import tensorflow as tf

from models import diffeo
from runtime import losses

NAME_SCOPE = "learned_template"
# Train-step result keys (logged as train_deform/<key> window means). A step returns the subset
# that applies: fwd_dice only with lambda_fwd_dice > 0; anchor / delta_* only with a head.
# tests/gpu/check_mixed_run.TEMPLATE_TRAIN_KEYS mirrors this tuple (a test keeps them equal).
TRAIN_LOG_KEYS = ("fwd_ncc", "fwd_ncc_signed", "fwd_ncc_loss", "fwd_dice", "anchor", "delta_rms_rel",
                  "delta_max_abs", "template_scale", "zero_weight_frac")
HEAD_LOG_KEYS = ("anchor", "delta_rms_rel", "delta_max_abs")
# Validation keys (val_<set>/<key>, means over the validation groups); *_learned only with a head.
VAL_KEYS = ("fwd_lncc_mean", "fwd_lncc_jacw", "fwd_lncc_learned", "fwd_lncc_mean_loo", "fwd_lncc_jacw_loo",
            "fwd_lncc_learned_loo", "delta_rms_rel", "overshoot_frac")
W_EPS = 1e-6                # S_w threshold of the A_J mean fallback (scripts/atlas_jacw.py)
SCALE_FLOOR = 1e-3          # s = max(masked std of sg(A), 1e-3)
LOGJ_FLOOR = 1e-3           # l = log(max(J, 1e-3))
LOGJ_CLIP = 3.0             # head input channel 4 = clip(L, -3, 3)
MASK_SUPPORT = 0.5          # atlas mask = support >= 0.5 (the evaluator's rule)
OVERSHOOT_SD = 2.5          # overshoot_frac: T outside [M - 2.5 SD, M + 2.5 SD]
# Per-subject result vector of one block (index order).
_R_KEYS = ("lncc", "signed", "anchor", "dice", "delta_ms", "delta_max", "scale", "zero_frac")
_R = {k: i for i, k in enumerate(_R_KEYS)}


def _vol(x):
    x = tf.cast(tf.convert_to_tensor(x), tf.float32)
    return x[..., None] if x.shape.rank == 4 else x


def min_group_size(fwd_mode):
    """Smallest training group of a forward-template mode: 3 for 'loo' (n' >= 2), 2 inclusive."""
    return 3 if fwd_mode == "loo" else 2


# ---------------------------------------------------------------------------- statistics
def group_stats(S_wW, S_w, S_W, S_WW, S_l, S_c, n):
    """Template statistics of a set of n members from its sums ([1, X, Y, Z, 1] each): dict
    A (= A_J), M, SD, L, support, mask (module docstring formulas)."""
    n = float(n)
    S_w = tf.convert_to_tensor(S_w)
    ok = S_w > W_EPS
    den = tf.where(ok, S_w, tf.ones_like(S_w))
    M = S_W / n
    A = tf.where(ok, S_wW / den, M)
    var = tf.maximum(S_WW - n * tf.square(M), 0.0) / max(n - 1.0, 1.0)
    support = S_c / n
    return {"A": A, "M": M, "SD": tf.sqrt(var), "L": S_l / n, "support": support,
            "mask": tf.cast(support >= MASK_SUPPORT, support.dtype)}


def head_inputs(A, M, SD, L, mask):
    """(x [1, X, Y, Z, 4], m, s): the normalised head input (stop-gradient everywhere) and the
    masked mean m / scale s = max(masked std, 1e-3) of sg(A) (scalars)."""
    A = tf.stop_gradient(A)
    M, SD, L, mask = (tf.stop_gradient(t) for t in (M, SD, L, mask))
    cnt = tf.maximum(tf.reduce_sum(mask), 1.0)
    m = tf.reduce_sum(mask * A) / cnt
    s = tf.maximum(tf.sqrt(tf.reduce_sum(mask * tf.square(A - m)) / cnt), SCALE_FLOOR)
    x = tf.concat([(A - m) / s, (M - m) / s, SD / s, tf.clip_by_value(L, -LOGJ_CLIP, LOGJ_CLIP)], axis=-1)
    return tf.stop_gradient(x), tf.stop_gradient(m), tf.stop_gradient(s)


def apply_head(head, A, M, SD, L, support, mask):
    """(T, Delta, m, s): Delta = s * head(x) * support (zeros without a head), T = A + Delta."""
    x, m, s = head_inputs(A, M, SD, L, mask)
    if head is None:
        return A, tf.zeros_like(A), m, s
    delta = s * tf.cast(head(x), A.dtype) * tf.stop_gradient(support)
    return A + delta, delta, m, s


# ---------------------------------------------------------------------------- forward terms
def _prepare(u, W, cfg, jac_fn):
    """Jacobian weights, stop-gradient stacks and the group sums of a training group."""
    u = tf.cast(tf.convert_to_tensor(u), tf.float32)
    W = _vol(W)
    J = jac_fn(u)
    w = tf.nn.relu(J)[..., None]
    if not cfg.jacobian_grad:
        w = tf.stop_gradient(w)
    W_sg = tf.stop_gradient(W)
    c = tf.cast(W_sg > 0, tf.float32)
    l = tf.math.log(tf.maximum(tf.stop_gradient(J), LOGJ_FLOOR))[..., None]

    def total(x):
        return tf.reduce_sum(x, axis=0, keepdims=True)

    k = {"S_W": total(W_sg), "S_WW": total(tf.square(W_sg)), "S_l": total(l), "S_c": total(c),
         "l": l, "c": c}
    S2 = tf.concat([total(w * W), total(w)], axis=-1)
    return W, w, S2, k


def warped_inputs(u, images, onehot=None, lean_sampler=False):
    """(W, warped one-hot or None): the warps `losses.deform_loss(return_warped=True[,
    return_warped_onehot=True])` returns, recomputed from the fields (the Trainer's split
    backward, lt-memfix): images (and one-hot) cast to float32 u's dtype, warped with the lean
    sampler without an image gradient when ``lean_sampler``, else with the default sampler."""
    u = losses._float(u)
    kw = {"lean": True, "lean_images_grad": False} if lean_sampler else {}
    W = diffeo.warp(tf.cast(losses._float(images), u.dtype), u, **kw)
    P = None if onehot is None else diffeo.warp(tf.cast(onehot, u.dtype), u, **kw)
    return W, P


def _check_group(n, cfg):
    if n is None:
        raise ValueError("forward_terms needs a static group size")
    need = min_group_size(cfg.fwd_mode)
    if n < need:
        raise ValueError("forward template mode %r needs a group of >= %d images, got %d"
                         % (cfg.fwd_mode, need, n))


def _member_terms(idx_f, S2, W, w, u_inv, S_wP, P, k, head, cfg, window, n_total):
    """Result vector [len(_R_KEYS)] of member round(idx_f) (one subject's LOO / inclusive terms)."""
    i = tf.reshape(tf.cast(tf.round(idx_f), tf.int32), [1])
    W_i, w_i, ui = tf.gather(W, i), tf.gather(w, i), tf.gather(u_inv, i)
    if cfg.fwd_mode == "loo":
        S2m = S2 - tf.concat([w_i * W_i, w_i], axis=-1)
        W_sg = tf.stop_gradient(W_i)
        st = group_stats(S2m[..., :1], S2m[..., 1:2], k["S_W"] - W_sg, k["S_WW"] - tf.square(W_sg),
                         k["S_l"] - tf.gather(k["l"], i), k["S_c"] - tf.gather(k["c"], i), n_total - 1)
    else:
        S2m = S2
        st = group_stats(S2[..., :1], S2[..., 1:2], k["S_W"], k["S_WW"], k["S_l"], k["S_c"], n_total)
    T, delta, _, s = apply_head(head, st["A"], st["M"], st["SD"], st["L"], st["support"], st["mask"])
    F_i = diffeo.warp(T, ui, lean=True, lean_images_grad=True)
    I_i = tf.gather(k["images"], i)
    fg = tf.cast(tf.gather(k["labels"], i) > 0, tf.float32)
    roi = losses.ncc_roi(fg[..., None] if fg.shape.rank == 4 else fg, window)
    lncc = losses.masked_mean(losses.local_ncc(F_i, I_i, window), roi)[0]
    signed = tf.stop_gradient(losses.masked_mean(
        losses.local_ncc(tf.stop_gradient(F_i), I_i, window, signed=True), roi)[0])
    sup = tf.stop_gradient(st["support"])
    rel = delta / s
    anchor = tf.reduce_sum(sup * tf.square(rel)) / tf.maximum(tf.reduce_sum(sup), 1.0)
    mask = tf.stop_gradient(st["mask"])
    cnt = tf.maximum(tf.reduce_sum(mask), 1.0)
    delta_ms = tf.stop_gradient(tf.reduce_sum(mask * tf.square(rel)) / cnt)
    delta_max = tf.stop_gradient(tf.reduce_max(tf.abs(delta)))
    zero = tf.cast(tf.stop_gradient(S2m[..., 1:2]) <= W_EPS, tf.float32)
    zero_frac = tf.reduce_sum(mask * zero) / cnt
    if P is not None:
        P_i = tf.gather(P, i)
        num = S_wP - w_i * P_i if cfg.fwd_mode == "loo" else S_wP
        p_tmpl = num / tf.maximum(S2m[..., 1:2], W_EPS)
        moved = diffeo.warp(p_tmpl, ui, lean=True, lean_images_grad=True)
        dice = losses._soft_dice_lean(moved, tf.gather(k["onehot"], i))[0]
    else:
        dice = tf.constant(0.0, tf.float32)
    return tf.stack([lncc, signed, anchor, dice, delta_ms, delta_max, s, zero_frac])


def _summarise(R, head, fdice):
    """Losses and logs from the stacked per-subject results R [N, len(_R_KEYS)]."""
    col = {kk: R[:, j] for kk, j in _R.items()}
    fwd_ncc_loss = tf.reduce_mean(1.0 - col["lncc"])
    out = {"fwd_ncc_loss": fwd_ncc_loss,
           "fwd_dice_loss": tf.reduce_mean(1.0 - col["dice"]) if fdice else tf.constant(0.0, tf.float32),
           "anchor": tf.reduce_mean(col["anchor"]) if head is not None else tf.constant(0.0, tf.float32)}
    logs = {"fwd_ncc": tf.reduce_mean(col["lncc"]), "fwd_ncc_signed": tf.reduce_mean(col["signed"]),
            "fwd_ncc_loss": fwd_ncc_loss, "template_scale": tf.reduce_mean(col["scale"]),
            "zero_weight_frac": tf.reduce_mean(col["zero_frac"])}
    if fdice:
        logs["fwd_dice"] = tf.reduce_mean(col["dice"])
    if head is not None:
        logs.update(anchor=out["anchor"], delta_rms_rel=tf.sqrt(tf.reduce_mean(col["delta_ms"])),
                    delta_max_abs=tf.reduce_max(col["delta_max"]))
    out["logs"] = logs
    return out


def _consts(k, images, labels, onehot):
    k = dict(k)
    k["images"] = _vol(images)
    k["labels"] = tf.convert_to_tensor(labels)
    if onehot is not None:
        k["onehot"] = tf.cast(onehot, tf.float32)
    return k


def _fdice_inputs(warped_onehot, onehot, cfg):
    fdice = cfg.lambda_fwd_dice > 0
    if fdice and (warped_onehot is None or onehot is None):
        raise ValueError("forward Dice (lambda_fwd_dice > 0) needs warped_onehot and onehot")
    return fdice


def forward_terms(u, u_inv, W, images, labels, head, cfg, window, warped_onehot=None, onehot=None,
                  grad_fields=True):
    """Forward template terms of one training group (module docstring; design 4.2).

    u, u_inv: composed fields float32 [N, X, Y, Z, 3]; W: warped images [N, X, Y, Z, 1] (gradient
    to u); images [N, X, Y, Z, 1]; labels int [N, X, Y, Z(, 1)]; head: `TemplateHead` or None;
    cfg: `models.template_config.TemplateConfig`; window: LNCC window; warped_onehot / onehot
    [N, X, Y, Z, C] (forward Dice only); grad_fields: block-argument signature (N2-4).
    Returns {'fwd_ncc_loss', 'fwd_dice_loss' (0 off), 'anchor' (0 without a head), 'logs'}.
    ValueError for N < 3 (loo) / N < 2 (inclusive)."""
    n = u.shape[0]
    _check_group(n, cfg)
    fdice = _fdice_inputs(warped_onehot, onehot, cfg)
    W, w, S2, k = _prepare(u, W, cfg, tf.recompute_grad(diffeo.jacobian_determinant_full))
    k = _consts(k, images, labels, onehot)
    u_inv = tf.cast(u_inv, tf.float32)
    P = S_wP = None
    if fdice:
        P = tf.cast(warped_onehot, tf.float32)
        S_wP = tf.recompute_grad(lambda a, b: tf.reduce_sum(a * b, axis=0, keepdims=True))(w, P)

    def terms(idx, S2_, W_, w_, ui_, SP_, P_):
        return _member_terms(idx, S2_, W_, w_, ui_, SP_, P_, k, head, cfg, window, n)

    if grad_fields:
        if fdice:
            def block(S2_, W_, w_, ui_, SP_, P_, idx):
                r = terms(idx, S2_, W_, w_, ui_, SP_, P_)
                return (tf.identity(S2_), tf.identity(W_), tf.identity(w_), tf.identity(ui_),
                        tf.identity(SP_), tf.identity(P_), r)
            carry = [S2, W, w, u_inv, S_wP, P]
        else:
            def block(S2_, W_, w_, ui_, idx):
                r = terms(idx, S2_, W_, w_, ui_, None, None)
                return tf.identity(S2_), tf.identity(W_), tf.identity(w_), tf.identity(ui_), r
            carry = [S2, W, w, u_inv]
    else:
        W_c, w_c, ui_c = tf.stop_gradient(W), tf.stop_gradient(w), tf.stop_gradient(u_inv)
        P_c = None if P is None else tf.stop_gradient(P)
        if fdice:
            def block(S2_, SP_, idx):
                r = terms(idx, S2_, W_c, w_c, ui_c, SP_, P_c)
                return tf.identity(S2_), tf.identity(SP_), r
            carry = [S2, S_wP]
        else:
            def block(S2_, idx):
                r = terms(idx, S2_, W_c, w_c, ui_c, None, None)
                return tf.identity(S2_), r
            carry = [S2]

    run = tf.recompute_grad(block)
    rs = []
    for i in range(int(n)):
        outs = run(*(carry + [tf.constant(float(i), tf.float32)]))
        carry, r = list(outs[:-1]), outs[-1]
        rs.append(r)
    # The last block's pass-through must reach the loss so its backward gets a (zero) first-output
    # gradient: + s * z with z a data-dependent zero (`losses.pair_terms_recompute`).
    s = tf.add_n([tf.reduce_sum(c[:1, :1, :1, :1, :1]) for c in carry])
    z = tf.where(tf.equal(s, s), tf.zeros_like(s), tf.ones_like(s))
    rs[-1] = rs[-1] + s * z
    return _summarise(tf.stack(rs), head, fdice)


def forward_terms_reference(u, u_inv, W, images, labels, head, cfg, window, warped_onehot=None,
                            onehot=None, grad_fields=True):
    """`forward_terms` without tf.recompute_grad and without the chain (plain loop, all
    intermediates kept): the ground truth of test 4b; never used by the Trainer."""
    n = u.shape[0]
    _check_group(n, cfg)
    fdice = _fdice_inputs(warped_onehot, onehot, cfg)
    W, w, S2, k = _prepare(u, W, cfg, diffeo.jacobian_determinant_full)
    k = _consts(k, images, labels, onehot)
    u_inv = tf.cast(u_inv, tf.float32)
    P = S_wP = None
    if fdice:
        P = tf.cast(warped_onehot, tf.float32)
        S_wP = tf.reduce_sum(w * P, axis=0, keepdims=True)
    if not grad_fields:
        W, w, u_inv = tf.stop_gradient(W), tf.stop_gradient(w), tf.stop_gradient(u_inv)
        P = None if P is None else tf.stop_gradient(P)
    rs = [_member_terms(tf.constant(float(i), tf.float32), S2, W, w, u_inv, S_wP, P, k, head, cfg, window, n)
          for i in range(int(n))]
    return _summarise(tf.stack(rs), head, fdice)


# ---------------------------------------------------------------------------- validation
def validation_metrics(images, u, u_inv, labels, head, cfg, window):
    """Eager forward-template metrics of one validation group, image by image (at most one
    image's warps alive). images [N, X, Y, Z(, 1)], u / u_inv [N, X, Y, Z, 3], labels
    [N, X, Y, Z(, 1)]. Returns (metrics, volumes): metrics {fwd_lncc_mean, fwd_lncc_jacw
    (+ fwd_lncc_learned with a head), the same with _loo (N >= 2), delta_rms_rel, overshoot_frac}
    (floats; squared LNCC over ncc_roi(labels > 0), training definition), volumes {mean, jacw,
    learned, delta} float32 numpy [X, Y, Z] of the inclusive group template. ``cfg`` is accepted
    for symmetry with `forward_terms` (validation always uses both modes)."""
    del cfg
    imgs = np.asarray(images, np.float32)
    if imgs.ndim == 4:
        imgs = imgs[..., None]
    lab = np.asarray(labels)
    if lab.ndim == 5:
        lab = lab[..., 0]
    u = tf.convert_to_tensor(u, tf.float32)
    u_inv = tf.convert_to_tensor(u_inv, tf.float32)
    n = int(imgs.shape[0])

    def member(i):
        W = diffeo.warp(tf.constant(imgs[i:i + 1]), u[i:i + 1])
        J = diffeo.jacobian_determinant_full(u[i:i + 1])
        return {"wW": tf.nn.relu(J)[..., None] * W, "w": tf.nn.relu(J)[..., None], "W": W,
                "WW": tf.square(W), "l": tf.math.log(tf.maximum(J, LOGJ_FLOOR))[..., None],
                "c": tf.cast(W > 0, tf.float32)}

    keys = ("wW", "w", "W", "WW", "l", "c")
    tot = None
    for i in range(n):
        m = member(i)
        tot = dict(m) if tot is None else {kk: tot[kk] + m[kk] for kk in keys}

    def stats(sums, nn):
        return group_stats(sums["wW"], sums["w"], sums["W"], sums["WW"], sums["l"], sums["c"], nn)

    def templates(st):
        T, delta, _, s = apply_head(head, st["A"], st["M"], st["SD"], st["L"], st["support"], st["mask"])
        out = {"mean": st["M"], "jacw": st["A"]}
        if head is not None:
            out["learned"] = T
        return out, T, delta, s

    full = stats(tot, n)
    incl, T, delta, s = templates(full)
    acc = {}

    def add(key, v):
        acc.setdefault(key, []).append(float(v))

    for i in range(n):
        I_i = tf.constant(imgs[i:i + 1])
        roi = losses.ncc_roi(tf.constant((lab[i:i + 1] > 0).astype(np.float32))[..., None], window)
        ui = u_inv[i:i + 1]

        def lncc(t):
            return losses.masked_mean(losses.local_ncc(diffeo.warp(t, ui), I_i, window), roi)[0]

        for name, t in incl.items():
            add("fwd_lncc_%s" % name, lncc(t))
        if n >= 2:
            m = member(i)
            loo, _, _, _ = templates(stats({kk: tot[kk] - m[kk] for kk in keys}, n - 1))
            for name, t in loo.items():
                add("fwd_lncc_%s_loo" % name, lncc(t))
    mask = full["mask"]
    cnt = max(float(tf.reduce_sum(mask)), 1.0)
    metrics = {kk: float(np.mean(v)) for kk, v in acc.items()}
    metrics["delta_rms_rel"] = float(np.sqrt(float(tf.reduce_sum(mask * tf.square(delta / s))) / cnt))
    lo, hi = full["M"] - OVERSHOOT_SD * full["SD"], full["M"] + OVERSHOOT_SD * full["SD"]
    over = tf.cast(tf.logical_or(T < lo, T > hi), tf.float32)
    metrics["overshoot_frac"] = float(tf.reduce_sum(mask * over)) / cnt
    vols = {"mean": full["M"], "jacw": full["A"], "learned": T, "delta": delta}
    volumes = {kk: np.asarray(v.numpy()[0, ..., 0], np.float32) for kk, v in vols.items()}
    return metrics, volumes
