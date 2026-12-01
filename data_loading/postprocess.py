"""Post-DALI processing in TF (design 3.3), run in the train step outside the GradientTape.

0. Intensity augmentation (optional, --intensity-aug-device tf; both classes): with an enabled
   `IntensityAugConfig` the images (never labels) get the DALI intensity chain in TF
   (`data_loading.tf_intensity_aug`) right after the float32 cast, before the flips, from a
   separate generator ``aug_generator`` (seed + `params.INTENSITY_AUG_SEED_OFFSET`), so the
   flip / pair stream of ``generator`` is the same as without it. None (default) builds no op.
0b. Synthetic contrast (optional, --synth-prob p > 0; synth-contrast design 5.2): with a
   `params.SynthConfig` of prob > 0 both classes own a third generator ``synth_generator``
   (seed + `params.SYNTH_SEED_OFFSET`) and, BEFORE step 0, replace the whole group by a
   synthetic one with probability p (`data_loading.synth`: one tf.cond on a drawn flag; the draws
   are consumed every call). Linear: the fine labels (keyword-only ``labels=``, template space,
   not warped by DALI) are synthesised and rendered with T_mm^-1 (I_i(y) = S_i(T_i^-1 y), the
   pull relation of step 2), so the targets below are exact for the synthetic images. Deform: the
   label input holds the fine ids; images are synthesised from them and the labels are mapped to
   train18 by a 256-entry gather (`synth.fine_to_train18_table`), never a one-hot of the fine
   ids. ``synth_override`` (keyword-only Python bool) forces the flag (BN recalibration). The
   batch dict gains ``synth`` (bool scalar). None / prob 0 (default) builds no op and no
   generator; the call is then exactly the code without synthesis.

Matrix flow for one linear batch (group of N images):
1. DALI emits forward matrices T_dali (and Rt_dali for rigid): 3x4, DALI axis order, DALI
   voxel coordinates (`data_loading.dali_loader`).
2. Conversion to TF centered mm (`models.transforms.dali_voxel_to_tf_mm`):
       T_mm = W (P T_dali P) W^-1,  W: DALI coordinate u (TF order) -> x = s (u - pc - (n - 1) / 2)
   so that image i satisfies I_i(y) = I(T_mm^-1 y) (pull), i.e.
   `transform_image(I, T_mm^-1)` renders what DALI rendered and `transform_image(I_i, T_mm)`
   undoes it.
3. One flip state F = diag(f_x, f_y, f_z, 1) per group: images <- tf.reverse on the flipped
   axes, T <- F T F (render and target matrices alike).
4. Targets: A_i* = barycentric_targets(T_target) = mu*^-1 T_i^-1 with
   mu* = barycenter{T_i^-1}; T_target = Rt (rigid: excludes the nuisance S_i) or T (affine).
   Pair targets P_ij* = T_target_j T_target_i^-1 for sampled ordered pairs (i, j), i != j.
5. Global transform G (design 3.2 v3.5, only with a control file): DALI already emits
   T_dali = G Rt_i S_i and Rt_dali = G Rt_i, so with the steps above
       T_target = F (G Rt_i) F (rigid) or F (G Rt_i S_i) F (affine),
       A_i* = mu*^-1 T_target_i^-1,  mu* = barycenter{T_target_i^-1},  P_ij* = T_target_j T_target_i^-1.
   The rigid pair targets become G Rt_j Rt_i^-1 G^-1 (the relative pose, conjugated by G), and
   the barycenter moves with G (mu* = mu*(G = I) G^-1 for a right-equivariant barycenter), so
   the central space is no longer close to the template pose. Nothing in this module changes
   for G: the formulas take whatever DALI emitted. The trainer passes only the first 3 (rigid)
   / 2 (affine) DALI outputs here; G_dali and control_version are for logging.

Deformable batches (milestone 6, `DeformPostprocess`): DALI emits (images, labels[, T_dali]);
images and labels are flipped with the same F, labels are one-hot encoded (train18 + background),
and ordered pairs are sampled for the pairwise Dice loss. No targets: the deformable losses are
unsupervised (Dice of warped labels, `runtime.losses.deform_loss`).

Everything is batched over the group axis and works inside tf.function. Randomness comes from
a seeded `tf.random.Generator` (deterministic for a given seed and call sequence).
"""
import os

import numpy as np
import tensorflow as tf

from data_loading import params as P
from data_loading import synth
from data_loading import tf_intensity_aug as tfa
from models import layers
from models import transforms as tfm


def dali_to_mm(m_dali, level, pixel_center=P.DALI_PIXEL_CENTER):
    """DALI voxel matrices [..., 3|4, 4] -> TF centered-mm matrices [..., 4, 4]."""
    level = P.check_level(level)
    out = tfm.dali_voxel_to_tf_mm(m_dali, P.LEVEL_SHAPE[level], P.LEVEL_SPACING[level],
                                  pixel_center=pixel_center)
    return tfm.to_homogeneous(out)


def sample_flip_axes(generator, flip_prob=(0.5, 0.5, 0.5)):
    """One flip state per group: bool [3], axis a flipped with probability flip_prob[a]."""
    probs = np.broadcast_to(np.asarray(flip_prob, np.float32), (3,))
    return generator.uniform([3], dtype=tf.float32) < tf.constant(probs)


def flip_matrix_dynamic(flip_axes, dtype=tf.float32):
    """F = diag(+-1, +-1, +-1, 1) from a bool tensor [3] (tensor version of tfm.flip_matrix)."""
    signs = tf.where(tf.convert_to_tensor(flip_axes, tf.bool), tf.constant(-1.0, dtype),
                     tf.constant(1.0, dtype))
    return tf.linalg.diag(tf.concat([signs, tf.ones([1], dtype)], axis=0))


def apply_flip(images, matrices, flip_axes):
    """Flip a group: images [N, X, Y, Z, C] reversed on the flagged axes, each matrix -> F M F.

    ``flip_axes``: bool [3] (Python or tensor). ``matrices``: list of [N, 3|4, 4] mm matrices.
    Returns (images, [F M F, ...]) with 4x4 matrices.
    """
    flags = tf.convert_to_tensor(flip_axes, tf.bool)
    for a in range(3):
        images = tf.cond(flags[a], lambda a=a, x=images: tf.reverse(x, axis=[a + 1]),
                         lambda x=images: x)
    out = []
    for m in matrices:
        m = tfm.to_homogeneous(m)
        out.append(tfm.flip_conjugate(m, flip_matrix_dynamic(flags, m.dtype)))
    return images, out


MIN_PAIRS = ("1", "n")  # --min-pairs (milestone 9 phase 2, design-m9-phase2 section 5)


def _check_min_pairs(min_pairs):
    if min_pairs not in MIN_PAIRS:
        raise ValueError("min_pairs must be one of {}, got {!r}".format(MIN_PAIRS, min_pairs))
    return min_pairs


def check_max_pairs(max_pairs):
    """--max-pairs K (retrain-prereqs design 16.3): a Python int >= 0 (0 = no cap)."""
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, (int, np.integer)) or max_pairs < 0:
        raise ValueError("max_pairs must be an int >= 0 (0 = no cap), got {!r}".format(max_pairs))
    return int(max_pairs)


def num_pairs(n, p_pair=0.1, min_pairs="1", max_pairs=0):
    """Number of sampled ordered pairs (int32 tensor): min(max(m, round(p_pair n (n - 1))),
    n (n - 1)) with floor m = 1 (``min_pairs='1'``, today) or m = n (``'n'``, the group size),
    then capped at ``max_pairs`` K when K > 0 (applied last: k = min(K, ...); retrain-prereqs
    design 16.3). K = 0 (default) builds exactly today's ops.
    """
    _check_min_pairs(min_pairs)
    max_pairs = check_max_pairs(max_pairs)
    n = tf.cast(n, tf.int32)
    total = n * (n - 1)
    k = tf.cast(tf.round(tf.cast(total, tf.float32) * float(p_pair)), tf.int32)
    floor = 1 if min_pairs == "1" else n  # Python switch: '1' builds today's ops exactly
    k = tf.minimum(tf.maximum(k, floor), total)
    if max_pairs > 0:  # Python switch: the default builds no new op (goldens)
        k = tf.minimum(k, max_pairs)
    return k


def num_pairs_static(n, p_pair=0.1, min_pairs="1", max_pairs=0):
    """`num_pairs` as a Python int for a static group size n (float32 product, half to even,
    like tf.round), e.g. for the --pair-recompute loop."""
    _check_min_pairs(min_pairs)
    max_pairs = check_max_pairs(max_pairs)
    n = int(n)
    total = n * (n - 1)
    k = int(np.round(np.float32(total) * np.float32(p_pair)))
    floor = 1 if min_pairs == "1" else n
    k = min(max(k, floor), total)
    return min(k, max_pairs) if max_pairs > 0 else k


def sample_pairs(generator, n, p_pair=0.1, min_pairs="1", max_pairs=0):
    """Sample distinct ordered pairs (i, j), i != j, without replacement. Returns int32 (i, j).

    Draws a uniform random key per ordered pair (flat index k = i (n - 1) + r) and keeps the
    `num_pairs` largest keys (top_k), so the result depends only on the generator state.
    With ``min_pairs='n'`` and exactly k == n pairs, a random n-cycle is returned instead
    (perm from the first n keys, j = roll(perm, -1)): every image is once source and once
    target. Both modes draw ONE uniform([n (n - 1)]) per call (same generator advance).
    ``max_pairs`` K > 0 caps k after the min-pairs floor (a cap landing on k == n keeps the
    cycle); the RNG draw is unchanged. Needs n >= 2.
    """
    _check_min_pairs(min_pairs)
    n = tf.cast(n, tf.int32)
    total = n * (n - 1)
    keys = generator.uniform(tf.reshape(total, [1]), dtype=tf.float32)
    k = num_pairs(n, p_pair, min_pairs, max_pairs)

    def topk():
        _, idx = tf.math.top_k(keys, k=k, sorted=True)
        i = idx // (n - 1)
        r = idx % (n - 1)
        return i, r + tf.cast(r >= i, tf.int32)

    if min_pairs == "1":
        return topk()  # identical ops and RNG use as before the option (goldens)

    def cycle():
        _, perm = tf.math.top_k(keys[:n], k=n, sorted=True)
        return perm, tf.roll(perm, shift=-1, axis=0)

    with tf.name_scope("min_pairs"):  # marker scope (tests T-G1)
        return tf.cond(tf.equal(k, n), cycle, topk)


def _intensity_aug_setup(cfg, seed):
    """(config or None, aug generator or None): only an enabled config builds the generator."""
    if cfg is None or not cfg.enabled:
        return None, None
    return cfg, tf.random.Generator.from_seed(int(seed) + P.INTENSITY_AUG_SEED_OFFSET)


def _synth_setup(cfg, seed):
    """(SynthConfig or None, synth generator or None): only prob > 0 builds the generator
    (synth-contrast design 4.4 / 5.2)."""
    if cfg is None or float(cfg.prob) == 0.0:
        return None, None
    if cfg.device not in P.SYNTH_DEVICES:
        raise ValueError("synth device must be one of {}, got {!r}".format(P.SYNTH_DEVICES, cfg.device))
    return cfg, tf.random.Generator.from_seed(int(seed) + P.SYNTH_SEED_OFFSET)


def _synth_draw(generator, cfg, n, synth_override):
    """(params dict, flag bool []): the draws are consumed whatever the flag / override."""
    prm = synth.draw_synth_params(generator, n, cfg)
    flag = prm["flag"] if synth_override is None else tf.constant(bool(synth_override))
    return prm, flag


class LinearPostprocess:
    """Post-DALI processing of one rigid/affine batch.

    Args:
      task: 'rigid' or 'affine'.
      level: 4, 2 or 1.
      flip_prob: per-axis flip probability (scalar or 3 values); 0 disables flips.
      p_pair: fraction of ordered pairs i != j sampled for the pairwise loss (at least 1).
      min_pairs: '1' (floor 1 pair, default) or 'n' (floor N pairs, sample_pairs).
      max_pairs: cap K on the sampled pairs, applied after min_pairs (0 = no cap, default).
      seed: seed of the internal tf.random.Generator (flips and pairs).
      target_iters: barycenter iterations for the targets (run to convergence).
      target_dtype: dtype of the target computation (float64 default; results are float32).
      pixel_center: DALI pixel-center convention (`params.DALI_PIXEL_CENTER`).
      intensity_aug: `params.IntensityAugConfig` to run the intensity augmentation in TF (step 0,
        own generator ``aug_generator``), or None (default: no op, ``aug_generator`` None).
      synth: `params.SynthConfig` with prob > 0 for synthetic-contrast groups (step 0b, own
        generator ``synth_generator``), or None / prob 0 (default: no op, both attributes None).

    Call with the DALI outputs ``(images, T_dali[, Rt_dali])``; the rigid task requires Rt_dali.
    ``flip_axes`` overrides the random flip state (bool [3]). Keyword-only: ``labels`` (uint8
    [N, X, Y, Z(, 1)] fine labels in template space; required with synthesis on, ignored off) and
    ``synth_override`` (None = drawn flag, Python bool = forced; ignored off). Returns a dict:
      images   float32 [N, X, Y, Z, C] (intensity-augmented if configured, flipped)
      T_render float32 [N, 4, 4] mm, the full T_i (flipped): I_i(y) = I(T_render_i^-1 y)
      T_target float32 [N, 4, 4] mm, Rt_i (rigid) or T_i (affine) (flipped)
      A_star   float32 [N, 4, 4] barycentric targets of T_target (stop_gradient)
      pair_i, pair_j int32 [P] sampled ordered pairs
      P_star   float32 [P, 4, 4] pair targets T_target_j T_target_i^-1
      flip_axes bool [3]
      synth    bool [] synthetic group (only with synthesis on)
    """

    def __init__(self, task, level, flip_prob=0.5, p_pair=0.1, seed=0, target_iters=10,
                 target_dtype=tf.float64, pixel_center=P.DALI_PIXEL_CENTER, min_pairs="1",
                 intensity_aug=None, max_pairs=0, synth=None):
        if task not in P.TASKS:
            raise ValueError("task must be one of {}, got {!r}".format(P.TASKS, task))
        self.task = task
        self.level = P.check_level(level)
        self.flip_prob = np.broadcast_to(np.asarray(flip_prob, np.float32), (3,)).copy()
        self.p_pair = float(p_pair)
        self.min_pairs = _check_min_pairs(min_pairs)
        self.max_pairs = check_max_pairs(max_pairs)
        self.target_iters = int(target_iters)
        self.target_dtype = target_dtype
        self.pixel_center = float(pixel_center)
        self.generator = tf.random.Generator.from_seed(int(seed))
        self.intensity_aug, self.aug_generator = _intensity_aug_setup(intensity_aug, seed)
        self.synth, self.synth_generator = _synth_setup(synth, seed)

    def __call__(self, images, t_dali, rt_dali=None, flip_axes=None, *, labels=None,
                 synth_override=None):
        images = tf.convert_to_tensor(images)
        if images.dtype != tf.float32:
            images = tf.cast(images, tf.float32)
        synth_flag = None
        if self.synth is not None:           # Python switch: synthesis off builds no op
            if labels is None:
                raise ValueError("synthesis on: labels= required")
            t_mm = dali_to_mm(t_dali, self.level, self.pixel_center)
            images, synth_flag = self._synthesize(images, labels, t_mm, synth_override)
        if self.intensity_aug is not None:   # Python switch: the default builds no op
            images = tfa.augment_group(images, self.intensity_aug, self.aug_generator)
        if self.synth is None:               # off: today's op order (t_mm after the aug)
            t_mm = dali_to_mm(t_dali, self.level, self.pixel_center)
        if self.task == "rigid":
            if rt_dali is None:
                raise ValueError("the rigid task needs Rt_dali")
            target_mm = dali_to_mm(rt_dali, self.level, self.pixel_center)
        else:
            target_mm = t_mm
        if flip_axes is None:
            flip_axes = sample_flip_axes(self.generator, self.flip_prob)
        else:
            flip_axes = tf.convert_to_tensor(flip_axes, tf.bool)
        images, (t_mm, target_mm) = apply_flip(images, [t_mm, target_mm], flip_axes)
        tgt = tf.cast(target_mm, self.target_dtype)
        a_star = tfm.barycentric_targets(tgt, self.target_iters)
        n = tf.shape(images)[0]
        pair_i, pair_j = sample_pairs(self.generator, n, self.p_pair, self.min_pairs,
                                      self.max_pairs)
        p_star = tfm.pair_targets(tgt, pair_i, pair_j)
        out = {"images": images,
               "T_render": tf.cast(t_mm, tf.float32),
               "T_target": tf.cast(target_mm, tf.float32),
               "A_star": tf.cast(a_star, tf.float32),
               "pair_i": pair_i, "pair_j": pair_j,
               "P_star": tf.cast(p_star, tf.float32),
               "flip_axes": flip_axes}
        if synth_flag is not None:
            out["synth"] = synth_flag
        return out

    def _synthesize(self, images, labels, t_mm, synth_override):
        """Step 0b (linear): (images or the rendered synthetic group, flag). The synthetic
        group is built from the template-space fine labels and rendered per image with
        `transform_image(S_i, T_mm_i^-1)` (pull: I_i(y) = S_i(T_i^-1 y), module step 2)."""
        prm, flag = _synth_draw(self.synth_generator, self.synth, tf.shape(images)[0],
                                synth_override)
        spacing = P.LEVEL_SPACING[self.level]

        def render_one(e):
            inv = tfm.affine_inverse(e[1])[None]
            return layers.transform_image(e[0][None], inv, spacing, interpolation="linear",
                                          fill_value=0.0)[0]

        def render(group):
            return tf.map_fn(render_one, (group, t_mm), parallel_iterations=1,
                             fn_output_signature=tf.TensorSpec(group.shape[1:], tf.float32))

        out = synth.maybe_synthesize(images, labels, flag, prm, self.synth, self.level, render)
        return out, flag


class DeformPostprocess:
    """Post-DALI processing of one deformable batch (milestone 6), outside the GradientTape.

    One flip state F per group, applied identically (tf.reverse on the same axes) to the images
    and the label maps; train18 is left/right merged, so a flip needs no label swap. Labels
    become int32 [N, X, Y, Z] and a float32 one-hot [N, X, Y, Z, C]. Pairs (i, j), i != j, for the
    pairwise Dice loss come from `sample_pairs` (p_pdice). With the residual affine the DALI T is
    converted to mm and conjugated: T_render = F T F (I_i(y) = I(T_render_i^-1 y)); it is for
    logging / checks only (the deformable task has no linear target).

    Args:
      level: 4, 2 or 1.
      flip_prob: per-axis flip probability (scalar or 3 values); 0 disables flips.
      p_pdice: fraction of ordered pairs sampled for the pairwise Dice loss (at least 1).
      min_pairs: '1' (floor 1 pair, default) or 'n' (floor N pairs, sample_pairs).
      max_pairs: cap K on the sampled pairs, applied after min_pairs (0 = no cap, default).
      seed: seed of the internal tf.random.Generator (flips, then pairs).
      n_classes: one-hot depth (train18 + background = `params.N_TRAIN_LABELS`).
      residual_affine: the pipeline emits T_dali (third output); then ``t_dali`` is required.
      pixel_center: DALI pixel-center convention.
      intensity_aug: `params.IntensityAugConfig` (TF intensity augmentation of the images only,
        step 0, own generator ``aug_generator``) or None (default: no op).
      synth: `params.SynthConfig` with prob > 0 (step 0b: the label input holds synthfine ids,
        images synthesised from them, labels mapped to train18 by a gather; own generator
        ``synth_generator``) or None / prob 0 (default: no op, both attributes None).
      with_onehot (keyword-only, default True = today's dict): False omits the ``onehot`` key
        (learned-template design 8.1: the V3 head-only step never reads it); every other key and
        the generator draws are identical.

    Call with ``(images, labels[, t_dali])``; ``flip_axes`` overrides the random flip state;
    keyword-only ``synth_override`` (None = drawn flag, Python bool = forced; ignored off).
    Returns dict: images float32 [N, X, Y, Z, C], labels int32 [N, X, Y, Z], onehot float32
    [N, X, Y, Z, n_classes] (absent with ``with_onehot`` False), pair_i / pair_j int32 [P], flip_axes bool [3] (+ T_render float32
    [N, 4, 4] mm with the residual affine; + synth bool [] with synthesis on).
    """

    def __init__(self, level, flip_prob=0.5, p_pdice=0.1, seed=0, n_classes=P.N_TRAIN_LABELS,
                 residual_affine=False, pixel_center=P.DALI_PIXEL_CENTER, min_pairs="1",
                 intensity_aug=None, max_pairs=0, synth=None, *, with_onehot=True):
        self.task = P.DEFORM_TASK
        self.with_onehot = bool(with_onehot)
        self.level = P.check_level(level)
        self.flip_prob = np.broadcast_to(np.asarray(flip_prob, np.float32), (3,)).copy()
        self.p_pdice = float(p_pdice)
        self.min_pairs = _check_min_pairs(min_pairs)
        self.max_pairs = check_max_pairs(max_pairs)
        self.n_classes = int(n_classes)
        self.residual_affine = bool(residual_affine)
        self.pixel_center = float(pixel_center)
        self.generator = tf.random.Generator.from_seed(int(seed))
        self.intensity_aug, self.aug_generator = _intensity_aug_setup(intensity_aug, seed)
        self.synth, self.synth_generator = _synth_setup(synth, seed)

    def __call__(self, images, labels, t_dali=None, flip_axes=None, *, synth_override=None):
        if self.residual_affine and t_dali is None:
            raise ValueError("residual_affine=True needs t_dali")
        if not self.residual_affine and t_dali is not None:
            raise ValueError("t_dali given but residual_affine=False")
        images = tf.convert_to_tensor(images)
        if images.dtype != tf.float32:
            images = tf.cast(images, tf.float32)
        synth_flag = None
        if self.synth is not None:           # Python switch: synthesis off builds no op
            fine = tf.convert_to_tensor(labels)
            prm, synth_flag = _synth_draw(self.synth_generator, self.synth, tf.shape(images)[0],
                                          synth_override)
            images = synth.maybe_synthesize(images, fine, synth_flag, prm, self.synth, self.level)
            labels = tf.gather(synth.fine_to_train18_table(), tf.cast(fine, tf.int32))
        if self.intensity_aug is not None:   # Python switch: images only, never labels
            images = tfa.augment_group(images, self.intensity_aug, self.aug_generator)
        labels = tf.cast(tf.convert_to_tensor(labels), tf.int32)
        if labels.shape.rank == 5:
            labels = labels[..., 0]
        if flip_axes is None:
            flip_axes = sample_flip_axes(self.generator, self.flip_prob)
        else:
            flip_axes = tf.convert_to_tensor(flip_axes, tf.bool)
        mats = [dali_to_mm(t_dali, self.level, self.pixel_center)] if self.residual_affine else []
        images, mats = apply_flip(images, mats, flip_axes)
        labels, _ = apply_flip(labels, [], flip_axes)
        n = tf.shape(images)[0]
        pair_i, pair_j = sample_pairs(self.generator, n, self.p_pdice, self.min_pairs,
                                      self.max_pairs)
        if self.with_onehot:
            out = {"images": images, "labels": labels,
                   "onehot": tf.one_hot(labels, self.n_classes, dtype=tf.float32),
                   "pair_i": pair_i, "pair_j": pair_j, "flip_axes": flip_axes}
        else:                                # Python switch: no one-hot op at all
            out = {"images": images, "labels": labels, "pair_i": pair_i, "pair_j": pair_j,
                   "flip_axes": flip_axes}
        if self.residual_affine:
            out["T_render"] = tf.cast(mats[0], tf.float32)
        if synth_flag is not None:
            out["synth"] = synth_flag
        return out


def brain_S_matrix(level, template_dir):
    """S = E[h h^T] over the template brain mask of `level` (homogeneous centered mm, float64).

    Loads ``<template_dir>/template_mask<suffix>.npy`` (suffix '', '_2', '_4') and calls
    `models.transforms.brain_second_moment` with the level's spacing.
    """
    level = P.check_level(level)
    path = os.path.join(template_dir, "template_mask%s.npy" % P.level_suffix(level))
    mask = np.load(path)
    if tuple(mask.shape[:3]) != tuple(P.LEVEL_SHAPE[level]):
        raise ValueError("%s has shape %s, expected %s for level %d"
                         % (path, mask.shape, P.LEVEL_SHAPE[level], level))
    return tfm.brain_second_moment(mask, P.LEVEL_SPACING[level])
