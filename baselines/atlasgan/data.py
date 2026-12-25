"""Atlas-GAN training data helpers (numpy only, Python 3.8).

Per-iteration random draws. Upstream (train_script.py, src/data_generators.py) draws the image indices
from one global numpy stream (``np.random.choice(n, batch_size)``) and the discriminator augmentation
(flip choices, left-right flip, translation) from TF's global stateful generator. Here every training
iteration t has its own numpy stream ``np.random.RandomState([seed, t])`` (same distributions), so
prefetching and an exact resume need no RNG state, and the augmentation draws are explicit inputs of
the discriminator step (baselines/atlasgan/steps.py).

Inside one upstream discriminator step the augmentation of the fakes and of the reals runs through
the same traced ``disc_augment`` (identical random-op seeds), so both get the SAME left-right flip and
the SAME translation; only the two flip choices differ. ``iteration_draws`` reproduces that: one
``lr_u`` and one ``shifts`` per iteration, shared by fakes and reals.
"""
import numpy as np

AUG_RATIO = 0.05  # translation bound = ratio x size (upstream rand_translation)


def translation_bounds(shape, ratio=AUG_RATIO):
    """Per-axis translation bound s_d of upstream rand_translation: int(float32(n_d) * ratio + 0.5)
    in float32 (160x224x192 -> (8, 11, 10); 32x48x32 -> (2, 2, 2))."""
    return tuple(int(np.float32(n) * np.float32(ratio) + np.float32(0.5)) for n in shape)


def iteration_draws(seed, iteration, n_images, shape, batch_size=1):
    """Random draws of one training iteration from ``np.random.RandomState([seed, iteration])``.

    Drawn in this order (do not reorder: resumed runs must see the same draws):
    d_target, d_real, g_target  int64 [B] image indices in [0, n_images) (with replacement)
    real_choice, fake_choice    int32 [1] flip choices in {0, 1, 2, 3}
    lr_u                        float32 [1] uniform [0, 1): left-right flip of fakes AND reals when > 0.5
    shifts                      int32 [B, 3], column d uniform in [-s_d, s_d] (translation_bounds(shape)),
                                shared by fakes and reals
    Returns a dict with these keys."""
    seed, iteration, n_images, batch_size = int(seed), int(iteration), int(n_images), int(batch_size)
    if seed < 0 or iteration < 0:
        raise ValueError("seed and iteration must be >= 0, got %d, %d" % (seed, iteration))
    if n_images < 1 or batch_size < 1:
        raise ValueError("n_images and batch_size must be >= 1, got %d, %d" % (n_images, batch_size))
    bounds = translation_bounds(shape)
    rs = np.random.RandomState([seed, iteration])
    out = {}
    for key in ("d_target", "d_real", "g_target"):
        out[key] = rs.randint(0, n_images, batch_size).astype(np.int64)
    out["real_choice"] = rs.randint(0, 4, 1).astype(np.int32)
    out["fake_choice"] = rs.randint(0, 4, 1).astype(np.int32)
    out["lr_u"] = rs.uniform(size=1).astype(np.float32)
    shifts = np.zeros((batch_size, 3), np.int32)
    for d, s in enumerate(bounds):
        shifts[:, d] = rs.randint(-s, s + 1, batch_size)
    out["shifts"] = shifts
    return out
