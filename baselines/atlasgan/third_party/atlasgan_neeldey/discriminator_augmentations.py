# [bgr] Modified from neel-dey/Atlas-GAN src/discriminator_augmentations.py at commit 4f30012 (MIT License, see LICENSE here).
# [bgr] Changes are marked with '[bgr]' and listed in README.md; UPSTREAM.diff = diff vs upstream.
# [bgr] Upstream: https://github.com/neel-dey/Atlas-GAN/blob/4f30012d742432c9f565c1676a2fce1342a61e1f/src/discriminator_augmentations.py
"""
Functions for Differentiable Discriminator Augmentation.

Augmentation functions taken and modified for 3D neuroimages from
github.com/mit-han-lab/data-efficient-gans/blob/master/DiffAugment_tf.py

"""

import tensorflow as tf


@tf.function
def disc_augment(image_batch, flip_choice, lr_u, shifts, intensity_mods=False):  # [bgr] + lr_u, shifts
    """
    Return augmented training arrays. Args:
        image_batch: tf tensor of batch to augment
        flip_choice: tf tensor containing (int) choice of flip augmentation.
        lr_u: [bgr] float32 [1] uniform draw in [0, 1); left-right flip when > 0.5 (drawn by the caller).
        shifts: [bgr] int32 [B, 3] translations in voxels along axes 1-3 (drawn by the caller).
        intensity_mods: bool indicating whether to use intensity augmentation.
    """

    # 50% of the time do random left-right reflections:
    if lr_u > 0.5:  # [bgr] was: if tf.random.uniform((1,)) > 0.5:
        image_batch = tf.reverse(image_batch, axis=[3])

    # Other flips
    # TODO: figure out a cleaner way of doing this
    if flip_choice == 0:
        pass
    elif flip_choice == 1:
        image_batch = tf.reverse(image_batch, axis=[1])
    elif flip_choice == 2:
        image_batch = tf.reverse(image_batch, axis=[2])
    elif flip_choice == 3:
        image_batch = tf.reverse(tf.reverse(image_batch, axis=[2]), axis=[1])

    # Random Intensity:
    if intensity_mods:  # [bgr] never enabled upstream (train_script.py passes False); functions removed
        raise NotImplementedError('intensity_mods=True is not supported')  # [bgr]

    # Random Translation:
    image_batch = rand_translation(image_batch, shifts)  # [bgr] explicit shifts

    return image_batch


# [bgr] removed: rand_brightness, rand_saturation, rand_contrast (intensity augmentation, unused)


@tf.function
def rand_translation(x, shifts, ratio=0.05):  # [bgr] explicit shifts int32 [B, 3]
    batch_size = tf.shape(x)[0]
    image_size = tf.shape(x)[1:4]
    shift = tf.cast(tf.cast(image_size, tf.float32) * ratio + 0.5, tf.int32)

    # [bgr] The translations are drawn by the caller, uniform in [-shift, shift] (baselines/atlasgan/data.py);
    # [bgr] upstream: tf.random.uniform([batch_size, 1], -shift[d], shift[d] + 1, dtype=tf.int32) per axis.
    translation_x = shifts[:, 0:1]  # [bgr]
    translation_y = shifts[:, 1:2]  # [bgr]
    translation_z = shifts[:, 2:3]  # [bgr]

    grid_x = tf.clip_by_value(
        (tf.expand_dims(tf.range(image_size[0], dtype=tf.int32), 0) +
         translation_x + 1),
        0,
        image_size[0] + 1,
    )
    grid_y = tf.clip_by_value(
        (tf.expand_dims(tf.range(image_size[1], dtype=tf.int32), 0) +
         translation_y + 1),
        0,
        image_size[1] + 1,
    )
    grid_z = tf.clip_by_value(
        (tf.expand_dims(tf.range(image_size[2], dtype=tf.int32), 0) +
         translation_z + 1),
        0,
        image_size[2] + 1,
    )

    x = tf.gather_nd(
        tf.pad(x, [[0, 0], [1, 1], [0, 0], [0, 0], [0, 0]]),
        tf.expand_dims(grid_x, -1),
        batch_dims=1,
    )
    x = tf.transpose(
        tf.gather_nd(
            tf.pad(
                tf.transpose(x, [0, 2, 1, 3, 4]),
                [[0, 0], [1, 1], [0, 0], [0, 0], [0, 0]],
            ),
            tf.expand_dims(grid_y, -1),
            batch_dims=1,
        ),
        [0, 2, 1, 3, 4],
    )
    x = tf.transpose(
        tf.gather_nd(
            tf.pad(
                tf.transpose(x, [0, 3, 2, 1, 4]),
                [[0, 0], [1, 1], [0, 0], [0, 0], [0, 0]],
            ),
            tf.expand_dims(grid_z, -1),
            batch_dims=1,
        ),
        [0, 3, 2, 1, 4],
    )

    return x
