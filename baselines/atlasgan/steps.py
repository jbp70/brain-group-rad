"""Atlas-GAN training steps, transcribed from upstream train_script.py (neel-dey/Atlas-GAN at 4f30012):
``gen_train_step`` (L316-421) and ``disc_train_step`` (L424-527), unconditional branch.

Differences from the upstream functions (the computation is the same; selftest check U8 runs one D and
one G step of both from identical weights and compares losses, weights and Adam slots):
- the augmentation draws (flip choices, left-right uniform, translations) are explicit inputs
  (baselines/atlasgan/data.iteration_draws) instead of tf.random calls; fakes and reals share the
  left-right draw and the translation, as in the traced upstream step;
- no TensorBoard summaries; the steps return their loss scalars (the host loop logs them);
- the registration-only zeros of ``step < start_step`` take the discriminator's output shape instead of
  the hardcoded (batch_size, 10, 12, 10, 1) of a 160x192x160 grid;
- ``gen_outside_tape`` (default False = upstream) runs the D step's generator forward outside the
  gradient tape: same numbers (D gradients only), less memory.

Iteration t of training = disc_step(...) (when t >= start_step) then gen_step(...), as train_script.fit.
"""
import numpy as np
import tensorflow as tf

from baselines.atlasgan.third_party.atlasgan_neeldey.discriminator_augmentations import disc_augment
from baselines.atlasgan.third_party.atlasgan_neeldey.losses import discriminator_loss, generator_loss
from baselines.atlasgan.third_party.atlasgan_neeldey.optimizers import get_optimizers

__all__ = ["make_steps", "get_optimizers", "G_LOSS_KEYS", "D_LOSS_KEYS"]

G_LOSS_KEYS = ("g_total", "g_gan", "g_smooth", "g_mag", "g_sim", "g_movmag", "g_tv")
D_LOSS_KEYS = ("d_total", "d_loss", "d_gp")


def make_steps(generator, discriminator, g_opt, d_opt, loss_wts=(0.1, 1.0, 0.0), reg_loss="NCC", lambda_gp=5e-4,
               lazy_reg=1, start_step=0, batch_size=1, gen_outside_tape=False):
    """-> (disc_step, gen_step), two tf.functions.

    disc_step(input_images, avg_input, real_images, step, real_choice, fake_choice, lr_u, shifts) -> dict
        d_total, d_loss, d_gp. images [B, X, Y, Z, 1] float32, step int64 scalar, choices int32 [1],
        lr_u float32 [1], shifts int32 [B, 3].
    gen_step(input_images, avg_input, step) -> dict g_total, g_gan, g_smooth, g_mag, g_sim, g_movmag, g_tv.

    loss_wts = (lambda_gan, lambda_reg, lambda_tv); reg_loss 'NCC' (paper) or 'NonSquareNCC'."""
    if reg_loss not in ("NCC", "NonSquareNCC"):
        raise ValueError("reg_loss must be NCC or NonSquareNCC, got %r" % (reg_loss,))
    g_loss_wts = [float(w) for w in loss_wts]
    if len(g_loss_wts) != 3:
        raise ValueError("loss_wts must be (lambda_gan, lambda_reg, lambda_tv), got %r" % (loss_wts,))
    lambda_gp = float(lambda_gp)
    lazy_reg = int(lazy_reg)
    start_step = int(start_step)
    zeros_shape = (int(batch_size),) + tuple(int(d) for d in discriminator.output_shape[1:])

    @tf.function
    def gen_step(input_images, avg_input, step):
        with tf.GradientTape() as gen_tape:
            # Generator forward pass: moved templates, moving average of the displacements,
            # templates (sharp_atlases) and half-resolution displacements:
            moved_atlases, disp_fields_ms, sharp_atlases, disp_fields = generator(
                [input_images, avg_input], training=True,
            )

            # Not used in paper. If pretraining the model with registration only:
            if step < start_step:
                d_logits_fake_local = tf.zeros(zeros_shape)
            else:
                d_logits_fake_local = discriminator(moved_atlases, training=True)

            (gen_total_loss, gen_gan_loss, gen_smoothness_loss, gen_mag_loss,
             gen_sim_loss, gen_moving_mag_loss, gen_tv_loss) = generator_loss(
                d_logits_fake_local,
                disp_fields_ms,
                disp_fields,
                moved_atlases,
                input_images,
                step,
                sharp_atlases,
                g_loss_wts,
                start_step=start_step,
                reg_loss_type=reg_loss,
            )

        generator_gradients = gen_tape.gradient(gen_total_loss, generator.trainable_variables)
        g_opt.apply_gradients(zip(generator_gradients, generator.trainable_variables))
        return {"g_total": gen_total_loss, "g_gan": gen_gan_loss, "g_smooth": gen_smoothness_loss,
                "g_mag": gen_mag_loss, "g_sim": gen_sim_loss, "g_movmag": gen_moving_mag_loss, "g_tv": gen_tv_loss}

    @tf.function
    def disc_step(input_images, avg_input, real_images, step, real_choice, fake_choice, lr_u, shifts):
        if gen_outside_tape:
            moved_atlases, _, _, _ = generator([input_images, avg_input], training=True)

        with tf.GradientTape() as disc_tape:
            if not gen_outside_tape:
                # Generator forward pass (upstream: inside the tape):
                moved_atlases, _, _, _ = generator([input_images, avg_input], training=True)

            # Discriminator augmentation on fakes and reals (shared lr_u / shifts, own flip choices):
            moved_atlases = disc_augment(moved_atlases, fake_choice, lr_u, shifts, intensity_mods=False)
            real_images = disc_augment(real_images, real_choice, lr_u, shifts, intensity_mods=False)

            # Discriminator forward passes (this order: spectral norm updates in place on every call):
            d_logits_real_local = discriminator(real_images, training=True)
            d_logits_fake_local = discriminator(moved_atlases, training=True)

            disc_loss = discriminator_loss(d_logits_real_local, d_logits_fake_local)

            # R1 gradient penalty (Mescheder et al. 2018) on the augmented reals:
            if lambda_gp > 0.0:
                # Every "lazy_reg" iterations compute the R1 gradient penalty:
                if (step % lazy_reg) == 0:
                    new_real_batch = 1.0 * real_images
                    with tf.GradientTape(persistent=True) as gp_tape:
                        gp_tape.watch(new_real_batch)
                        d_logits_real_local_new = discriminator(new_real_batch, training=True)

                    grad = gp_tape.gradient(d_logits_real_local_new, new_real_batch)
                    grad_sqr = tf.math.square(grad)
                    grad_sqr_sum = tf.reduce_sum(grad_sqr, axis=np.arange(1, len(grad_sqr.shape)))
                    gp = (lambda_gp / 2.0) * tf.reduce_mean(grad_sqr_sum)
                else:
                    gp = 0.0
            else:
                gp = 0.0

            total_disc_loss = disc_loss + gp

        discriminator_gradients = disc_tape.gradient(total_disc_loss, discriminator.trainable_variables)
        d_opt.apply_gradients(zip(discriminator_gradients, discriminator.trainable_variables))
        return {"d_total": total_disc_loss, "d_loss": disc_loss, "d_gp": tf.convert_to_tensor(gp, tf.float32)}

    return disc_step, gen_step
