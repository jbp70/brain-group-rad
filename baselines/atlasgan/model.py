"""Atlas-GAN generator / discriminator (paper configuration) and the template + field read-out.

The networks are the vendored upstream builders (third_party/atlasgan_neeldey/networks.py) in the
unconditional configuration of the paper's method "Ours": gen_config 'ours', clip (foreground mask of
the linear average > 1e-2), no InstanceNorm, no spectral norm on the discriminator output, g_ch 32,
d_ch 64, default initialisation; SVF at half resolution, 5 scaling-and-squaring steps, x2 rescale.

Generator inputs [image, linear average] ([B, X, Y, Z, 1] each); outputs [moved template (template
warped to the image with inv), MeanStream of the half-resolution displacements, template, half-res
displacement]. ``TemplateFields`` reads the template and the velocity out of a sub-model that excludes
the MeanStream layer (MeanStream_old updates its state on every call, also with training=False), so
inference and validation never change training state.
"""
import numpy as np
import tensorflow as tf

from baselines.atlasgan import vxm_ops
from baselines.atlasgan.third_party.atlasgan_neeldey import networks

ARCH_DEFAULTS = dict(gen_config="ours", g_ch=32, d_ch=64, clip=True, norm_reg=False, d_snout=False,
                     init="default", int_steps=5, zoom=2.0)


def check_shape(shape):
    """3 ints, each >= 32 and divisible by 16 (four stride-2 levels) -> tuple; else ValueError."""
    try:
        s = tuple(int(d) for d in shape)
    except (TypeError, ValueError):
        raise ValueError("shape must be 3 integers, got %r" % (shape,))
    if len(s) != 3 or any(d < 32 or d % 16 for d in s):
        raise ValueError("shape must be 3 sizes >= 32 and divisible by 16, got %s" % (s,))
    return s


def build_generator(shape, g_ch=32, gen_config="ours", clip=True, init="default"):
    """Unconditional Atlas-GAN generator for a grid ``shape`` (paper configuration by default)."""
    shape = check_shape(shape)
    if gen_config != "ours":
        raise ValueError("only gen_config 'ours' is supported, got %r" % (gen_config,))
    return networks.Generator(ch=int(g_ch), atlas_model=gen_config, conditional=False, normreg=False,
                              clip_bckgnd=bool(clip), initialization=init, n_condns=1,
                              input_resolution=[shape[0], shape[1], shape[2], 1])


def build_discriminator(shape, d_ch=64, d_snout=False, init="default"):
    """Unconditional Atlas-GAN discriminator (patch logits [B, X/16, Y/16, Z/16, 1])."""
    shape = check_shape(shape)
    return networks.Discriminator(ch=int(d_ch), conditional=False, sn_out=bool(d_snout), initialization=init,
                                  n_condns=1, input_resolution=[shape[0], shape[1], shape[2], 1])


def _vol5(x, shape, what):
    a = np.asarray(x, np.float32)
    if a.ndim == 5 and a.shape[0] == 1 and a.shape[-1] == 1:
        a = a[0, ..., 0]
    if a.shape != tuple(shape):
        raise ValueError("%s grid %s != generator grid %s" % (what, a.shape, tuple(shape)))
    return tf.convert_to_tensor(np.ascontiguousarray(a)[None, ..., None])


def _disp5(d, shape, what):
    a = np.asarray(d, np.float32)
    if a.ndim == 5 and a.shape[0] == 1:
        a = a[0]
    if a.shape != tuple(shape) + (3,):
        raise ValueError("%s must be %s + (3,), got %s" % (what, tuple(shape), a.shape))
    return tf.convert_to_tensor(np.ascontiguousarray(a)[None])


class TemplateFields(object):
    """Template and full-resolution fields of a trained generator (training=False, no state change).

    ``model`` = sub-model generator.inputs -> [template (generator.outputs[2]), velocity (layer
    'vel_field')]; it shares the generator's weights and excludes 'mean_stream'. Own VecInt /
    RescaleTransform / SpatialTransformer instances (no weights) give
    inv = rescale(VecInt(vel)) (== the generator's layer 'flowup'), fwd = rescale(VecInt(-vel)).
    Fields are voxel displacements, canonical for evaluation/fields.py (see convert.py)."""

    def __init__(self, generator, int_steps=ARCH_DEFAULTS["int_steps"], zoom=ARCH_DEFAULTS["zoom"]):
        self.generator = generator
        self.shape = check_shape(generator.inputs[0].shape[1:4])
        self.model = tf.keras.Model(generator.inputs,
                                    [generator.outputs[2], generator.get_layer("vel_field").output],
                                    name="atlasgan_template_fields")
        if any(layer.name == "mean_stream" for layer in self.model.layers):
            raise RuntimeError("TemplateFields sub-model must not contain the mean_stream layer")
        self.vecint = vxm_ops.VecInt(method="ss", int_steps=int_steps, name="tf_vecint")
        self.rescale = vxm_ops.RescaleTransform(zoom, name="tf_rescale")
        self.transformer = vxm_ops.SpatialTransformer(name="tf_transformer")
        self._template_fn = tf.function(self._template)
        self._integrate_fn = tf.function(self._integrate)
        self._warp_fn = tf.function(self._warp)
        self._fields_fn = tf.function(self._fields)

    # graph functions (inputs [B, X, Y, Z, C])
    def _template(self, avg):
        return self.model([avg, avg], training=False)[0]

    def _integrate(self, vel):
        inv = self.rescale(self.vecint(vel))
        fwd = self.rescale(self.vecint(-vel))
        return inv, fwd

    def _warp(self, vol, disp):
        return self.transformer([vol, disp])

    def _fields(self, img, avg):
        template, vel = self.model([img, avg], training=False)
        inv, fwd = self._integrate(vel)
        moved = self.transformer([img, fwd])
        moved_template = self.transformer([template, inv])
        return template, inv, fwd, moved, moved_template

    # public API
    def template(self, avg):
        """Learned template [X, Y, Z] float32 for the linear average ``avg`` [X, Y, Z] (the template does
        not depend on the image input; ``avg`` is passed for both)."""
        return self._template_fn(_vol5(avg, self.shape, "avg")).numpy()[0, ..., 0]

    def integrate(self, vel):
        """Half-resolution velocity [B, x, y, z, 3] -> (inv, fwd) full-resolution tensors [B, X, Y, Z, 3]."""
        return self._integrate_fn(tf.convert_to_tensor(vel, tf.float32))

    def warp(self, vol, disp):
        """Pull ``vol`` [X, Y, Z] through ``disp`` [X, Y, Z, 3] (voxels) with the voxelmorph
        SpatialTransformer (linear, edge clamp) -> numpy [X, Y, Z] float32."""
        return self._warp_fn(_vol5(vol, self.shape, "vol"), _disp5(disp, self.shape, "disp")).numpy()[0, ..., 0]

    def fields(self, img, avg):
        """dict(template, inv_vox, fwd_vox, moved (img warped by fwd), moved_template (template warped by
        inv)) as numpy float32 ([X, Y, Z] volumes, [X, Y, Z, 3] fields), training=False."""
        out = self._fields_fn(_vol5(img, self.shape, "image"), _vol5(avg, self.shape, "avg"))
        template, inv, fwd, moved, moved_template = (t.numpy()[0] for t in out)
        return {"template": template[..., 0], "inv_vox": inv, "fwd_vox": fwd, "moved": moved[..., 0],
                "moved_template": moved_template[..., 0]}
