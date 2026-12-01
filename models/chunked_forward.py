"""In-graph chunked eval-mode deform forward (learned-template design 8.2, decision K8).

`deform_eval(model, x, chunk)` equals ``model(x, task='deform', training=False)`` up to float
rounding for group sizes the unchunked level-1 forward cannot run: the unchunked d1 stage holds
concat(up(d2), stem) [N, V, 32] (220 M elements per image at d12hs widths), which hits TF's int32
per-tensor element limit at N > 9. Here only the stem output [N, V, 16] is held for all N (the
new bound: N <= 19 at level 1).

Valid for models without encoder group blocks (``ModelConfig.group_encoder()`` False: configs B
and none), so in eval mode (BatchNorm moving statistics) each image's encoder output depends on
that image only:

  1. encoder per chunk of images; the six skips gathered for all N;
  2. decoder stages d5, d4, d3, d2 on all N with the model's own layers and `DeformDecoder.call`'s
     casts (stage dtype before the upsample, skip cast to the stage dtype; float32_fine stages);
  3. stage d1 in two passes over chunks: pass A accumulates sum_i d1.pre(concat(up_d1(d2_i),
     stem_i)) in float32 and divides by N (the group mean of the split group conv); pass B per
     chunk runs d1.conv_with_group_mean(pre_c, mean) (the split path, `GroupConvBlock._split_call`)
     -> svf_norm_act -> svf_head -> v_raw float32; a decoder without group blocks (config none)
     runs d1 per chunk directly;
  4. `diffeo.center_velocities` on all N and `diffeo.exp_and_inverse` per image (tf.map_fn,
     parallel_iterations 1), steps = model.config.integration_steps, lean = model.lean_sampler.

No gradient is intended (the V3 step calls it outside any tape). Returns {'v_raw', 'v', 'u',
'u_inv'} float32 [N, X, Y, Z, 3]; no 'dec_feat' (the d1 features are never held for all N).
"""
import tensorflow as tf

from models import diffeo

ENCODER_SKIPS = 6


def check_supported(model, chunk):
    """ValueError unless `model` / `chunk` meet the preconditions of `deform_eval`."""
    cfg = model.config
    if cfg.group_encoder():
        raise ValueError("chunked deform forward needs a model without encoder group blocks "
                         "(group config B or none), got group config %r" % (cfg.group_config,))
    if cfg.block != "single":
        raise ValueError("chunked deform forward supports block='single' only, got %r" % (cfg.block,))
    if not bool(getattr(model, "split_group_conv", False)):
        raise ValueError("chunked deform forward needs split_group_conv True (the d1 stage uses the "
                         "split group conv)")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("chunk must be an integer >= 1, got %r" % (chunk,))
    dec = getattr(model, "deform_decoder", None)
    if dec is None:
        raise ValueError("chunked deform forward needs a model with a deform decoder")
    if not dec.built:
        raise ValueError("chunked deform forward needs a built model (build_model)")


def _spans(n, chunk):
    return [(i0, min(i0 + chunk, n)) for i0 in range(0, n, chunk)]


def _cat(parts):
    return parts[0] if len(parts) == 1 else tf.concat(parts, axis=0)


def deform_eval(model, x, chunk):
    """Eval-mode deform forward of `model` on images x [N, X, Y, Z, 1] with the d1 stage and the
    encoder in chunks of `chunk` images (module docstring). N must be static."""
    check_supported(model, chunk)
    x = tf.convert_to_tensor(x)
    n = x.shape[0]
    if n is None:
        raise ValueError("chunked deform forward needs a static group size")
    n = int(n)
    spans = _spans(n, chunk)
    enc, dec = model.encoder, model.deform_decoder
    xc = tf.cast(x, model.compute_dtype)
    # 1. encoder per chunk (no group interaction without encoder group blocks, eval mode)
    parts = [[] for _ in range(ENCODER_SKIPS)]
    for a, b in spans:
        _, sk = enc(xc[a:b], training=False)
        for j, s in enumerate(sk):
            parts[j].append(s)
    skips = [_cat(p) for p in parts]
    # 2. stages d5..d2 on all N (`DeformDecoder.call` verbatim)
    h = tf.cast(skips[5], dec.compute_dtype)
    for name, skip in zip(("d5", "d4", "d3", "d2"), (skips[4], skips[3], skips[2], skips[1])):
        up, block = getattr(dec, "up_" + name), getattr(dec, name)
        h = tf.cast(h, block.compute_dtype)
        if up is not None:
            h = up(h)
        h = block(tf.concat([h, tf.cast(skip, h.dtype)], axis=-1), training=False)
    # 3. stage d1 in chunks
    d1, up1 = dec.d1, dec.up_d1
    stem = skips[0]

    def d1_input(a, b):
        z = tf.cast(h[a:b], d1.compute_dtype)
        if up1 is not None:
            z = up1(z)
        return tf.concat([z, tf.cast(stem[a:b], z.dtype)], axis=-1)

    mean = None
    if d1.group:
        acc = None
        for a, b in spans:                      # pass A: float32 group sum of d1.pre(...)
            s = tf.reduce_sum(tf.cast(d1.pre(d1_input(a, b), training=False), tf.float32),
                              axis=0, keepdims=True)
            acc = s if acc is None else acc + s
        mean = tf.cast(acc / float(n), d1.compute_dtype)
    v_parts = []
    for a, b in spans:                          # pass B: per chunk d1 -> SVF head
        if mean is not None:
            f = d1.conv_with_group_mean(d1.pre(d1_input(a, b), training=False), mean)
        else:
            f = d1(d1_input(a, b), training=False)
        x_head = tf.cast(f, dec.svf_norm_act.compute_dtype)
        v_parts.append(tf.cast(dec.svf_head(dec.svf_norm_act(x_head, training=False)), tf.float32))
    v_raw = _cat(v_parts)
    # 4. centering on all N, integration per image
    v = diffeo.center_velocities(v_raw)
    steps, lean = model.config.integration_steps, bool(model.lean_sampler)
    spec = tf.TensorSpec(v.shape[1:], tf.float32)

    def integrate_one(vi):
        u_i, ui_i = diffeo.exp_and_inverse(vi[None], steps, lean=lean)
        return u_i[0], ui_i[0]

    u, u_inv = tf.map_fn(integrate_one, v, parallel_iterations=1, fn_output_signature=(spec, spec))
    return {"v_raw": v_raw, "v": v, "u": u, "u_inv": u_inv}
