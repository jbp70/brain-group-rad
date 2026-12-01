"""`predict.py run --template auto|mean|jacw|learned` (learned-template design 9.1, 9.2; NIT N2-6).

TF-free at import (`resolve_template` runs on the CLI / record level); `apply_head` imports
TensorFlow lazily and calls `runtime.template.apply_head`, so the head-input normalisation and the
support masking are the training code.

Templates: ``mean`` = the plain mean of the moved images + majority-vote segmentation (today's
outputs, byte-identical); ``jacw`` = the Jacobian-weighted (forward-model) mean A_J + the
Jacobian-weighted label vote (`evaluation.atlas_stats`); ``learned`` = T_G = A_J + Delta_G with
the checkpoint's template head (segmentation: the Jacobian-weighted vote).

``auto`` (first match wins; the rule id is recorded in predict.json ``template.rule``):

====  =====================================================================  =======
rule  condition                                                              used
====  =====================================================================  =======
0     fewer than 2 subjects                                                  mean
1     --branches rigid or affine (the template belongs to the deform output) mean
2     no ``template`` record in the checkpoint's config.json (older runs)    mean
3     ``template`` record without a head (V1)                                jacw
4     head, but --levels is not the full chain (truncation / skip)           jacw
5     head, full chain, --branches deform                                    learned
5b    head, full chain, --branches affine+deform (the composed Jacobians     jacw
      include det(A_i), never seen by the head in training; N2-6)
====  =====================================================================  =======

Explicit modes (rule None) refuse with ValueError (predict exit 2): jacw / learned with --branches
rigid / affine; learned without a head in the checkpoint; learned with a partial --levels plan;
any mode other than mean with fewer than 2 subjects. Explicit learned with affine+deform runs
(the reason names the det(A_i) mismatch; predict logs a WARNING).
"""
MODES = ("auto", "mean", "jacw", "learned")
LINEAR_BRANCHES = ("rigid", "affine")
AUTO_RULES = {
    "0": "fewer than 2 subjects",
    "1": "rigid / affine branches: the template belongs to the deformable output only",
    "2": "the checkpoint has no learned-template record",
    "3": "the checkpoint's template record has no head",
    "4": "head trained on full-cascade statistics; --levels is not the full chain",
    "5": "head checkpoint, full chain, --branches deform",
    "5b": ("affine+deform: the composed Jacobians include det(A_i), never seen by the head in "
           "training; use --template learned to force the head"),
}
AFFINE_DEFORM_NOTE = ("--branches affine+deform: the head sees Jacobians that include det(A_i), "
                      "which it never saw in training")


def has_head(record):
    """True if a config.json ``template`` record holds a trained head (head 'h1')."""
    return isinstance(record, dict) and record.get("head") == "h1"


def resolve_template(requested, branches, record, plan_full, n):
    """(used, rule, reason) of ``--template requested`` (module docstring table).

    branches: the --branches value; record: the checkpoint's config.json ``template`` record or
    None; plan_full: True if the level plan runs the checkpoint's full chain; n: group size.
    rule: the auto rule id (str) or None for an explicit mode. ValueError for a refused
    explicit combination."""
    if requested not in MODES:
        raise ValueError("--template must be one of %s, got %r" % (", ".join(MODES), requested))
    linear = branches in LINEAR_BRANCHES
    head = has_head(record)
    n = int(n)
    if requested == "auto":
        if n < 2:
            rule, used = "0", "mean"
        elif linear:
            rule, used = "1", "mean"
        elif record is None:
            rule, used = "2", "mean"
        elif not head:
            rule, used = "3", "jacw"
        elif not plan_full:
            rule, used = "4", "jacw"
        elif branches == "deform":
            rule, used = "5", "learned"
        else:
            rule, used = "5b", "jacw"
        return used, rule, "auto rule %s: %s" % (rule, AUTO_RULES[rule])
    if requested == "mean":
        return "mean", None, "explicit --template mean"
    if n < 2:
        raise ValueError("--template %s needs at least 2 subjects, got %d" % (requested, n))
    if linear:
        raise ValueError("--template %s needs --branches deform or affine+deform (the template belongs to "
                         "the deformable output; got %s)" % (requested, branches))
    if requested == "jacw":
        return "jacw", None, "explicit --template jacw"
    if not head:
        raise ValueError("--template learned needs a checkpoint with a template head (config.json "
                         "template record with head h1); got %s"
                         % ("no template record" if record is None else "head %r" % (record.get("head"),)))
    if not plan_full:
        raise ValueError("--template learned needs the checkpoint's full level chain (the head was trained on "
                         "full-cascade statistics); use --template jacw with a partial --levels plan")
    reason = "explicit --template learned"
    if branches != "deform":
        reason += " (%s)" % AFFINE_DEFORM_NOTE
    return "learned", None, reason


def apply_head(head, stats):
    """(T, Delta, m, s) of `JacobianAtlasAccumulator.finish()` statistics ``stats`` (keys A_J,
    mean, SD, L, support, mask; [X, Y, Z]) through `runtime.template.apply_head` on
    [1, X, Y, Z, 1] float32 tensors: T, Delta numpy float32 [X, Y, Z]; m, s Python floats (the
    masked mean / scale of A_J). head None: T = A_J, Delta = 0 (m, s still computed)."""
    import numpy as np
    import tensorflow as tf
    from runtime import template as TPL

    def vol(x):
        return tf.constant(np.asarray(x, np.float32)[None, ..., None])

    T, delta, m, s = TPL.apply_head(head, vol(stats["A_J"]), vol(stats["mean"]), vol(stats["SD"]),
                                    vol(stats["L"]), vol(stats["support"]), vol(stats["mask"]))
    return (np.asarray(T.numpy()[0, ..., 0], np.float32), np.asarray(delta.numpy()[0, ..., 0], np.float32),
            float(m.numpy()), float(s.numpy()))
