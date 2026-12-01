"""Jacobian-weighted atlas statistics of a registered group (numpy only, no TensorFlow).

Learned-template design (`.agents/tasks/learned-template/design.md` v1.2) sections 2 and 9.2.
The numpy twin of `runtime.template.group_stats` (training, TF) for inference and the scripts:

* `stats_from_sums(S_wW, S_w, S_W, S_WW, S_l, S_c, n)`: A_J = S_wW / S_w where S_w > 1e-6, else
  the plain mean S_W / n (scripts/atlas_jacw.py rule); M = S_W / n; SD = sqrt(max(S_WW - n M^2,
  0) / max(n - 1, 1)) (unbiased); L = S_l / n (mean log-Jacobian); support = S_c / n; atlas mask =
  support >= 0.5 (the evaluator's atlas-mask rule). Computed in float64, returned as float32
  (mask bool).
* `JacobianAtlasAccumulator(n, shape, label_dtype)`: per subject ``add(i, moved, warped_labels,
  fwd_vox)`` with J = det D phi_i (`evaluation.fields.jacobian_det`, np.gradient semantics) of
  the canonical voxel forward field (atlas -> subject), w = max(J, 0) (folded voxels weigh 0),
  float64 sums S_w = sum w, S_wW = sum w W, S_W = sum W, S_WW = sum W^2, S_l = sum log(max(J,
  1e-3)), S_c = sum [W > 0] (W = the moved image). ``finish()`` returns the statistics, the plain
  mean, A_J, the majority vote (`evaluation.metrics.MajorityVote`) and the Jacobian-weighted vote
  argmax_l sum_i w_i [L_i = l] (label values ascending, strict '>' so ties keep the smaller
  label; voxels with S_w <= 1e-6 take the majority vote) -- the same results as
  scripts/atlas_jacw.py (up to float64 summation order). The vote accumulates per label over
  subjects into one float64 [X, Y, Z] buffer, so the transient memory stays ~one volume (atlas_jacw
  forms an [N, ...] product per label). Same API as `inference.canonical.AtlasAccumulator` where
  they overlap (``n``, ``seen``; a missing subject raises RuntimeError).
"""
import numpy as np

from . import fields as F
from . import metrics as EM

W_EPS = 1e-6          # S_w threshold of the A_J mean fallback (scripts/atlas_jacw.py, runtime.template)
LOGJ_FLOOR = 1e-3     # l = log(max(J, 1e-3))
MASK_SUPPORT = 0.5    # atlas mask = support >= 0.5
SUM_KEYS = ("S_wW", "S_w", "S_W", "S_WW", "S_l", "S_c")


def stats_from_sums(S_wW, S_w, S_W, S_WW, S_l, S_c, n):
    """Template statistics of n members from their sums (any equal shapes): dict A (= A_J), M,
    SD, L, support (float32) and mask (bool); numpy twin of `runtime.template.group_stats`."""
    n = float(n)
    if n < 1:
        raise ValueError("stats_from_sums needs n >= 1, got %r" % n)
    S_wW, S_w, S_W, S_WW, S_l, S_c = (np.asarray(x, np.float64) for x in (S_wW, S_w, S_W, S_WW, S_l, S_c))
    ok = S_w > W_EPS
    M = S_W / n
    A = np.where(ok, S_wW / np.where(ok, S_w, 1.0), M)
    var = np.maximum(S_WW - n * np.square(M), 0.0) / max(n - 1.0, 1.0)
    support = S_c / n
    return {"A": A.astype(np.float32), "M": M.astype(np.float32), "SD": np.sqrt(var).astype(np.float32),
            "L": (S_l / n).astype(np.float32), "support": support.astype(np.float32),
            "mask": support >= MASK_SUPPORT}


class JacobianAtlasAccumulator(object):
    """Group sums of the Jacobian-weighted (forward-model) atlas, the plain atlas and the label
    votes (module docstring). Memory: the warped labels [N, X, Y, Z] (label dtype) and the weights
    [N, X, Y, Z] float32 (2.8 GB at N 101 on the 160 x 224 x 192 grid) plus six float64 sums."""

    def __init__(self, n, shape, label_dtype):
        self.n = int(n)
        self.shape = tuple(int(s) for s in shape)
        self.sums = {k: np.zeros(self.shape, np.float64) for k in SUM_KEYS}
        self.labels = np.zeros((self.n,) + self.shape, label_dtype)
        self.weights = np.zeros((self.n,) + self.shape, np.float32)
        self.seen = np.zeros(self.n, bool)
        self.nonpositive = 0

    def add(self, i, moved, warped_labels, fwd_vox):
        """Subject i: moved image W_i [X, Y, Z], its warped labels and the canonical voxel forward
        field fwd_vox [X, Y, Z, 3] (atlas -> subject) the moved image was warped with."""
        J = F.jacobian_det(np.asarray(fwd_vox, np.float32))
        w = np.maximum(J, 0.0).astype(np.float32)
        W = np.asarray(moved, np.float64)
        w64 = w.astype(np.float64)
        s = self.sums
        s["S_w"] += w64
        s["S_wW"] += w64 * W
        s["S_W"] += W
        s["S_WW"] += W * W
        s["S_l"] += np.log(np.maximum(J.astype(np.float64), LOGJ_FLOOR))
        s["S_c"] += W > 0
        self.nonpositive += int(np.count_nonzero(J <= 0))
        self.labels[i] = warped_labels
        self.weights[i] = w
        self.seen[i] = True

    def _weighted_vote(self):
        """argmax_l sum_i w_i [L_i = l]; ascending labels, strict '>' (ties -> smaller label)."""
        values = np.unique(self.labels)
        acc = np.zeros(self.shape, np.float64)
        best = np.full(self.shape, -1.0, np.float64)
        vote = np.zeros(self.shape, self.labels.dtype)
        for lab in values:
            acc[...] = 0.0
            for i in range(self.n):
                np.add(acc, self.weights[i], out=acc, where=self.labels[i] == lab)
            sel = acc > best
            vote[sel] = lab
            best[sel] = acc[sel]
        return vote

    def finish(self):
        """dict n, sums (float32), A_J, mean, SD, L, support, mask, vote (majority), wvote
        (Jacobian-weighted, majority where S_w <= 1e-6), zero_weight_voxels,
        nonpositive_jacobian_voxels, label_changed_frac_in_brain (wvote != vote over vote > 0)."""
        if not self.seen.all():
            raise RuntimeError("atlas: %d of %d subjects missing" % (int((~self.seen).sum()), self.n))
        s = self.sums
        st = stats_from_sums(s["S_wW"], s["S_w"], s["S_W"], s["S_WW"], s["S_l"], s["S_c"], self.n)
        vote = EM.MajorityVote(self.labels).full()
        ok = s["S_w"] > W_EPS
        wvote = np.where(ok, self._weighted_vote(), vote).astype(self.labels.dtype)
        brain = vote > 0
        changed = float(np.mean((wvote != vote)[brain])) if brain.any() else 0.0
        return {"n": self.n, "sums": {k: v.astype(np.float32) for k, v in s.items()},
                "A_J": st["A"], "mean": st["M"], "SD": st["SD"], "L": st["L"], "support": st["support"],
                "mask": st["mask"], "vote": vote, "wvote": wvote,
                "zero_weight_voxels": int(np.count_nonzero(~ok)),
                "nonpositive_jacobian_voxels": int(self.nonpositive),
                "label_changed_frac_in_brain": changed}
