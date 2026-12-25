"""Atlas-GAN training data helpers (numpy only, Python 3.8).

Data. The npy export (preprocessing/export.py, e.g. $PROJ/data/npy_v3) has ``export_manifest.csv``
with columns dataset, subject_dir, split, contrast, image_l1 (image.npy), labels_l1
("labels_train18.npy;..."), shape_l1 ("160x224x192"), affine_l1 (16 numbers, row-major 4x4). Files
live at ``<export_root>/<dataset>/<subject_dir>/<file>``; arrays are float32 [0, 1] in nibabel
(x, y, z) order. ``read_rows`` follows the rule and the errors of baselines/aladdin/data.read_rows
(re-implemented: that module imports torch). Upstream feeds SimpleITK arrays (z, y, x); the axis
order only relabels the axes (isotropic convolutions, all 8 flips equally likely either way).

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

Linear average (paper Appx. B.1): voxelwise mean of ``n`` random training images (float64 sum),
the template branch's input and clip mask. ``Prefetcher`` loads the images of iterations
start..stop-1 in a thread pool, in iteration order.
"""
import collections
import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

AUG_RATIO = 0.05  # translation bound = ratio x size (upstream rand_translation)
MANIFEST = "export_manifest.csv"
FULL_SHAPE = (160, 224, 192)
LABEL_FILE = "labels_train18.npy"
BATCH_KEYS = ("d_target", "d_real", "g_target")  # image batches of one iteration, in this order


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
    for key in BATCH_KEYS:
        out[key] = rs.randint(0, n_images, batch_size).astype(np.int64)
    out["real_choice"] = rs.randint(0, 4, 1).astype(np.int32)
    out["fake_choice"] = rs.randint(0, 4, 1).astype(np.int32)
    out["lr_u"] = rs.uniform(size=1).astype(np.float32)
    shifts = np.zeros((batch_size, 3), np.int32)
    for d, s in enumerate(bounds):
        shifts[:, d] = rs.randint(-s, s + 1, batch_size)
    out["shifts"] = shifts
    return out


# ------------------------------------------------------------------ manifest
def parse_shape(s):
    """'160x224x192' -> (160, 224, 192)."""
    return tuple(int(v) for v in str(s).lower().split("x"))


def grid_affine(row):
    """affine_l1 of a manifest row -> 4x4 float64."""
    vals = [float(v) for v in str(row["affine_l1"]).split()]
    if len(vals) != 16:
        raise ValueError("affine_l1 of %s has %d numbers, expected 16" % (row.get("subject_dir"), len(vals)))
    return np.array(vals, np.float64).reshape(4, 4)


def read_rows(export_root, split, contrast="T1w", shape=FULL_SHAPE, need_labels=False):
    """Manifest rows of one split -> list of dicts (dataset, subject_dir, image, labels, affine,
    shape); ``image`` / ``labels`` are absolute paths (labels None when the row has no
    labels_train18.npy, an error when ``need_labels``). Every row must have shape_l1 == shape."""
    path = os.path.join(export_root, MANIFEST)
    with open(path, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    want = "x".join(str(int(v)) for v in shape)
    out = []
    contrasts = set()
    for r in rows:
        if r.get("split") != split:
            continue
        contrasts.add(r.get("contrast"))
        if contrast is not None and r.get("contrast") != contrast:
            continue
        for col in ("image_l1", "shape_l1", "affine_l1"):
            if col not in r:
                raise KeyError("%s has no column %s" % (path, col))
        if r["shape_l1"] != want:
            raise ValueError("case %s/%s has shape_l1 %s, expected %s"
                             % (r["dataset"], r["subject_dir"], r["shape_l1"], want))
        image = (r["image_l1"] or "").strip()
        if not image:
            raise ValueError("case %s/%s has no image_l1" % (r["dataset"], r["subject_dir"]))
        base = os.path.join(export_root, r["dataset"], r["subject_dir"])
        names = [v for v in (r.get("labels_l1") or "").split(";") if v]
        labels = os.path.join(base, LABEL_FILE) if LABEL_FILE in names else None
        if need_labels and labels is None:
            raise ValueError("case %s/%s has no %s (labels_l1 = %r)"
                             % (r["dataset"], r["subject_dir"], LABEL_FILE, r.get("labels_l1")))
        out.append({"dataset": r["dataset"], "subject_dir": r["subject_dir"],
                    "image": os.path.join(base, image), "labels": labels,
                    "affine": grid_affine(r), "shape": tuple(int(v) for v in shape)})
    if not out:
        raise ValueError("%s: no rows with split %r and contrast %r (contrasts of that split: %s)"
                         % (path, split, contrast, sorted(c for c in contrasts if c is not None)))
    return out


def load_image(path, shape=None):
    """npy image -> float32 C-contiguous array [X, Y, Z] (ValueError if ``shape`` is given and differs)."""
    img = np.ascontiguousarray(np.load(path), dtype=np.float32)
    if shape is not None and img.shape != tuple(shape):
        raise ValueError("%s: shape %s, expected %s" % (path, img.shape, tuple(shape)))
    return img


def array_sha256(arr):
    """sha256 hex digest of the float32 C-order bytes of ``arr``."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


# ------------------------------------------------------------------ linear average
def average_indices(n_rows, n=100, seed=33):
    """Rows of the linear average: all when n == 0, else
    sorted(np.random.RandomState(seed).choice(n_rows, min(n, n_rows), replace=False))."""
    n_rows, n = int(n_rows), int(n)
    if n_rows < 1 or n < 0:
        raise ValueError("need n_rows >= 1 and n >= 0, got %d, %d" % (n_rows, n))
    if n == 0:
        return list(range(n_rows))
    pick = np.random.RandomState(int(seed)).choice(n_rows, min(n, n_rows), replace=False)
    return sorted(int(i) for i in pick)


def linear_average(rows, n=100, seed=33):
    """Voxelwise mean (float64 accumulation) of the images of ``average_indices(len(rows), n, seed)``
    -> (avg float32 [X, Y, Z], info dict: indices, subject_dirs, n, seed, sha256 of avg.tobytes())."""
    idx = average_indices(len(rows), n, seed)
    total = None
    for i in idx:
        img = load_image(rows[i]["image"], rows[i].get("shape"))
        total = img.astype(np.float64) if total is None else total + img
    avg = np.ascontiguousarray(total / float(len(idx)), dtype=np.float32)
    info = {"indices": idx, "subject_dirs": [rows[i]["subject_dir"] for i in idx], "n": len(idx), "seed": int(seed),
            "sha256": array_sha256(avg)}
    return avg, info


# ------------------------------------------------------------------ prefetching
class Prefetcher(object):
    """Iterator over the training iterations start..stop-1 -> (iteration, draws, d_target, d_real,
    g_target): ``draws`` = iteration_draws(seed, iteration, len(rows), shape, batch_size), the three
    image batches [B, X, Y, Z, 1] float32 of the drawn indices. ``workers`` > 0 loads up to
    ``lookahead`` iterations ahead in a thread pool (results still in iteration order); 0 loads
    synchronously. Call ``close()`` when done (also on errors)."""

    def __init__(self, rows, seed, start, stop, shape, batch_size=1, workers=2, lookahead=4):
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("Prefetcher: no rows")
        self.seed, self.start, self.stop = int(seed), int(start), int(stop)
        self.shape = tuple(int(v) for v in shape)
        self.batch_size = int(batch_size)
        self.workers, self.lookahead = int(workers), max(1, int(lookahead))
        self._next = self.start
        self._queue = collections.deque()
        self._pool = ThreadPoolExecutor(max_workers=self.workers) if self.workers > 0 else None

    def _batch(self, idx):
        return np.stack([load_image(self.rows[int(i)]["image"], self.shape) for i in idx])[..., None]

    def load(self, iteration):
        """(iteration, draws, d_target, d_real, g_target) of one iteration, loaded synchronously."""
        draws = iteration_draws(self.seed, iteration, len(self.rows), self.shape, self.batch_size)
        return (int(iteration), draws) + tuple(self._batch(draws[k]) for k in BATCH_KEYS)

    def __iter__(self):
        return self

    def __next__(self):
        if self._pool is None:
            if self._next >= self.stop:
                raise StopIteration
            self._next += 1
            return self.load(self._next - 1)
        while self._next < self.stop and len(self._queue) < self.lookahead:
            self._queue.append(self._pool.submit(self.load, self._next))
            self._next += 1
        if not self._queue:
            raise StopIteration
        return self._queue.popleft().result()

    def close(self):
        while self._queue:
            self._queue.popleft().cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


def load_val(rows, max_n=0):
    """Validation images (+ train18 labels when the row has them) -> list of (image [X, Y, Z] float32,
    labels [X, Y, Z] uint8 or None, subject_dir); the first ``max_n`` rows when max_n > 0."""
    rows = list(rows)
    if max_n and int(max_n) > 0:
        rows = rows[:int(max_n)]
    out = []
    for r in rows:
        img = load_image(r["image"], r.get("shape"))
        lab = None
        if r.get("labels"):
            raw = np.load(r["labels"])
            if raw.shape != img.shape:
                raise ValueError("%s: shape %s, expected %s" % (r["labels"], raw.shape, img.shape))
            if raw.size and (int(raw.min()) < 0 or int(raw.max()) > 255):
                raise ValueError("%s: label values outside 0..255" % r["labels"])
            lab = np.ascontiguousarray(raw, dtype=np.uint8)
        out.append((img, lab, r["subject_dir"]))
    return out
