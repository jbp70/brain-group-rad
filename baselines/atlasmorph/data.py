"""Data access for AtlasMorph training on the npy export (numpy only; no TensorFlow, DALI or torch).

The export (preprocessing/export.py, e.g. $PROJ/data/npy_v3) has ``export_manifest.csv`` with
columns dataset, subject_dir, split, contrast, image_l1 (image.npy), labels_l1
("labels_train18.npy;..."), shape_l1 ("160x224x192"), affine_l1 (16 numbers, row-major 4x4).
Files live at ``<export_root>/<dataset>/<subject_dir>/<file>`` (the rule of
data_loading/data_module.manifest_files, which is not imported because it imports TensorFlow).
Images are float32 [0, 1] in nibabel (x, y, z) order; train18 labels are uint8 0..18 (0 = background).

Sampling (plan D3): the batch of iteration t (0-based) is
``np.random.RandomState(seed + t).randint(n, size=B)``, i.e. random cases with replacement like the
upstream VoxelMorph generator (volgen), but stateless, so a resumed run sees the same batches.
AtlasMorph uses no augmentation.
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MANIFEST = "export_manifest.csv"
FULL_SHAPE = (160, 224, 192)
LABEL_FILE = "labels_train18.npy"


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
    labels_train18.npy, an error when ``need_labels``). Every row must have shape_l1 == shape.
    (The logic of baselines/aladdin/data.read_rows, without torch.)"""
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
    """npy image -> float32 array [X, Y, Z] (shape checked when given)."""
    img = np.ascontiguousarray(np.load(path), dtype=np.float32)
    if shape is not None and img.shape != tuple(shape):
        raise ValueError("%s: shape %s, expected %s" % (path, img.shape, tuple(shape)))
    return img


def load_labels(path, shape=None, n_classes=None):
    """npy train18 label map -> uint8 [X, Y, Z] (shape and value range checked when given)."""
    lab = np.load(path)
    if shape is not None and lab.shape != tuple(shape):
        raise ValueError("%s: shape %s, expected %s" % (path, lab.shape, tuple(shape)))
    if lab.size and (int(lab.min()) < 0 or (n_classes is not None and int(lab.max()) >= int(n_classes))
                     or int(lab.max()) > 255):
        raise ValueError("%s: label values %d..%d outside 0..%d" % (
            path, int(lab.min()), int(lab.max()), (int(n_classes) - 1) if n_classes is not None else 255))
    return np.ascontiguousarray(lab, dtype=np.uint8)


def batch_indices(seed, iteration, n, b):
    """Case indices of the batch of iteration ``iteration`` (stateless, with replacement)."""
    return np.random.RandomState(int(seed) + int(iteration)).randint(int(n), size=int(b))


def load_batch(rows, idx, labels=False, n_classes=None):
    """Rows ``idx`` -> (images [B, X, Y, Z, 1] float32, labels [B, X, Y, Z] uint8 or None)."""
    imgs = np.stack([load_image(rows[i]["image"], rows[i]["shape"]) for i in idx])[..., None]
    if not labels:
        return imgs, None
    labs = []
    for i in idx:
        if rows[i]["labels"] is None:
            raise ValueError("case %s has no %s" % (rows[i]["subject_dir"], LABEL_FILE))
        labs.append(load_labels(rows[i]["labels"], rows[i]["shape"], n_classes))
    return imgs, np.stack(labs)


class Prefetcher(object):
    """Training batches by iteration number: ``get(t)`` returns the batch of iteration t (see
    batch_indices), loaded ahead by up to ``lookahead`` iterations on ``num_workers`` threads
    (0 = synchronous loading). Iterations >= ``end`` (when given) are never prefetched."""

    def __init__(self, rows, batch_size, seed, start_iteration=0, num_workers=2, labels=False, n_classes=None,
                 lookahead=2, end=None):
        self.rows = list(rows)
        self.batch_size, self.seed = int(batch_size), int(seed)
        self.labels, self.n_classes = bool(labels), n_classes
        self.lookahead = int(lookahead)
        self.end = None if end is None else int(end)
        self.pool = ThreadPoolExecutor(max_workers=int(num_workers)) if int(num_workers) > 0 else None
        self.pending = {}
        self.next_submit = int(start_iteration)

    def indices(self, iteration):
        return batch_indices(self.seed, iteration, len(self.rows), self.batch_size)

    def _load(self, iteration):
        return load_batch(self.rows, self.indices(iteration), self.labels, self.n_classes)

    def get(self, iteration):
        it = int(iteration)
        if self.pool is None:
            return self._load(it)
        for k in [k for k in self.pending if k < it]:
            self.pending.pop(k).cancel()
        fut = self.pending.pop(it, None)
        if fut is None:
            fut = self.pool.submit(self._load, it)
        nxt = max(self.next_submit, it + 1)
        while nxt <= it + self.lookahead and (self.end is None or nxt < self.end):
            self.pending[nxt] = self.pool.submit(self._load, nxt)
            nxt += 1
        self.next_submit = nxt
        return fut.result()

    def close(self):
        if self.pool is not None:
            for fut in self.pending.values():
                fut.cancel()
            self.pending.clear()
            self.pool.shutdown(wait=True)
            self.pool = None


def initial_templates(rows, n, n_classes=0):
    """Initial templates from the first ``n`` rows: the mean image (float64 running sum, the upstream
    rule of train_template.py) -> float32 [X, Y, Z]; with ``n_classes`` > 0 also the per-voxel class
    frequencies of their train18 labels -> float32 [X, Y, Z, n_classes] (sum 1 per voxel), else None.
    Returns (mean, prob, number of cases used)."""
    use = list(rows)[:max(int(n), 1)]
    if not use:
        raise ValueError("no rows for the initial templates")
    shape = tuple(use[0]["shape"])
    total = np.zeros(shape, np.float64)
    counts = np.zeros((int(n_classes),) + shape, np.uint16) if n_classes and n_classes > 0 else None
    if counts is not None and len(use) > np.iinfo(np.uint16).max:
        raise ValueError("too many cases for uint16 class counts: %d" % len(use))
    for r in use:
        total += load_image(r["image"], shape)
        if counts is not None:
            if r["labels"] is None:
                raise ValueError("case %s has no %s" % (r["subject_dir"], LABEL_FILE))
            lab = load_labels(r["labels"], shape, n_classes)
            for c in range(int(n_classes)):
                counts[c] += lab == c
    mean = (total / len(use)).astype(np.float32)
    prob = None
    if counts is not None:
        prob = np.ascontiguousarray(np.moveaxis(counts, 0, -1), dtype=np.float32) / np.float32(len(use))
    return mean, prob, len(use)


def load_val(rows, n_classes=None):
    """Validation images + train18 labels in memory: list of (image [X, Y, Z] float32,
    labels [X, Y, Z] uint8, subject_dir)."""
    out = []
    for r in rows:
        if r["labels"] is None:
            raise ValueError("validation case %s has no %s" % (r["subject_dir"], LABEL_FILE))
        out.append((load_image(r["image"], r["shape"]), load_labels(r["labels"], r["shape"], n_classes),
                    r["subject_dir"]))
    return out
