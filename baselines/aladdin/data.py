"""Data access for Aladdin training on the npy export (numpy + torch; no TensorFlow / DALI).

The export (preprocessing/export.py, e.g. $PROJ/data/npy_v3) has ``export_manifest.csv`` with
columns dataset, subject_dir, split, contrast, image_l1 (image.npy), labels_l1
("labels_train18.npy;..."), shape_l1 ("160x224x192"), affine_l1 (16 numbers, row-major 4x4).
Files live at ``<export_root>/<dataset>/<subject_dir>/<file>`` (the rule of
data_loading/data_module.manifest_files, which is not imported because it imports TensorFlow).
Arrays are float32 [0, 1] in nibabel (x, y, z) order. Aladdin uses no augmentation.
"""
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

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


def load_image(path):
    """npy image -> float32 array [X, Y, Z]."""
    return np.ascontiguousarray(np.load(path), dtype=np.float32)


class NpyImages(Dataset):
    """Images (and optionally train18 labels) of manifest rows: item i -> tensor [1, X, Y, Z]
    float32 (or (image, labels int16 [X, Y, Z]) with ``labels=True``)."""

    def __init__(self, rows, labels=False):
        self.rows = list(rows)
        self.labels = bool(labels)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[int(i)]
        img = load_image(r["image"])
        if img.shape != tuple(r["shape"]):
            raise ValueError("%s: shape %s, expected %s" % (r["image"], img.shape, r["shape"]))
        img = torch.from_numpy(img)[None]
        if not self.labels:
            return img
        lab = np.load(r["labels"])
        if lab.shape != tuple(r["shape"]):
            raise ValueError("%s: shape %s, expected %s" % (r["labels"], lab.shape, r["shape"]))
        if lab.size and (int(lab.min()) < 0 or int(lab.max()) > 32767):
            raise ValueError("%s: label values outside int16" % r["labels"])
        return img, torch.from_numpy(lab.astype(np.int16))


class ResumableSampler(Sampler):
    """Infinite batch sampler over n images: data epoch e uses
    np.random.RandomState(seed + e).permutation(n), cut into batches of ``batch_size``
    (drop_last). Starts at (epoch, batch); the consumer tracks its own position with
    `advance` (a DataLoader prefetches, so the sampler's own position runs ahead)."""

    def __init__(self, n, batch_size, seed, epoch=0, batch=0):
        super(ResumableSampler, self).__init__(None)
        self.n, self.batch_size, self.seed = int(n), int(batch_size), int(seed)
        self.per_epoch = self.n // self.batch_size
        if self.per_epoch < 1:
            raise ValueError("%d images < batch size %d" % (self.n, self.batch_size))
        self.epoch, self.batch = int(epoch), int(batch)

    def order(self, epoch):
        return np.random.RandomState(self.seed + int(epoch)).permutation(self.n)

    def advance(self, state):
        """State (dict epoch, batch) after consuming one more batch."""
        e, b = int(state["epoch"]), int(state["batch"]) + 1
        if b >= self.per_epoch:
            e, b = e + 1, 0
        return {"epoch": e, "batch": b}

    def __iter__(self):
        e, b = self.epoch, self.batch
        while True:
            perm = self.order(e)
            while b < self.per_epoch:
                yield [int(v) for v in perm[b * self.batch_size:(b + 1) * self.batch_size]]
                b += 1
            e, b = e + 1, 0

    def __len__(self):  # infinite; DataLoader only needs it for len(loader), which we never call
        return 2 ** 62


def train_loader(rows, batch_size, seed, state, num_workers, pin_memory):
    """DataLoader of image batches [B, 1, X, Y, Z] starting at sampler ``state``."""
    sampler = ResumableSampler(len(rows), batch_size, seed, state["epoch"], state["batch"])
    loader = DataLoader(NpyImages(rows), batch_sampler=sampler, num_workers=int(num_workers),
                        pin_memory=bool(pin_memory))
    return loader, sampler


def mean_image(paths, max_n=0, num_workers=0):
    """Plain mean of the images at ``paths`` (first ``max_n`` when > 0), float64 running sum ->
    float32 [X, Y, Z]."""
    paths = list(paths)
    if max_n and int(max_n) > 0:
        paths = paths[:int(max_n)]
    if not paths:
        raise ValueError("no images for the mean")
    rows = [{"image": p, "shape": load_image(paths[0]).shape} for p in paths]
    loader = DataLoader(NpyImages(rows), batch_size=1, shuffle=False, num_workers=int(num_workers))
    total = None
    for img in loader:
        a = img[0, 0].numpy().astype(np.float64)
        total = a if total is None else total + a
    return (total / len(paths)).astype(np.float32)


def load_val(rows):
    """Validation images + train18 labels on the CPU: list of (image [1, X, Y, Z] float32,
    labels [X, Y, Z] int16, subject_dir)."""
    ds = NpyImages(rows, labels=True)
    out = []
    for i in range(len(ds)):
        img, lab = ds[i]
        out.append((img, lab, rows[i]["subject_dir"]))
    return out
