"""Aladdin flows -> canonical displacement fields of evaluation/fields.py (numpy only, Python 3.8).

Geometry (upstream atlas_utils.Bilinear + identity_map, commit 19eed35):

- Tensors are [B, C, D0, D1, D2] with D0..D2 = the npy / NIfTI array axes (x, y, z = grid axes
  i, j, k of the processed grid). Flow channel c is the displacement along array axis c, in
  normalised align_corners=True units: p_c = 2 x_c / (n_c - 1) - 1 spans [-1, 1] over n_c voxels,
  so a voxel displacement is flow_c * (n_c - 1) / 2 and a mm displacement is that times the voxel
  spacing of axis c (1 mm on the processed grids). Bilinear reorders the channels (2, 1, 0) only
  for grid_sample.
- Roles: warped_atlas = Bilinear(atlas, pos_flow + id) pulls the atlas into image space, so
  pos_flow lives on the IMAGE grid and maps image -> atlas = canonical ``inv_i``;
  warped_image = Bilinear(image, neg_flow + id) pulls the image into atlas space, so neg_flow
  lives on the ATLAS grid and maps atlas -> image = canonical ``fwd_i``.
- Stored files: ``<subject_dir>_fwd.nii.gz`` = convert(neg) in mm, ``<subject_dir>_inv.nii.gz`` =
  convert(pos) in mm, both [X, Y, Z, 3]; evaluate with ``CONVENTION_FLAGS``.
"""
import numpy as np

CONVENTION_FLAGS = "--components xyz --signs +++ --units mm"


def _chw(flow):
    f = np.asarray(flow)
    if f.ndim == 5:
        if f.shape[0] != 1:
            raise ValueError("flow batch must be 1, got shape %s" % (f.shape,))
        f = f[0]
    if f.ndim != 4 or f.shape[0] != 3:
        raise ValueError("flow must be [3, X, Y, Z] or [1, 3, X, Y, Z], got %s" % (f.shape,))
    return f


def _half_extent(shape):
    shape = np.asarray([int(s) for s in shape], np.float64)
    if shape.shape != (3,) or np.any(shape < 2):
        raise ValueError("shape must be 3 sizes >= 2, got %s" % (shape,))
    return (shape - 1.0) / 2.0


def flow_to_vox(flow, shape=None):
    """Normalised flow [3, X, Y, Z] (or [1, 3, ...]) -> canonical voxel displacement [X, Y, Z, 3]
    float32 (channel c times (n_c - 1) / 2)."""
    f = _chw(flow)
    if shape is None:
        shape = f.shape[1:]
    if tuple(int(s) for s in shape) != tuple(f.shape[1:]):
        raise ValueError("flow grid %s != shape %s" % (f.shape[1:], tuple(shape)))
    return (np.moveaxis(f, 0, -1).astype(np.float64) * _half_extent(shape)).astype(np.float32)


def vox_to_flow(disp, shape=None):
    """Canonical voxel displacement [X, Y, Z, 3] -> normalised flow [3, X, Y, Z] float32."""
    d = np.asarray(disp)
    if d.ndim != 4 or d.shape[-1] != 3:
        raise ValueError("displacement must be [X, Y, Z, 3], got %s" % (d.shape,))
    if shape is None:
        shape = d.shape[:3]
    return np.moveaxis(d.astype(np.float64) / _half_extent(shape), -1, 0).astype(np.float32)


def vox_to_mm(disp, spacing):
    """Voxel displacement [X, Y, Z, 3] -> mm (component c times spacing_c), float32."""
    s = np.asarray(spacing, np.float64).reshape(3)
    return (np.asarray(disp, np.float64) * s).astype(np.float32)


def spacing_of(affine):
    """Voxel spacing per grid axis (column norms of the 3x3 part of a 4x4 affine)."""
    a = np.asarray(affine, np.float64)
    return np.sqrt((a[:3, :3] ** 2).sum(0))


def aladdin_to_canonical(pos_flow, neg_flow, shape, spacing):
    """Aladdin (pos_flow, neg_flow) of one image -> dict(fwd_vox, inv_vox, fwd_mm, inv_mm), each
    [X, Y, Z, 3] float32: fwd = neg (atlas grid, atlas -> image), inv = pos (image grid,
    image -> atlas)."""
    fwd = flow_to_vox(neg_flow, shape)
    inv = flow_to_vox(pos_flow, shape)
    return {"fwd_vox": fwd, "inv_vox": inv, "fwd_mm": vox_to_mm(fwd, spacing),
            "inv_mm": vox_to_mm(inv, spacing)}


def norm_to_vox_matrix(shape):
    """4x4 matrix S^-1 mapping normalised coordinates p (p_c = 2 x_c / (n_c - 1) - 1, array-axis
    order) to voxel coordinates x."""
    h = _half_extent(shape)
    m = np.eye(4)
    m[:3, :3] = np.diag(h)
    m[:3, 3] = h
    return m
