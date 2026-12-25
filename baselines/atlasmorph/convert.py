"""VoxelMorph flows -> canonical displacement fields of evaluation/fields.py (numpy only, Python 3.8).

Geometry (vendored vxm_utils.transform with ne_utils.volshape_to_meshgrid(indexing='ij')):

- VoxelMorph displacements are in VOXELS of the full grid; channel c is the displacement along array
  axis c (the npy / NIfTI axes x, y, z = grid axes i, j, k of the processed grid). A field lives on
  the output grid of the warp: SpatialTransformer(vol, d)(x) = vol(x + d(x)) (linear interpolation,
  nearest-neighbour extrapolation outside the grid when fill_value is None).
- Roles: y_source = SpatialTransformer(template, pos_flow) pulls the template into subject space, so
  pos_flow lives on the SUBJECT grid and maps subject -> template = canonical ``inv_i``;
  y_target = SpatialTransformer(subject, neg_flow) pulls the subject into template space, so
  neg_flow lives on the TEMPLATE grid and maps template -> subject = canonical ``fwd_i``. Both are
  the network's own integrated full-resolution fields (AtlasMorph sec. 3.5: phi_{-v} = phi_v^{-1},
  scaling and squaring of v and -v).
- Units: mm = voxels x voxel spacing of the axis (column norms of the grid affine; 1 mm on the
  processed grids).
- Stored files: ``<subject_dir>_fwd.nii.gz`` = neg_flow in mm, ``<subject_dir>_inv.nii.gz`` =
  pos_flow in mm, both [X, Y, Z, 3] float32; evaluate with ``CONVENTION_FLAGS``.
"""
import numpy as np

CONVENTION_FLAGS = "--components xyz --signs +++ --units mm"


def _xyz3(flow, what):
    """[X, Y, Z, 3] or [1, X, Y, Z, 3] -> float32 copy [X, Y, Z, 3]."""
    f = np.asarray(flow)
    if f.ndim == 5:
        if f.shape[0] != 1:
            raise ValueError("%s batch must be 1, got shape %s" % (what, f.shape))
        f = f[0]
    if f.ndim != 4 or f.shape[-1] != 3:
        raise ValueError("%s must be [X, Y, Z, 3] or [1, X, Y, Z, 3], got %s" % (what, f.shape))
    return np.array(f, dtype=np.float32)


def vox_to_mm(disp, spacing):
    """Voxel displacement [X, Y, Z, 3] -> mm (component c times spacing_c), float32."""
    s = np.asarray(spacing, np.float64).reshape(3)
    return (np.asarray(disp, np.float64) * s).astype(np.float32)


def spacing_of(affine):
    """Voxel spacing per grid axis (column norms of the 3x3 part of a 4x4 affine)."""
    a = np.asarray(affine, np.float64)
    return np.sqrt((a[:3, :3] ** 2).sum(0))


def vxm_to_canonical(pos, neg, spacing=(1.0, 1.0, 1.0)):
    """VoxelMorph (pos_flow, neg_flow) of one image (voxels) -> dict(fwd_vox, inv_vox, fwd_mm, inv_mm),
    each [X, Y, Z, 3] float32: fwd = neg (template grid, template -> subject), inv = pos (subject grid,
    subject -> template)."""
    inv = _xyz3(pos, "pos_flow")
    fwd = _xyz3(neg, "neg_flow")
    if inv.shape != fwd.shape:
        raise ValueError("pos_flow %s and neg_flow %s differ in shape" % (inv.shape, fwd.shape))
    return {"fwd_vox": fwd, "inv_vox": inv, "fwd_mm": vox_to_mm(fwd, spacing), "inv_mm": vox_to_mm(inv, spacing)}
