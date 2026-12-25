"""Atlas-GAN (voxelmorph) displacements -> canonical displacement fields of evaluation/fields.py
(numpy only, Python 3.8).

Geometry (voxelmorph SpatialTransformer / VecInt / RescaleTransform, re-implemented in
baselines/atlasgan/vxm_ops.py and checked against the snapshot bundled with neel-dey/Atlas-GAN at
4f30012):

- Displacements live on the output grid in voxel units; channel d is the displacement along array
  axis d ('ij' indexing, the npy / NIfTI axes x, y, z of the processed grid), and SpatialTransformer
  pulls: out(x) = vol(x + u(x)) (linear interpolation, edge clamp outside the grid).
- The generator predicts a stationary velocity v_i on the half-resolution grid.
  ``inv_i = rescale(VecInt(+v_i))`` lives on the subject grid and maps subject -> template: it is
  exactly the generator's own moved-template field (layer ``flowup``; moved template =
  SpatialTransformer(template, inv_i)). ``fwd_i = rescale(VecInt(-v_i))`` lives on the template grid
  and maps template -> subject (moved subject = SpatialTransformer(subject, fwd_i)). Both ARE canonical
  evaluation/fields.py displacements (out(x) = vol(x + u(x)), components xyz, no sign change).
- mm = voxel displacement x voxel spacing of its axis (1 mm on the processed grids).
- Stored files (Mindboggle predictions, same layout as the Aladdin baseline):
  ``<subject_dir>_fwd.nii.gz`` / ``<subject_dir>_inv.nii.gz`` [X, Y, Z, 3] in mm,
  ``<subject_dir>_moved.nii.gz`` (the subject warped by Atlas-GAN's own TF SpatialTransformer with fwd,
  so ``python -m evaluation check-convention`` tests this conversion independently),
  ``<subject_dir>_moved_seg.nii.gz``, ``atlas.nii.gz`` (learned template), ``atlas_mean.nii.gz``,
  ``atlas_seg.nii.gz``, ``run_info.json``; evaluate with ``CONVENTION_FLAGS``.
"""
import numpy as np

CONVENTION_FLAGS = "--components xyz --signs +++ --units mm"


def spacing_of(affine):
    """Voxel spacing per grid axis (column norms of the 3x3 part of a 4x4 affine)."""
    a = np.asarray(affine, np.float64)
    if a.shape != (4, 4):
        raise ValueError("affine must be 4x4, got %s" % (a.shape,))
    return np.sqrt((a[:3, :3] ** 2).sum(0))


def _xyz3(disp, what):
    d = np.asarray(disp)
    if d.ndim == 5:
        if d.shape[0] != 1:
            raise ValueError("%s: batch must be 1, got shape %s" % (what, d.shape))
        d = d[0]
    if d.ndim != 4 or d.shape[-1] != 3:
        raise ValueError("%s must be [X, Y, Z, 3] or [1, X, Y, Z, 3], got %s" % (what, d.shape))
    return d


def vox_to_mm(disp, spacing):
    """Voxel displacement [X, Y, Z, 3] (or [1, X, Y, Z, 3]) -> mm (component c times spacing_c), float32."""
    d = _xyz3(disp, "displacement")
    s = np.asarray(spacing, np.float64).reshape(3)
    return (d.astype(np.float64) * s).astype(np.float32)


def vxm_to_canonical(inv_vox, fwd_vox, spacing):
    """voxelmorph fields of one subject -> dict(fwd_vox, inv_vox, fwd_mm, inv_mm), each [X, Y, Z, 3]
    float32. ``inv_vox`` = rescale(VecInt(+v)) (subject grid, subject -> template), ``fwd_vox`` =
    rescale(VecInt(-v)) (template grid, template -> subject); the roles and components are already
    canonical, only the units change."""
    inv = _xyz3(inv_vox, "inv_vox").astype(np.float32)
    fwd = _xyz3(fwd_vox, "fwd_vox").astype(np.float32)
    if inv.shape != fwd.shape:
        raise ValueError("inv %s and fwd %s grids differ" % (inv.shape, fwd.shape))
    return {"fwd_vox": fwd, "inv_vox": inv, "fwd_mm": vox_to_mm(fwd, spacing), "inv_mm": vox_to_mm(inv, spacing)}
