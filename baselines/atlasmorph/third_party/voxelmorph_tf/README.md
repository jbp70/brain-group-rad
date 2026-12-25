# Vendored VoxelMorph-TF template networks (modified)

Sources:

- **voxelmorph**, https://github.com/voxelmorph/voxelmorph, branch `dev-tensorflow`, commit
  `75ac2a2cd7298af3b3d563a3f0cfa000e410d099` (2026-07-11, "[fix] pin TensorFlow branch to
  compatible Neurite release"). Licence: Apache License 2.0 (`LICENSE.md`, setup.py
  `license='Apache 2.0'`). voxelmorph 0.2 for TensorFlow / Keras; its `__init__` requires
  TensorFlow >= 2.4 and neurite >= 0.2, its setup.py says `python_requires='>=3.9'` and
  `neurite==0.2`. The repository's default branch `dev` is now PyTorch; its README points TF users
  to `dev-tensorflow`.
- **neurite**, https://github.com/adalca/neurite, tag `v0.2`, commit
  `40c0199098c390bde40bb8998dc437d5edc38871` (the layers and utilities the template networks use).
  Licence note: neurite's `LICENSE.md` is the Apache-2.0 text (the same git blob,
  `f49a4e16e68b128803cc2dcea614603632b04eac`, as voxelmorph's) and its file headers say Apache-2.0,
  while its setup.py metadata says MIT. We follow the LICENSE file and the headers.
- **pystrum**, https://github.com/adalca/pystrum, commit `d83bd99ce25e3c79789f6891c174c39ec7f5209b`
  (version 0.4, MIT in setup.py): not vendored. It is only needed to import upstream neurite in the
  equivalence self-test.

`LICENSE` in this folder is voxelmorph's `LICENSE.md`, copied verbatim (git blob
`f49a4e16e68b128803cc2dcea614603632b04eac`).

Neither voxelmorph, neurite nor pystrum is installed in the cluster container (`tf10_nv.sif`:
Python 3.8.10, TF 2.10.0) or in the local test environments, and nothing can be pip-installed into
the container (voxelmorph also declares Python >= 3.9). This folder therefore holds the minimal
subset needed to build the unconditional template network `TemplateCreation`.

## What the public code covers

- AtlasMorph (Rakic, Hoopes, Abulnaga, Sabuncu, Guttag, Dalca, "AtlasMorph", Medical Image Analysis
  110:103893, 2026; arXiv 2511.13609) builds on "Learning Conditional Deformable Templates with
  Convolutional Networks" (Dalca, Rakic, Guttag, Sabuncu, NeurIPS 2019; arXiv 1908.02738), whose
  code is part of VoxelMorph: `scripts/train_template.py` (unconditional),
  `scripts/train_cond_template.py` (conditional), `voxelmorph/networks.py` `TemplateCreation` /
  `ConditionalTemplateCreation` (built on `VxmDense` + `Unet`), `voxelmorph/layers.py`,
  `voxelmorph/utils/utils.py`, `voxelmorph/losses.py`.
- No separate AtlasMorph code release exists: the arXiv 2511.13609 HTML has no code link, and the
  author fork `mariannerakic/voxelmorph` (default branch `dev`, last commit 5d82150, 2023-01-26)
  only carries an `atlas_feats` fix. The journal additions (a label-map template with a
  segmentation loss, KDE-weighted conditional centrality, attribute-based batch sampling) are not in
  public code; `baselines/atlasmorph/core.py` implements the label-map template from the paper text
  (our own layers `TemplateParam` and `SharedVolumeWarp`, outside this folder).

## File map

| This folder | Upstream | Kept |
|---|---|---|
| `ne_utils.py` | neurite `neurite/tf/utils/utils.py` | `interpn`, `resize`, `volshape_to_meshgrid`, `ndgrid`, `meshgrid`, `sub2ind2d`, `prod_n` |
| `ne_layers.py` | neurite `neurite/tf/layers.py` | `Negate`, `LocalParamWithInput`, `MeanStream`, `_mean_update`, `_get_training_value` |
| `vxm_utils.py` | voxelmorph `voxelmorph/utils/utils.py` | `transform` (dense), `rescale_dense_transform`, `integrate_vec` (`ss`, `quadrature`), `is_affine_shape`, `validate_affine_shape` |
| `vxm_layers.py` | voxelmorph `voxelmorph/layers.py` | `SpatialTransformer`, `VecInt`, `RescaleTransform` |
| `vxm_networks.py` | voxelmorph `voxelmorph/networks.py` + `voxelmorph/py/utils.py`; neurite `neurite/tf/modelio.py` | `VxmDense`, `TemplateCreation`, `Unet`, `_conv_block`, `_upsample_block`; `default_unet_features`; `ReferenceContainer` |
| `vxm_losses.py` | voxelmorph `voxelmorph/losses.py` | `NCC`, `MSE`, `Grad` (verbatim) |
| `__init__.py` | (ours) | source URLs and commits, no imports |

The kept functions and classes are copied verbatim (each file keeps the upstream module docstring
with its copyright and licence notice) except for the modifications below, which are also listed at
the top of each file and marked `MODIFIED` in the code.

## Modifications

- Imports: only what the subset needs. `import neurite as ne` is replaced by a namespace object
  (`types.SimpleNamespace`) whose `layers` / `utils` are the vendored `ne_layers` / `ne_utils`
  modules, so upstream calls such as `ne.utils.interpn(...)` and `ne.layers.MeanStream(...)` are
  unchanged; in `ne_utils.resize` the self-references `ne.utils.ndgrid` / `ne.utils.interpn` call
  the local functions.
- `vxm_networks.py`: `VxmDense` and `TemplateCreation` subclass `tf.keras.Model` instead of
  neurite's `LoadableModel` and drop the `@store_config_args` decorator (no `get_config`, no loading
  from `.h5`); `self.references` is the plain attribute container `ReferenceContainer`. HyperMorph
  (`VxmDense(hyp_model=...)`, `Unet(hyp_input=..., hyp_tensor=...)`, `_conv_block(hyp_tensor=...)`)
  and `VxmDense(use_probs=True)` raise `ValueError` instead of building those branches (their layers
  are not vendored; the upstream code after the `raise` is left in place). The default path is
  unchanged: layer names and the order in which layers are created equal upstream's, so the weight
  lists match one to one. `ModelCheckpointParallel` is not exported.
- `vxm_utils.py`: `transform` accepts dense displacement fields only (an affine matrix raises
  `ValueError`; `affine_to_dense_shift` is not vendored); `integrate_vec(method='ode')` raises
  `ValueError` (it needs `tf.contrib.integrate.odeint`, which TF 2 does not have).
- `vxm_layers.py`: `RescaleTransform.build` raises `ValueError` for an affine transform
  (`rescale_affine` is not vendored).
- Python 3.8: the kept code has no PEP 585/604 annotations and no `np.float` / `np.int`; nothing had
  to change for this.

Unchanged upstream behaviour worth knowing: `MeanStream.call` updates its `mean` / `count` weights
with `Variable.assign` inside `call()`, without `add_update()`. Under eager execution and inside a
`tf.function` (our training loop) the assign ops run. In TF1 graph mode
(`tf.compat.v1.disable_eager_execution()`, which upstream `scripts/train_template.py` calls) no fetch
depends on them; the self-test measures what happens there (INFO line of group `upstream`).

## Equivalence check

`python baselines/atlasmorph/selftest.py --device cpu --upstream-dir <dir with clones voxelmorph/,
neurite/, pystrum/ at the commits above>` (group `upstream`) imports the upstream packages (`tqdm`
and `skimage` / `skimage.measure` stubbed when absent; `sys.modules` and `sys.path` restored
afterwards), builds upstream `vxm.networks.TemplateCreation` and the vendored one, checks that the
weight names and shapes are equal in order, copies the weights, and compares the forward outputs,
the `MeanStream` state, `NCC` / `MSE` / `Grad`, and one training step: upstream compiled with the
loss list and weights of `scripts/train_template.py` (`compiled_loss`, its gradients and
`train_on_batch`) against our TF2 loss terms.
