# Vendored Atlas-GAN model code (modified)

Source: https://github.com/neel-dey/Atlas-GAN, commit `4f30012d742432c9f565c1676a2fce1342a61e1f`
(2021-05-11, "update README"; tip of master, the repository has 3 commits). Licence: MIT License,
Copyright (c) 2021 Neel Dey; `LICENSE` in this folder is the upstream `LICENSE.txt`, copied verbatim
(same git blob, d4b2d7bdabe2a3e9cb96b0686e09f3875659a47f).

Paper: N. Dey, M. Ren, A. V. Dalca, G. Gerig, "Generative Adversarial Registration for Improved
Conditional Deformable Templates", ICCV 2021 (arXiv 2105.04349).

Upstream environment (`environment.yml`): Python 3.8.5, tensorflow-gpu 2.2.0, tensorflow-addons
0.11.2. Here: TensorFlow 2.10 (cluster `tf10_nv.sif`: Python 3.8.10, no pip installs; local `tf_gpu`:
Python 3.9.13).

`../tfa/spectral_normalization.py` is `tensorflow_addons/layers/spectral_normalization.py` of
tensorflow/addons tag v0.11.2 (git blob 958137433f9f07751a916770e40ce24191fb4232; Apache License 2.0,
`../tfa/LICENSE` = the tag's LICENSE, git blob 93cc9aae613e679b1d3b6908b655d4ab9978c1a1) with the
`typeguard` import and the `@typechecked` decorator removed (3-line notice at the top). The class still
registers as Keras serializable `Addons>SpectralNormalization`, so do not import the real
`tensorflow_addons` in the same process (none of our code does).

## File map

| This folder | Upstream | Status |
|---|---|---|
| `networks.py` | `src/networks.py` | modified (imports, grid literals) |
| `losses.py` | `src/losses.py` | modified (imports) |
| `discriminator_augmentations.py` | `src/discriminator_augmentations.py` | modified (explicit random draws) |
| `film.py`, `trilinear.py`, `optimizers.py` | `src/film.py`, `src/trilinear.py`, `src/optimizers.py` | verbatim (header notice only) |
| `LICENSE` | `LICENSE.txt` | verbatim |

Not vendored (`REPLACED` in `__init__.py`):

| Upstream | Replaced by |
|---|---|
| `src/data_generators.py` (SimpleITK / npz loaders, `np.random.choice` draws) | `baselines/atlasgan/data.py` |
| `train_script.py` (argparse, data globbing and `fit()` at import, TensorBoard) | `baselines/atlasgan/steps.py` + `train_atlasgan.py` |
| `ext/voxelmorph`, `ext/neurite-master` (2021 snapshot, GPLv3 file headers) | `baselines/atlasgan/vxm_ops.py` (our own code, written from a behaviour specification) |
| `tensorflow_addons` | `baselines/atlasgan/third_party/tfa` |

`__init__.py` also holds `UPSTREAM_SHA256`, the sha256 of the pristine files after CRLF -> LF
normalisation (the 6 vendored ones and `train_script.py`).

## Modifications

Each changed line is marked `# [bgr]`; each file starts with a 3-line `# [bgr]` notice.
`UPSTREAM.diff` is the complete unified diff against the upstream files.

`networks.py`:

- (a) Imports: `SpectralNormalization`, `InstanceNormalization` from `baselines.atlasgan.third_party.tfa`
  (was `tensorflow_addons.layers`); `LocalParamWithInput`, `MeanStreamOld as MeanStream`,
  `SpatialTransformer`, `VecInt`, `RescaleTransform` from `baselines.atlasgan.vxm_ops` (were neurite /
  voxelmorph); `import sys` and the four `sys.path.append('./ext/...')` lines removed.
- (b) `Generator`: `half = tuple(int(d) // 2 for d in input_resolution[:3])` replaces the hardcoded
  half-resolution template-branch grid of a 160x192x160 input in all 9 places (`(80, 96, 80, 8)` 6x ->
  `half + (8,)`, `(80 * 96 * 80 * 8)` 2x and `(80*96*80*8)` 1x -> `int(np.prod(half)) * 8`), plus a
  `ValueError` when a spatial size is not divisible by 16. At 160x192x160 the network is unchanged.
  Defaults, layer order, names and initialisers are unchanged.

`losses.py`: `Grad`, `NCC`, `NonSquareNCC` from `baselines.atlasgan.vxm_ops` (was
`voxelmorph.tf.losses`); `import sys` and the `sys.path` lines removed.

`discriminator_augmentations.py`:

- `disc_augment(image_batch, flip_choice, lr_u, shifts, intensity_mods=False)`: the left-right
  uniform `lr_u` (float32 [1]; flip when > 0.5) and the translations `shifts` (int32 [B, 3]) are inputs
  instead of `tf.random.uniform` calls; `rand_translation(x, shifts, ratio=0.05)` takes
  `translation_x/y/z = shifts[:, 0:1] / [:, 1:2] / [:, 2:3]` (the `shift` bound line is kept). The flip
  and gather code is unchanged.
- `intensity_mods=True` raises `NotImplementedError`; `rand_brightness`, `rand_saturation`,
  `rand_contrast` are removed (upstream never enables them: `train_script.py` passes `False`).

The draws come from `baselines.atlasgan.data.iteration_draws` (one numpy stream per iteration).

## TF 2.10 findings (pristine upstream, checked by the self-test)

The unmodified upstream `src/*.py` and the bundled voxelmorph / neurite code build and train under
TF 2.10 with three runtime shims (applied only inside `selftest.py`'s `_upstream_modules`):

1. `from tensorflow.python import roll as _roll` (neurite `tf/layers.py`) fails in TF 2.10 ->
   alias `tensorflow.python.roll = tf.roll`.
2. `tensorflow_addons` is not installable in `tf10_nv.sif` (TFA 0.11.2 targets TF 2.2 / 2.3) -> stub
   modules `tensorflow_addons` / `tensorflow_addons.layers` carrying `../tfa`'s `SpectralNormalization`
   (`InstanceNormalization` is only needed with `normreg=True`, not used in the paper).
3. The neurite / voxelmorph package `__init__` files import IPython, sklearn, skimage, tqdm, PIL, h5py,
   matplotlib -> lightweight package objects; only `neurite/py/utils.py`, `neurite/tf/utils/utils.py`,
   `neurite/tf/layers.py`, `voxelmorph/tf/{layers,utils,losses}.py` (and `ext/pynd-lib`) are loaded.

Grid-specific, not TF-specific: the `(80, 96, 80, 8)` literals of `src/networks.py` are substituted in the
source for test grids other than 160x192x160; `train_script.py` hardcodes the registration-only zeros
`(batch_size, 10, 12, 10, 1)` and the TensorBoard slice indices 80 / 96 / 70, so its step functions
only run on grids larger than (80, 96, 70) (the self-test uses 96x112x80).

Behaviour worth knowing:

- neurite `MeanStream_old` (here `vxm_ops.MeanStreamOld`) has the weights `[cap, mean, count]` (the
  cap Variable is created before `Layer.__init__`) and updates its stream on EVERY call while the
  layer is trainable, also with `training=False`: each training iteration adds 2 to the count (the
  generator runs in the D step and in the G step). `baselines.atlasgan.model.TemplateFields` reads the
  template and fields through a sub-model without that layer, so inference never changes it.
- Spectral normalisation normalises the kernels IN PLACE on every `training=True` call, so the order of
  the discriminator calls in a D step matters (augmented reals, augmented fakes, R1 on the reals).
- Shared augmentation draw: inside one traced upstream D step both `disc_augment` calls (fakes, then
  reals) run the same traced function, so they get the SAME left-right flip and the SAME translation;
  only the two flip choices (drawn in `disc_train_step`) differ. The self-test (U8) sees exactly 6
  random draws in the trace that runs `disc_augment` (2 choices, 1 left-right, 3 translations; separate
  draws would need 10). The first call traces `disc_train_step` twice because it creates the Adam slot
  variables; the second trace reuses the traced `disc_augment` and only draws the two flip choices.
  `data.iteration_draws` therefore draws one `lr_u` and one `shifts` per iteration for both.

## Regenerating UPSTREAM.diff

After any change to a vendored file (the self-test check U9 fails when the diff is stale):

    python baselines/atlasgan/selftest.py --atlasgan-dir <clone of neel-dey/Atlas-GAN at 4f30012> --write-upstream-diff

It refuses a clone whose files differ from `UPSTREAM_SHA256`. The diff is `difflib.unified_diff` (3
context lines) of the LF-normalised pristine file (`a/src/<f>`) and the vendored file
(`b/baselines/atlasgan/third_party/atlasgan_neeldey/<f>`), files in `VENDORED` order.

## Equivalence check

`python baselines/atlasgan/selftest.py --groups upstream --atlasgan-dir <clone>` (default grid 96x112x80;
`--upstream-grid 160x192x160` runs the upstream `networks.py` unmodified) imports the pristine upstream
code with the shims above, as fresh module objects, and compares: U0 file hashes; U1 imports; U2 the
paper-configuration generator (g_ch 32, unconditional, `ours`, clip) and discriminator (d_ch 64) built by
both (weight lists equal, ours copied into upstream); U3 a `training=False` forward pass; U4 one
`training=True` call (outputs and all weights afterwards, incl. the in-place spectral-norm kernels, `u`
and the MeanStream); U5 `vxm_ops` against the bundled voxelmorph / neurite ops; U6 the vendored
`generator_loss` / `discriminator_loss`; U7 `disc_augment` (8 flip combinations x 2 shift sets, the
upstream one run eagerly with `tf.random.uniform` replaced by queued values); U8 one D step and one G
step of `baselines.atlasgan.steps.make_steps` against `train_script.py`'s own `disc_train_step` /
`gen_train_step` (extracted with `ast`, executed unmodified; losses read from their TensorBoard
summaries; every G / D variable, Adam slot and optimizer iteration compared); U9 `UPSTREAM.diff` current.
