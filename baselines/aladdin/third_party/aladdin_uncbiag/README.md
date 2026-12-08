# Vendored Aladdin code (modified)

Source: https://github.com/uncbiag/Aladdin, commit `19eed35ba5e1c0255ffdd32398f275d7a69e2f7d`
(2022-07-04). Licence: Apache License 2.0; `LICENSE` in this folder is the upstream file,
copied verbatim (same git blob, 261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64).

Paper: Z. Ding, M. Niethammer, "Aladdin: Joint Atlas Building and Diffeomorphic Registration
Learning with Pairwise Alignment", CVPR 2022.

The upstream training scripts cannot run here (hardcoded data paths, SimpleITK, tensorboardX,
`.cuda(args.gpu)` inside the model constructor). This folder holds a minimal modified copy of the
model and of the loss / warp helpers. The training loop is our own re-implementation of
`code/SVF_train_forward_atlas_parameterized.py` in `baselines/aladdin/core.py` and
`baselines/aladdin/train_aladdin.py`.

## File map

| This folder | Upstream | Kept |
|---|---|---|
| `svf_model.py` | `code/atlas_models.py` | `conv_bn_rel`, `SVF_resid` (module names and order unchanged, so `state_dict` keys are equal) |
| `utils.py` | `code/atlas_utils.py` | `Bilinear`, `identity_map`, `not_normalized_identity_map`, `gen_identity_map`, `get_sim_loss`, `get_pair_sim_loss`, `get_pair_sim_loss_image_space`, `get_reg_loss`, `get_first_order_reg_loss` |
| `utils.py` | `code/losses.py` | `NCCLoss`, `LNCCLoss`, `DiceLossMultiClass`, `GradLoss`, `BendingEnergyLoss` |

## Modifications (also listed at the top of each file)

`svf_model.py`:

- (a) `SVF_resid.__init__(img_sz, bn=False, int_steps=7)` without the `args` namespace; the
  identity map is a non-persistent buffer instead of `gen_identity_map(...).cuda(args.gpu)`;
  `int_steps` is an argument (default 7, upstream's hardcoded value).
- (b) `forward()` is split into `_body(x) -> flow` (verbatim conv path) and
  `integrate(flow) -> (pos_flow, neg_flow)` (verbatim scaling-and-squaring loop).
- (c) `integrate()` casts the flow to float32 and runs with autocast disabled (no-op in float32).
- (d) `grad_checkpoint` attribute (default False): `_body` and each integration step run through
  `torch.utils.checkpoint` when set.
- `FcRel` (unused by `SVF_resid`) is not copied.

`utils.py`:

- Only the subset above; no SimpleITK import, no hardcoded paths.
- `LNCCLoss`: box filters created on `input.device` instead of with `.cuda()`.
- SSD: `nn.MSELoss(size_average=True)` -> `nn.MSELoss(reduction="mean")` (same value), through a
  shared selector `_sim_criterion` used by the three similarity helpers.
- `DiceLossMultiClass`: label-map targets (upstream calls the undefined `mask_to_one_hot`) raise
  `ValueError`; one-hot / probability targets are unchanged.
- Commented-out code and some comments / docstrings removed or shortened.

## Equivalence check

`python baselines/aladdin/selftest.py --device cpu --aladdin-dir <clone of the upstream repo at
19eed35>` (group `upstream`) imports the upstream modules (SimpleITK / tensorboardX stubbed,
`.cuda` patched to a no-op on CPU), loads our `SVF_resid` weights into the upstream `SVF_resid`
(strict) and compares the forward outputs, `NCCLoss`, `LNCCLoss`, `BendingEnergyLoss`, `GradLoss`,
`Bilinear` and the loss terms of one training iteration (incl. the image-space pair loss) with the
upstream code; every difference must be <= 1e-6.
