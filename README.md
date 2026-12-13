# brain-group-rad

Groupwise registration of 3D brain MRI with one network. Given a group of N scans, the model
predicts rigid, affine and diffeomorphic deformable transforms that map every scan to an unbiased
central space defined by the group itself. Any pairwise map between two scans of the group is
obtained by composing their transforms, so a group of N needs N predictions instead of N(N-1).

The code is written for TensorFlow 2.10 and NVIDIA DALI, and runs on Python 3.8.

## Method overview

- **Group network.** A shared encoder processes each image; group blocks exchange information
  across the images of a group, so the output for one scan depends on the others. The group
  configuration (`--group-config none|E|B|A`) selects where the group blocks sit. Config B (group
  blocks in the decoders only) is the default.
- **Linear heads.** Rigid and affine parameters per image, centred over the group so the template
  is the group mean. An optional shared global transform G can be trained on top.
- **Deformable decoder.** A U-Net decoder predicts a stationary velocity field per image. Fields
  are centred over the group in log space and integrated by scaling and squaring, which gives an
  exact inverse.
- **Resolution cascade.** Training runs at 4 mm, then 2 mm, then 1 mm (levels 4, 2, 1). Each
  level is warm-started from the previous level, whose stages stay frozen. Memory at full
  resolution is handled with mixed precision, gradient checkpointing, a lean sampler, split group
  convolutions and per-pair recomputation.
- **Losses.** Linear tasks use a point loss in mm² on the centred and pairwise transforms
  against the known synthetic misalignment. The deformable task uses template and
  pairwise soft Dice on SynthSeg labels, template and pairwise LNCC, and a smoothness penalty.
- **Optional extras.** SynthMorph-style synthetic contrasts during training (`--synth-prob`), a
  learned template head that sharpens the group atlas, 8-flip test-time augmentation and post-hoc
  re-centring of the group at inference.

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | Training entry point for one pyramid level (rigid / affine / deform, cascades) |
| `predict.py` | Groupwise prediction: writes forward / inverse fields, moved images and the atlas |
| `eval_synth.py` | Post-training evaluation on synthetic contrasts |
| `models/` | Group network, layers, cascade, diffeomorphic integration, transforms, memory model |
| `data_loading/` | DALI pipelines, TF post-processing, intensity augmentation, contrast synthesis |
| `runtime/` | Argument parsing, training loop, losses, metrics, checkpoints, logging |
| `inference/` | Streaming group prediction, TTA, re-centring, linear evaluation |
| `evaluation/` | Metrics for saved fields (`python -m evaluation`), per-group aggregation and comparison |
| `preprocessing/` | Dataset pipeline (`python -m preprocessing`): manifests, registration to the template grid, SynthSeg, QC, export to per-level `.npy` |
| `baselines/` | Wrappers for ANTs, SynthMorph, BrainMorph, MultiMorph and Aladdin |
| `scripts/` | Analysis, figures, timing and helper tools |
| `slurm/` | SLURM job scripts for training, prediction, evaluation and baselines |
| `tests/` | Unit tests (`unittest`); `tests/gpu/` holds GPU and DALI checks |

## Environment

The training and inference code expects exactly these versions (the NVIDIA TF 2.10 container):

- Python 3.8, TensorFlow 2.10 (CUDA 11.2, cuDNN 8.1), NVIDIA DALI 1.18
- numpy 1.21.1, scipy 1.4.1, nibabel 3.1.1, PyYAML 6.0, matplotlib 3.5.0

Keep code compatible with Python 3.8 and these library versions. TF32 must stay disabled
(`models.precision.configure_tf_precision()`), because on A100 GPUs it degrades the matrix maths.

Preprocessing also needs FreeSurfer (`mri_synthstrip`, `mri_synthseg`), FSL and ANTs. See
`preprocessing/requirements.txt` and `preprocessing/run_in_container.sh`.

## Usage

### 1. Preprocess and export data

```bash
python -m preprocessing check-tools --config preprocessing/config_example.yaml
python -m preprocessing build-manifest ...
python -m preprocessing run ...
python -m preprocessing synthseg ...
python -m preprocessing qc-summary ...
python -m preprocessing export-npy ...
```

Each dataset has a YAML config in `preprocessing/` (LUMIR, Mindboggle, MIRIAD, ADNI tau). Run
`python -m preprocessing <command> --help` for the arguments. The export writes per-level images
and labels plus an `export_manifest.csv` that the training pipelines read.

### 2. Train

One level at a time:

```bash
python main.py --data <export_root> --level 4 --task-ratio rigid:1,affine:1,deform:2 \
    --group-size 32 --deform-group-size 16 --steps 16000 --results <dir>
python main.py --data <export_root> --level 2 --cascade-from <level-4 run>/ckpt/last ...
python main.py --data <export_root> --level 1 --cascade-from <level-2 run>/ckpt/last ...
```

Quick checks without real data:

```bash
python main.py --overfit-one-group --overfit-synthetic --task-ratio deform:1 --group-size 4
python main.py --data <export_root> --dry-run
```

On a SLURM cluster, `slurm/r_level4.sh`, `slurm/r_level2.sh` and `slurm/r_level1.sh` hold the
recipe for each level, and `slurm/r_cascade.sh` runs all three levels in one allocation from a
frozen copy of the code. Use the last checkpoint (`ckpt/last`) of each level as the source for the
next one.

### 3. Predict

```bash
python predict.py run --checkpoint <run>/ckpt/last --processed-dir <processed> --out <dir> \
    --branches deform --tta flip8 --recenter 2
```

The whole group is processed at once with exact group-mean streaming. Output per subject:
`<subject>_fwd.nii.gz` and `<subject>_inv.nii.gz` (displacements in mm, components xyz, signs
+++) and `<subject>_moved.nii.gz`, plus `atlas.nii.gz`, `atlas_seg.nii.gz` and `predict.json`.
`predict.py check-streaming` verifies streamed against unchunked prediction, and
`predict.py linear-eval` measures rigid / affine recovery on synthetic misalignments.

### 4. Evaluate

```bash
python -m evaluation check-convention ...   # detect field component order / signs of a method
python -m evaluation run ...                # template and pairwise Dice, LNCC, folding, inverse error, centrality
python -m evaluation.groups compare ...     # paired comparison across methods
```

Baselines write the same file layout, so all methods go through the same evaluation.

## Conventions

- Coordinates are in mm, centred at `(n-1)/2` voxels.
- `T_i` maps template to image. Pairwise maps are `T_j ∘ T_i⁻¹` for deformable and
  `A_j⁻¹ A_i` for linear transforms.
- Flips are applied as `F T F`.

## Tests

```bash
python -m unittest discover -s tests
```

Every TensorFlow test imports `tests.tf_setup` first. `tests/run_tests_wsl.sh` runs the full
suite locally under WSL: a Python 3.8 syntax check, the TF-free tests, then each TF test module in
its own process. The full suite takes about 90 minutes. Tests that need DALI are skipped when DALI
is not installed. The GPU checks in `tests/gpu/` are run separately on a GPU node.
