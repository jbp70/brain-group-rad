"""AtlasMorph baseline settings (TF-free, Python 3.8): the training parser and its defaults, the loss
configuration, architecture constants and the reference strings of the papers and upstream code.

Variant: AtlasMorph-Uncond (unconditional template creation, Dalca et al. NeurIPS 2019, as the
`TemplateCreation` network of VoxelMorph-TF) with a jointly learned label-map template (Rakic et al.,
"AtlasMorph", MedIA 2026); ``--seg-weight 0`` = AtlasMorph-Uncond-no-Seg. Defaults (plan D3) are the
paper's loss weights in the upstream code forms:

    total = image_weight x image + seg_weight x seg + mean_weight x mean + grad_weight x grad
    image = voxel-mean squared error between the template warped to the subject (y_source) and the
            subject (MSE().loss; ``--image-loss ncc`` = batch mean of NCC().loss, the upstream default)
    seg   = voxel-mean categorical cross-entropy of the warped label template vs the train18 labels
            (background included; the value of Keras' sparse CE from probabilities, which clips them to
            [1e-7, 1 - 1e-7] and renormalises; computed from the true-class probability, core.seg_ce)
    mean  = MSE().loss(0, MeanStream(neg_flow, cap=100))   (centrality, upstream TemplateCreation)
    grad  = batch mean of Grad('l2', loss_mult=2).loss(pos_flow)   (smoothness of the full-res field)

with lambda_img 20, lambda_seg 0.2, lambda_c 0.1, lambda_a 1 (AtlasMorph sec. 3.7), Adam lr 1e-4,
batch 3, 400,000 iterations (4000 epochs x 100 steps). The upstream train_template.py defaults
(``--image-loss ncc --image-weight 1 --seg-weight 0 --mean-weight 1 --grad-weight 1 --batch-size 1
--iters 150000``) are reachable by flags.
"""
import argparse

from baselines.atlasmorph.third_party import voxelmorph_tf as VT

# U-Net features of VxmDense (upstream default_unet_features = AtlasMorph sec. 3.7)
ENC_NF = [16, 32, 32, 32]
DEC_NF = [32, 32, 32, 32, 32, 16, 16]
INT_STEPS = 7          # scaling-and-squaring steps (VxmDense default)
INT_RESOLUTION = 2     # integration at half resolution (VxmDense default)
N_CLASSES = 19         # train18 labels + background (label-map template channels)
MEAN_CAP = 100         # MeanStream cap (TemplateCreation default)
SHAPE_MULTIPLE = 16    # four 2x max-pooling levels of the U-Net

# Settings that may change between a run and its resumption.
RESUME_IGNORE = ("export_root", "run_dir", "max_iters", "max_hours", "num_workers", "force_resume",
                 "probe_iters", "probe_json", "device")

PAPERS = {
    "atlasmorph": "M. Rakic, A. Hoopes, S. M. Abulnaga, M. R. Sabuncu, J. V. Guttag, A. V. Dalca, "
                  "AtlasMorph, Medical Image Analysis 110:103893 (2026), arXiv 2511.13609",
    "conditional_templates": "A. V. Dalca, M. Rakic, J. Guttag, M. R. Sabuncu, Learning Conditional "
                             "Deformable Templates with Convolutional Networks, NeurIPS 2019, "
                             "arXiv 1908.02738",
}
UPSTREAM = {
    "voxelmorph": {"url": VT.VXM_URL, "branch": VT.VXM_BRANCH, "commit": VT.VXM_COMMIT},
    "neurite": {"url": VT.NEURITE_URL, "tag": VT.NEURITE_TAG, "commit": VT.NEURITE_COMMIT},
    "pystrum": {"url": VT.PYSTRUM_URL, "commit": VT.PYSTRUM_COMMIT},
    "script": "scripts/train_template.py (unconditional template creation)",
}


class LossConfig(object):
    """Loss terms and weights (defaults = plan D3)."""

    IMAGE_LOSSES = ("mse", "ncc")

    def __init__(self, image_loss="mse", image_weight=20.0, seg_weight=0.2, mean_weight=0.1, grad_weight=1.0):
        if image_loss not in self.IMAGE_LOSSES:
            raise ValueError("image_loss must be one of %s, got %r" % (", ".join(self.IMAGE_LOSSES), image_loss))
        self.image_loss = image_loss
        self.image_weight = float(image_weight)
        self.seg_weight = float(seg_weight)
        self.mean_weight = float(mean_weight)
        self.grad_weight = float(grad_weight)
        for name in ("image_weight", "seg_weight", "mean_weight", "grad_weight"):
            if getattr(self, name) < 0:
                raise ValueError("%s must be >= 0, got %r" % (name, getattr(self, name)))

    def as_dict(self):
        return {"image_loss": self.image_loss, "image_weight": self.image_weight, "seg_weight": self.seg_weight,
                "mean_weight": self.mean_weight, "grad_weight": self.grad_weight}

    @classmethod
    def from_dict(cls, d):
        return cls(d["image_loss"], d["image_weight"], d["seg_weight"], d["mean_weight"], d["grad_weight"])

    @classmethod
    def from_args(cls, args):
        return cls(args.image_loss, args.image_weight, args.seg_weight, args.mean_weight, args.grad_weight)

    def __repr__(self):
        return "LossConfig(%s)" % ", ".join("%s=%r" % kv for kv in sorted(self.as_dict().items()))


def build_train_parser():
    p = argparse.ArgumentParser(description="Train AtlasMorph-Uncond (learned intensity + label-map template) "
                                            "on the npy export (LUMIR).")
    p.add_argument("--export-root", required=True, help="npy export (export_manifest.csv)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--image-loss", default="mse", choices=list(LossConfig.IMAGE_LOSSES))
    p.add_argument("--image-weight", type=float, default=20.0, help="lambda_img")
    p.add_argument("--seg-weight", type=float, default=0.2,
                   help="lambda_seg; 0 = no label-map template (AtlasMorph-Uncond-no-Seg)")
    p.add_argument("--mean-weight", type=float, default=0.1, help="lambda_c (centrality, MeanStream)")
    p.add_argument("--grad-weight", type=float, default=1.0, help="lambda_a (smoothness, Grad l2)")
    p.add_argument("--mean-cap", type=int, default=MEAN_CAP, help="MeanStream cap")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--iters", type=int, default=400000)
    p.add_argument("--val-every", type=int, default=10000)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-n", type=int, default=100,
                   help="initial templates from the first N training cases (upstream: mean of 100)")
    p.add_argument("--num-workers", type=int, default=2, help="data loading threads (0 = synchronous)")
    p.add_argument("--max-iters", type=int, default=0, help="stop (and save) at this iteration")
    p.add_argument("--max-hours", type=float, default=0.0,
                   help="save and exit 3 at the first iteration after this many hours")
    p.add_argument("--probe-iters", type=int, default=0, help="memory/speed probe: N iterations only")
    p.add_argument("--probe-json", default=None)
    p.add_argument("--val-max", type=int, default=0, help="0 = all validation images")
    p.add_argument("--force-resume", action="store_true")
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--shape", default=None, help=argparse.SUPPRESS)  # test override, e.g. 32x48x32
    return p


def build_predict_parser():
    p = argparse.ArgumentParser(description="Register every subject of a processed folder (Mindboggle) to the "
                                            "learned template of a train_atlasmorph.py checkpoint and write the "
                                            "fields in our layout (xyz +++ mm).")
    p.add_argument("--ckpt", required=True,
                   help="checkpoint directory <run>/ckpt (latest checkpoint) or a prefix <run>/ckpt/ckpt-<N>; "
                        "config.json is read from <run>")
    p.add_argument("--processed-dir", required=True, help="e.g. .../data/processed/mindboggle")
    p.add_argument("--out", required=True)
    p.add_argument("--label-name", default="dkt31aseg")
    p.add_argument("--subjects-file", default=None, help="optional list of subject folder names")
    p.add_argument("--max-subjects", type=int, default=0, help="first N subjects only (smoke; 0 = all)")
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--no-moved", dest="write_moved", action="store_false",
                   help="do not write <subject_dir>_moved.nii.gz (check-convention needs them)")
    return p
