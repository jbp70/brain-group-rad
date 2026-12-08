"""MultiMorph (Abulnaga et al., CVPR 2025) groupwise registration of one processed group, CPU only.

One forward pass of Jay's MultiMorph clone (``<multimorph-dir>/src``, model
``trained_models/model_cvpr.pt``) over the whole group gives the forward and inverse fields; the
model is freed, then every subject is written in the MultiMorph / BrainMorph / ANTs evaluation
layout (``--components xyz --signs +++ --units mm``, the layout of Jay's run_multimorph.py on
Mindboggle, confirmed by ``check-convention``):

    <out>/<subject_dir>_fwd.nii.gz        [X,Y,Z,3] mm, atlas grid: x + fwd(x) = atlas -> subject
    <out>/<subject_dir>_inv.nii.gz        [X,Y,Z,3] mm, subject grid
    <out>/<subject_dir>_moved.nii.gz      MultiMorph Warp3d of the image (subject -> atlas)
    <out>/<subject_dir>_moved_seg.nii.gz  MultiMorph warp_segmentation (nearest), int32
    <out>/atlas.nii.gz                    mean of the moved images
    <out>/atlas_seg.nii.gz                majority vote of the moved segmentations
    <out>/run_info.json                   written last = done marker (a rerun skips the group)

Memory: the CPU fields-only pass at N 101 measured ~239 GiB MaxRSS (job 10660552) and memory grows
linearly in N (group-mean layers, all activations held). The run refuses (exit 3) when
239 GiB x N / 101 x 1.1 exceeds --mem-gb (default: SLURM_MEM_PER_NODE, else MemAvailable), unless
--force. N 202 (~526 GiB with the margin) does not fit any basic node (385 GB); use a seeded
N 101 subset (--subjects-file). On the GPU MultiMorph ran out of memory at N 101 on 48 GB.

Runs in pt_nv.sif (PyTorch); torch and MultiMorph are imported only inside the run / self-test, so
the module imports with numpy / nibabel alone (tests). See slurm/multimorph_group.sh:

    python baselines/multimorph/run_multimorph_group.py --self-test --multimorph-dir <clone>
    python baselines/multimorph/run_multimorph_group.py --multimorph-dir <clone> \
        --processed-dir <P> --label-name synthseg --subjects-file <subset.txt> --out <O> --threads 20
"""
import argparse
import importlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time

import nibabel as nib
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation import evaluate as EV  # noqa: E402
from evaluation import fields as F  # noqa: E402
from evaluation.metrics import MajorityVote  # noqa: E402

MEASURED_GIB_N101 = 239.0   # MaxRSS of the CPU fields-only pass at N 101 (job 10660552)
MARGIN = 1.1
CONVENTION = "--components xyz --signs +++ --units mm"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ numpy helpers (no torch)
def memory_estimate_gib(n):
    """Host memory of one CPU MultiMorph pass over N images: 239 GiB x N / 101, plus 10 %."""
    return MEASURED_GIB_N101 * float(n) / 101.0 * MARGIN


def field_to_xyz3(arr_3xyz):
    """MultiMorph field of one subject [3, X, Y, Z] -> [X, Y, Z, 3] float32 (Jay's run_multimorph.py
    layout = --components xyz --signs +++ --units mm)."""
    a = np.asarray(arr_3xyz)
    if a.ndim != 4 or a.shape[0] != 3:
        raise ValueError("expected a [3, X, Y, Z] field, got %s" % (a.shape,))
    return np.ascontiguousarray(np.transpose(a, (1, 2, 3, 0)), dtype=np.float32)


def write_subject_outputs(out, subject_dir, affine, fwd_xyz3, inv_xyz3, moved, moved_seg):
    """<out>/<subject_dir>_{fwd,inv,moved,moved_seg}.nii.gz with the subject image affine."""
    paths = {}
    for key, arr, dt in (("fwd", fwd_xyz3, np.float32), ("inv", inv_xyz3, np.float32),
                         ("moved", moved, np.float32), ("moved_seg", moved_seg, np.int32)):
        p = os.path.join(out, "%s_%s.nii.gz" % (subject_dir, key))
        nib.save(nib.Nifti1Image(np.asarray(arr).astype(dt), affine), p)
        paths[key] = p
    return paths


def select_subjects(processed_dir, label_name, subjects_file=None):
    """evaluation.evaluate.find_subjects (subjects file: subject names or folder names)."""
    return EV.find_subjects(processed_dir, label_name, subjects_file)


def default_mem_gb():
    """Job memory in GiB: SLURM_MEM_PER_NODE (MiB) / 1024, else MemAvailable, else None."""
    v = os.environ.get("SLURM_MEM_PER_NODE", "")
    if v.isdigit():
        return int(v) / 1024.0
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / 1024.0 ** 2
    except OSError:
        pass
    return None


def ncc(a, b, mask=None):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if mask is None:
        mask = (a != 0) | (b != 0)
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


# ------------------------------------------------------------------ MultiMorph (torch)
def import_multimorph(mm_dir):
    """Jay's clone: sys.path.insert(0, <dir>/src); layers.group, build_atlas_inference, dataloader
    (as scripts/timing/time_multimorph.py)."""
    os.environ.setdefault("NEURITE_BACKEND", "pytorch")
    os.environ.setdefault("VXM_BACKEND", "pytorch")
    src = os.path.join(os.path.abspath(mm_dir), "src")
    if not os.path.isdir(src):
        raise SystemExit("MultiMorph src/ not found in %s" % mm_dir)
    sys.path.insert(0, src)
    import torch
    group = importlib.import_module("layers.group")
    bai = importlib.import_module("build_atlas_inference")
    dl = importlib.import_module("dataloader")

    class MM(object):
        pass
    mm = MM()
    mm.torch, mm.Warp3d = torch, group.Warp3d
    mm.load_model, mm.warp_segmentation = bai.load_model, bai.warp_segmentation
    mm.SubGroupLoader3D = dl.SubGroupLoader3D
    return mm


def run_group(mm, subs, out, model_path, threads, load_model=None, info=None):
    """One forward pass over ``subs`` + per-subject outputs; run_info.json last. Returns run_info."""
    torch = mm.torch
    load_model = load_model or mm.load_model
    os.makedirs(out, exist_ok=True)
    if threads:
        torch.set_num_threads(int(threads))
    t_start = time.time()
    ds = mm.SubGroupLoader3D(data=[s["image"] for s in subs], labels=None,
                             segmentations=[s["labels"] for s in subs], file_names=None,
                             segmentation_to_one_hot=False)
    img_size = ds._get_img_size()
    sample = ds[0]
    image = torch.as_tensor(sample["image"])[None]          # [1, N, 1, X, Y, Z]
    seg = torch.as_tensor(sample["segmentation"])[None]
    t_read = time.time() - t_start
    n = int(image.shape[1])
    if n != len(subs):
        raise RuntimeError("MultiMorph loaded %d images for %d subjects" % (n, len(subs)))
    log("MultiMorph: %d images %s read in %.0f s; forward pass on CPU (%d threads)" % (
        n, tuple(int(v) for v in img_size), t_read, torch.get_num_threads()))
    model = load_model(model_path, img_size)
    if hasattr(model, "eval"):
        model = model.eval()
    t0 = time.time()
    with torch.no_grad():
        fwd, inv = model(image)
    t_fwd = time.time() - t0
    del model
    log("forward pass %.0f s" % t_fwd)
    warp = mm.Warp3d(img_size)
    affine = nib.load(subs[0]["image"]).affine
    atlas_sum, segs = None, []
    t1 = time.time()
    with torch.no_grad():
        for i, s in enumerate(subs):
            aff_i = nib.load(s["image"]).affine
            if not np.allclose(aff_i, affine, atol=1e-4):
                raise ValueError("%s: grid differs from the first subject" % s["image"])
            moved = warp(image[:, i:i + 1], fwd[:, i:i + 1])[0, 0, 0].numpy().astype(np.float32)
            wseg = mm.warp_segmentation(segmentations=seg[:, i:i + 1], warps=fwd[:, i:i + 1],
                                        interpolation_mode="nearest")[0]
            mseg = np.rint(np.asarray(wseg[0, 0, 0].numpy(), np.float64)).astype(np.int32)
            write_subject_outputs(out, s["dir"], aff_i, field_to_xyz3(fwd[0, i].numpy()),
                                  field_to_xyz3(inv[0, i].numpy()), moved, mseg)
            atlas_sum = moved.astype(np.float64) if atlas_sum is None else atlas_sum + moved
            segs.append(mseg.astype(np.uint16))
            if i % 20 == 0 or i == n - 1:
                log("wrote %d/%d %s (%.0f s)" % (i + 1, n, s["dir"], time.time() - t1))
    nib.save(nib.Nifti1Image((atlas_sum / n).astype(np.float32), affine), os.path.join(out, "atlas.nii.gz"))
    nib.save(nib.Nifti1Image(MajorityVote(np.stack(segs)).full().astype(np.int32), affine),
             os.path.join(out, "atlas_seg.nii.gz"))
    ri = dict(info or {})
    ri.update(n=n, subjects=[s["dir"] for s in subs], read_s=t_read, forward_s=t_fwd,
              write_s=time.time() - t1, total_s=time.time() - t_start, threads=torch.get_num_threads(),
              torch=torch.__version__, model=os.path.abspath(model_path) if model_path else None,
              maxrss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2,
              memory_estimate_gib=memory_estimate_gib(n), convention=CONVENTION, device="cpu")
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(ri, f, indent=2)
    log("done: %d subjects, forward %.0f s, total %.0f s, MaxRSS %.1f GiB -> %s" % (
        n, t_fwd, ri["total_s"], ri["maxrss_gib"], out))
    return ri


# ------------------------------------------------------------------ self-test
def self_test(mm_dir, keep=False):
    """Field convention on the real clone, no weights: a fake model returns a constant 2-voxel x
    translation (fwd) and its negative (inv) for a 3-subject toy group; the outputs go through
    the real SubGroupLoader3D, Warp3d and warp_segmentation. Our evaluation.fields.warp of
    MultiMorph's image with field_to_xyz3(fwd) read as xyz +++ mm must equal MultiMorph's moved
    image (NCC > 0.999)."""
    mm = import_multimorph(mm_dir)
    torch = mm.torch
    ok = True

    def check(name, cond, val):
        nonlocal ok
        ok &= bool(cond)
        log("%-64s %s  (%s)" % (name, "PASS" if cond else "FAIL", val))

    tmp = tempfile.mkdtemp(prefix="mm_selftest_")
    rng = np.random.RandomState(0)
    shape = (32, 40, 36)
    xx = np.indices(shape).astype(np.float32)
    proc = os.path.join(tmp, "processed")
    for i in range(3):
        blob = np.zeros(shape, np.float32)
        for _ in range(20):
            c = rng.uniform(6, np.array(shape) - 6)
            blob += np.exp(-((xx - c[:, None, None, None]) ** 2).sum(0) / (2 * rng.uniform(2, 4) ** 2))
        blob /= blob.max()
        lab = np.digitize(blob, [0.2, 0.4, 0.6]).astype(np.int32)
        d = os.path.join(proc, "S%d_T1w" % i)
        os.makedirs(d)
        nib.save(nib.Nifti1Image(blob, np.eye(4)), os.path.join(d, "image.nii.gz"))
        nib.save(nib.Nifti1Image(lab, np.eye(4)), os.path.join(d, "labels_synthseg.nii.gz"))
    subs = select_subjects(proc, "synthseg")

    class FakeModel(object):
        def __call__(self, image):
            fwd = torch.zeros((1, image.shape[1], 3) + tuple(image.shape[3:]), dtype=image.dtype)
            fwd[:, :, 0] = 2.0
            return fwd, -fwd

    out = os.path.join(tmp, "out")
    ri = run_group(mm, subs, out, None, 1, load_model=lambda path, size: FakeModel())
    names = sorted(os.listdir(out))
    want = sorted(["atlas.nii.gz", "atlas_seg.nii.gz", "run_info.json"]
                  + ["S%d_T1w_%s.nii.gz" % (i, k) for i in range(3) for k in ("fwd", "inv", "moved", "moved_seg")])
    check("outputs: 4 files per subject + atlas + atlas_seg + run_info", names == want, len(names))
    check("run_info: n 3, convention xyz +++ mm", ri["n"] == 3 and ri["convention"] == CONVENTION, ri["n"])
    ds = mm.SubGroupLoader3D(data=[s["image"] for s in subs], labels=None,
                             segmentations=[s["labels"] for s in subs], file_names=None,
                             segmentation_to_one_hot=False)
    img0 = np.asarray(ds[0]["image"])[0, 0].astype(np.float32)   # MultiMorph's own image of subject 0
    conv = F.Convention("xyz", "+++", "mm")
    fwd = np.asarray(nib.load(os.path.join(out, "S0_T1w_fwd.nii.gz")).dataobj, np.float32)
    moved_mm = np.asarray(nib.load(os.path.join(out, "S0_T1w_moved.nii.gz")).dataobj, np.float32)
    ours = F.warp(img0, conv.to_canonical(fwd, (1.0, 1.0, 1.0)), order=1)
    neg = F.warp(img0, F.Convention("xyz", "-++", "mm").to_canonical(fwd, (1.0, 1.0, 1.0)), order=1)
    inner = np.zeros(shape, bool)
    inner[4:-4, 4:-4, 4:-4] = True
    c_pos, c_neg = ncc(ours, moved_mm, inner), ncc(neg, moved_mm, inner)
    check("our warp (xyz +++ mm) == MultiMorph Warp3d moved image (NCC)", c_pos > 0.999, round(c_pos, 6))
    check("negated x sign fits worse (test is sensitive)", c_neg < c_pos, round(c_neg, 6))
    mseg = np.asarray(nib.load(os.path.join(out, "S0_T1w_moved_seg.nii.gz")).dataobj)
    lab0 = np.asarray(nib.load(subs[0]["labels"]).dataobj).astype(np.int32)
    ours_seg = F.warp(lab0, conv.to_canonical(fwd, (1.0, 1.0, 1.0)), order=0)
    agree = float((mseg[inner] == ours_seg[inner]).mean())
    check("moved_seg == our nearest-neighbour warp (agreement)", agree > 0.99, round(agree, 5))
    log("self-test files: %s" % tmp)
    if ok and not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    log("SELF-TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--multimorph-dir", help="Jay's MultiMorph clone (with src/ and trained_models/)")
    ap.add_argument("--model", default=None, help="default <multimorph-dir>/trained_models/model_cvpr.pt")
    ap.add_argument("--processed-dir", help="<subject_dir>/image.nii.gz + labels_<label-name>.nii.gz, one grid")
    ap.add_argument("--label-name", default="synthseg", help="labels_<name>.nii.gz (default %(default)s)")
    ap.add_argument("--subjects-file", default=None, help="subject names or folder names, one per line")
    ap.add_argument("--out", help="output folder (fields, moved, atlas, run_info.json)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0),
                    help="torch.set_num_threads (default SLURM_CPUS_PER_TASK; 0 = torch default)")
    ap.add_argument("--mem-gb", type=float, default=None,
                    help="memory available to the job in GiB (default SLURM_MEM_PER_NODE / 1024, else MemAvailable)")
    ap.add_argument("--force", action="store_true", help="run even if the memory estimate exceeds --mem-gb")
    ap.add_argument("--self-test", action="store_true", help="convention check on the clone with a fake model")
    ap.add_argument("--keep-self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        if not a.multimorph_dir:
            ap.error("--self-test needs --multimorph-dir")
        return 0 if self_test(a.multimorph_dir, a.keep_self_test) else 1
    for k in ("multimorph_dir", "processed_dir", "out"):
        if not getattr(a, k):
            ap.error("--%s is required" % k.replace("_", "-"))
    marker = os.path.join(a.out, "run_info.json")
    if os.path.isfile(marker):
        log("already done (%s exists); nothing to do" % marker)
        return 0
    subs = select_subjects(a.processed_dir, a.label_name, a.subjects_file)
    n = len(subs)
    est = memory_estimate_gib(n)
    mem = a.mem_gb if a.mem_gb is not None else default_mem_gb()
    log("N %d, memory estimate %.0f GiB (239 GiB x N / 101 x %.1f), job memory %s GiB" % (
        n, est, MARGIN, "%.0f" % mem if mem is not None else "unknown"))
    if mem is not None and est > mem and not a.force:
        log("REFUSED: the MultiMorph CPU pass at N %d needs ~%.0f GiB > %.0f GiB available; use a smaller "
            "group (--subjects-file, e.g. a seeded N 101 subset) or --force" % (n, est, mem))
        return 3
    model = a.model or os.path.join(a.multimorph_dir, "trained_models", "model_cvpr.pt")
    if not os.path.isfile(model):
        raise SystemExit("model not found: %s" % model)
    mm = import_multimorph(a.multimorph_dir)
    run_group(mm, subs, a.out, model, a.threads,
              info={"processed_dir": os.path.abspath(a.processed_dir), "label_name": a.label_name,
                    "subjects_file": os.path.abspath(a.subjects_file) if a.subjects_file else None,
                    "mem_gb": mem, "multimorph_dir": os.path.abspath(a.multimorph_dir)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
