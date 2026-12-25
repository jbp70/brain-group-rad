"""Modified copy of the Atlas-GAN model code (https://github.com/neel-dey/Atlas-GAN, MIT License).

Provenance constants only (no TensorFlow import here); see README.md for the file map, the list of
changes and how UPSTREAM.diff is regenerated. Checked by ``baselines/atlasgan/selftest.py --groups
upstream`` (checks U0 and U9).
"""

UPSTREAM_URL = "https://github.com/neel-dey/Atlas-GAN"
UPSTREAM_COMMIT = "4f30012d742432c9f565c1676a2fce1342a61e1f"
UPSTREAM_DATE = "2021-05-11"

# vendored file (this folder) -> upstream path; this order is the order of the files in UPSTREAM.diff
VENDORED = {
    "networks.py": "src/networks.py",
    "losses.py": "src/losses.py",
    "discriminator_augmentations.py": "src/discriminator_augmentations.py",
    "film.py": "src/film.py",
    "trilinear.py": "src/trilinear.py",
    "optimizers.py": "src/optimizers.py",
}

# sha256 of the pristine upstream files after CRLF -> LF normalisation (git blobs at UPSTREAM_COMMIT)
UPSTREAM_SHA256 = {
    "src/networks.py": "8aeb29b464540f0504cf1563d95089b5d150fdad6f42fd5d7991287c22472804",
    "src/losses.py": "f3f0d44652d5943b181ee4c7d39dc70cd0ab535692b8972c7feb962b98f05f48",
    "src/discriminator_augmentations.py": "fb41741a1ad627415b1cb203cffbe24947bca4705a4b85fb2348658ab6371b9c",
    "src/film.py": "1847dfbbe8de9dd006b670d5c4c26cf08e7a33ded21b8bc61f57f13fdf0d53d3",
    "src/trilinear.py": "dd56475062699aed36e9b6739d3a7f91b1480b7fc3c0e19a0b434f727092a71d",
    "src/optimizers.py": "1a21cadc3271293267ad3c17d203ad66f69d885ab522feff608e3b01011ece1b",
    "train_script.py": "4c80f51a130fcb3dd5ac055d5bd162448a02c730ce90c0fb9f08f03009e6dc7d",
}

# upstream code that is not vendored -> what replaces it in this repository
REPLACED = {
    "src/data_generators.py": "baselines/atlasgan/data.py",
    "train_script.py": "baselines/atlasgan/steps.py + train_atlasgan.py",
    "ext/voxelmorph + ext/neurite-master": "baselines/atlasgan/vxm_ops.py",
    "tensorflow_addons": "baselines/atlasgan/third_party/tfa",
}
