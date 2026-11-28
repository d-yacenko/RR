RR: Recurrent Backbones
======================

RR is a family of shared-cell recurrent image models for PyTorch. This initial
release contains two ImageNet-1K classifiers. Segmentation variants
are reserved for a later release and are not included here.

Authors
-------

Dmitry Iatsenko and Ivan S. Petrushin.

Quick Start
-----------

With PyTorch and torchvision installed::

    import torch
    model = torch.hub.load('d-yacenko/RR:v1.0.0', 'rr', weights='DEFAULT', trust_repo=True).eval()
    predictions = model.predict('/path/to/image.jpg')

Use ``'rr_lite'`` for RR-Lite. Code is pinned to release ``v1.0.0``; selected
weights are downloaded on first use, SHA256-verified and cached locally.
See MODEL_CARD.rst for model details and the associated paper.

Models and weights
------------------

============= =========== ============ ======== ========
Model         Parameters  GMAC at T=12  Top-1 %  Top-5 %
============= =========== ============ ======== ========
RR            3,249,298    76.05        69.768   88.964
RR-Lite       1,485,010    9.66         68.442   88.284
============= =========== ============ ======== ========

These are the selected ImageNet-1K EMA checkpoints described in the TMLR
manuscript, not newly trained models. Dense training ran for 120 epochs
(selected epoch 111); Lite completed 300 epochs (selected epoch 295).
The metrics compare these separately trained checkpoints, not a budget-matched
factorization ablation. This software does not recompute ImageNet
accuracy. ``release_assets/MANIFEST.json`` records exact file identities.

Names in the fixed reproduction archive are ``RR-HRec40`` and
``RR-HRec40-Lite``. Earlier development software used GRLNet/StabHRec40.
RR and RR-Lite refer to the same evaluated architectures and selected tensors.
The archived reproduction package is unchanged. Software release tags do not
denote new model architectures or versions of unfinished training.

Installation
------------

The recommended installation uses the prebuilt release wheel. It does not
require Git or a source build::

    python -m pip install "https://github.com/d-yacenko/RR/releases/download/v1.0.0/rr_backbones-1.0.0-py3-none-any.whl"

In a Jupyter/IPython notebook, install into the active kernel with::

    %pip install "https://github.com/d-yacenko/RR/releases/download/v1.0.0/rr_backbones-1.0.0-py3-none-any.whl"

Alternatively, install the same pinned release from source (requires Git and
access to the Python package index for isolated build dependencies)::

    python -m pip install 'rr-backbones @ git+https://github.com/d-yacenko/RR.git@v1.0.0'

Or, from a local checkout::

    python -m pip install .

Torch Hub also supports a local checkout without package installation::

    import torch
    model = torch.hub.load('/absolute/path/to/RR', 'rr', source='local').eval()
    predictions = model.predict('/path/to/image.jpg')

``predictions`` is a list of dictionaries with ImageNet class indices, labels
and softmax probabilities. These probabilities are not calibrated confidence
estimates. Use ``rr_lite`` for the Lite model. Prediction performs RGB conversion,
short-side bilinear Resize224, CenterCrop224, ImageNet normalization and inference
without gradients. The original image is not modified.

Connection Troubleshooting
--------------------------

``Connection reset by peer`` or ``SSL: UNEXPECTED_EOF_WHILE_READING`` during
download indicates an interrupted network/TLS connection. Check the proxy/VPN
used by the active Python kernel and retry. The wheel route avoids Git and
source-build downloads, but still needs a working HTTPS connection. Do not
disable certificate verification to bypass these errors.

For an offline installation, first download the wheel and desired weight files
from the release on a connected machine. With compatible dependencies already
installed, install the downloaded wheel with::

    python -m pip install --no-index --no-deps /path/to/rr_backbones-1.0.0-py3-none-any.whl

Load a downloaded checkpoint explicitly with
``rr(weights='/path/to/rr-imagenet1k-ed124e13.pth').eval()`` instead of DEFAULT,
which may need to download uncached weights. Release checksums are provided in
``SHA256SUMS``. Restart the notebook kernel if an older RR module was already
imported before installation.

Native API
----------

After installation::

    import torch
    from rr import rr, rr_lite, RRWeights
    from rr.inference import preprocess
    model = rr(weights=RRWeights.DEFAULT).eval()
    x = preprocess('/path/to/image.jpg').unsqueeze(0)
    with torch.inference_mode():
        logits = model(x)
        shallower_logits = model(x, steps=8)
        spatial_hc = model.forward_features(x)
        pre_logits = model.forward_head(spatial_hc, pre_logits=True)

Outputs are logits unless ``predict`` is called. ``steps`` changes unrolling
depth, not stored parameters; accuracy at
another depth is task-dependent. No automatic early-exit policy is implemented.
``forward_features`` returns concatenated H/C spatial states; it is not the
512-dimensional pre-classifier representation returned by ``pre_logits=True``.

``rr(weights=None)`` constructs a randomly initialized model. A local checkpoint
path can be supplied instead of a release descriptor; it must contain a compatible
tensor state_dict and is loaded strictly with ``weights_only=True``. Release
descriptors verify the full SHA256 BEFORE deserialization. Custom local files
have no external checksum guarantee.

For a new task::

    model = rr(weights='DEFAULT', num_classes=10)
    model.train()

The ImageNet weights are loaded first, then both classifier output layers are
reinitialized for ten classes. ``num_classes=0`` removes both output layers.
``reset_classifier`` clears ImageNet label metadata; fine-tuning does not supply
labels or task-specific weights automatically. The auxiliary head remains in
the checkpoint even when it is unused during inference.

Preprocessing profiles
----------------------

The default ``imagenet`` profile matches the source-task evaluation transform:
torchvision bilinear short-side Resize224/CenterCrop224, RGB, mean
``(0.485, 0.456, 0.406)``, std ``(0.229, 0.224, 0.225)``.
The optional ``transfer_demo`` profile matches the fixed reproduction package's
rounded PIL Resize256/CenterCrop224 three-photo demonstration. These profiles
are intentionally distinct. The three photographs are examples, not a benchmark
or a new estimate of ImageNet accuracy. See ``tests/data/ATTRIBUTION.txt``.

Optional timm integration
-------------------------

Install ``pip install '.[timm]'``, then::

    import timm
    import rr.timm
    model = timm.create_model('rr_lite', pretrained=True).eval()

Registration happens on the explicit plugin import. RR is not included in the
upstream timm catalogue. This adapter supports model creation, pretrained
weights, classifier replacement and ``forward_features``/``forward_head``.
It does not implement timm's ``features_only`` multiscale wrapper, arbitrary
input channels or arbitrary pretrained-config overlays. Unsupported options
raise an error instead of being silently ignored.

Tests and provenance
--------------------

Run ``pip install '.[test]'`` and ``pytest``. Tests use real weights for image
inference and verify the stored example logits. Weights are read from local
release staging when present, otherwise downloaded from the pinned release.
The test suite also checks runtime depth, feature extraction, classifier
replacement, preprocessing and checksum verification.

This release contains no medical images, patient data, segmentation weights,
full ImageNet dataset, optimizer state or complete training histories. The
scientific reproduction package remains the source for archived statistics and
experiment-specific protocols. INT8 graphs from earlier development releases
are not advertised as results for these final floating-point checkpoints.

Citation
--------

Please cite the associated paper linked in MODEL_CARD.rst and the software
entry in CITATION.cff when using these models.

License
-------

Code and released model weights are distributed under Apache-2.0.
Example-image credits and their separate licenses are listed in
``tests/data/ATTRIBUTION.txt``. See ``NOTICE`` for implementation provenance.
