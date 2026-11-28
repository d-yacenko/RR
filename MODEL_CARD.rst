RR and RR-Lite
==============

Model Family
------------

RR uses a convolutional stem and one shared recurrent cell with hidden and
memory streams, followed by a pooled classifier. At the default twelve steps,
the dense feature path has forty convolutional stages. RR-Lite replaces the
cell's three dense convolutions with depthwise-separable convolutions.
Both models support a user-selected number of refinement steps from the same
weights. This release contains classifiers only.

Selected Weights
----------------

Both checkpoints were trained on ImageNet-1K and selected using EMA validation
accuracy. The inference files contain model tensors, not optimizer state.

========== =========== ============ ============== ================ ======== ========
Model      Parameters  GMAC (T=12)  Training epochs Selected EMA     Top-1 %  Top-5 %
========== =========== ============ ============== ================ ======== ========
RR         3,249,298    76.05        120            epoch 111        69.768   88.964
RR-Lite    1,485,010    9.66         300            epoch 295        68.442   88.284
========== =========== ============ ============== ================ ======== ========

Counts include the stored auxiliary classifier. MACs refer to the default
224x224 inference path, not measured latency. Metrics describe separately
trained checkpoints with different training budgets. They are not a controlled
estimate of changing only the cell factorization.

The weights match those in the fixed reproduction package associated with
``A Compact Recurrent Backbone with Shared-Cell Unrolling and Runtime Depth
Control`` (https://openreview.net/forum?id=VdkpM1YKFf). The article's review names
are RR-HRec40 and RR-HRec40-Lite. ``release_assets/MANIFEST.json`` gives original
training-checkpoint and distributed-file checksums. Reserialization in the
research archive changed file bytes, not selected tensors; the RR assets copy
those inference files byte for byte.

Input and Output
----------------

Input is a normalized floating-point RGB batch of shape ``[N, 3, H, W]``.
For the reported source-task evaluation, use short-side bilinear Resize224,
CenterCrop224 and the ImageNet mean/std documented in README.rst.
The raw forward returns 1000 logits in standard ImageNet-1K class order.
``predict`` handles a local image or PIL object and returns top-k labels and
softmax probabilities. The optional transfer demonstration uses a different
Resize256 profile and does not constitute benchmark evaluation.

Use
---

The checkpoints support image classification, downstream feature extraction,
fine-tuning and experiments with shared recurrent computation. They are compact
in stored parameters; repeated refinement is computationally substantial.
Select depth on task-appropriate validation data rather than assuming twelve
steps, or fewer steps, is optimal for every dataset. Changing depth does not
implement an automatic confidence-based exit policy.

Evaluation in this Repository
-----------------------------

Tests exercise the actual selected weights, compare outputs with archived
three-photo references, and check loading, preprocessing, depth control and
head replacement. The photographs have no benchmark ground-truth labels.
This package does not claim to rerun full ImageNet evaluation as part of its
unit tests. Task-specific statistical analyses and experimental protocols
remain in the article and its fixed reproduction package.

Distribution
------------

Code and released weights use Apache-2.0. Example-image
credits and licenses are recorded in ``tests/data/ATTRIBUTION.txt``. No ImageNet
training/validation images or segmentation data are distributed here.
