"""Torch Hub entrypoints for RR and RR-Lite.

Public example:
    model = torch.hub.load('d-yacenko/RR:v1.0.0', 'rr', weights='DEFAULT').eval()
    predictions = model.predict('image.jpg')
"""

from pathlib import Path
import sys

dependencies = ["torch", "torchvision", "PIL", "numpy"]
_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rr import rr as _rr, rr_lite as _rr_lite


def rr(weights="DEFAULT", **kwargs):
    """RR dense classifier. DEFAULT loads ImageNet-1K weights; None is random init."""
    return _rr(weights=weights, **kwargs)


def rr_lite(weights="DEFAULT", **kwargs):
    """RR-Lite classifier with completed-training ImageNet-1K weights."""
    return _rr_lite(weights=weights, **kwargs)
