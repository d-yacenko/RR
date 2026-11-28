"""RR recurrent backbones and checkpoint-compatible inference utilities."""

from .models import RR, RRLite, rr, rr_lite
from .weights import RRWeights, RRLiteWeights

__version__ = "1.0.0"
__all__ = ["RR", "RRLite", "rr", "rr_lite", "RRWeights", "RRLiteWeights"]
