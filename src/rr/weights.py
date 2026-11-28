"""Release descriptors, checksum-before-load verification and safe tensor loading."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_state_dict(path, *, expected_sha256=None):
    path = Path(path)
    if expected_sha256 and sha256(path) != expected_sha256:
        raise RuntimeError(f"SHA256 mismatch for {path}; refusing to load weights")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for key in ("ema_model", "model", "state_dict"):
            if isinstance(payload.get(key), dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Checkpoint must contain a nonempty tensor state_dict")
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in payload.items()):
        raise ValueError("state_dict must map string keys to tensors")
    state = {k.removeprefix("module."): v for k, v in payload.items()}
    if len(state) != len(payload):
        raise ValueError("Duplicate state_dict keys after stripping module. prefix")
    return state


@dataclass(frozen=True)
class WeightSpec:
    variant: str
    filename: str
    sha256: str
    top1: float
    top5: float
    selected_epoch: int
    training_epochs: int

    @property
    def url(self):
        return f"https://github.com/d-yacenko/RR/releases/download/v1.0.0/{self.filename}"

    def pretrained_cfg(self):
        return {"architecture": self.variant, "url": self.url, "input_size": (3, 224, 224),
                "interpolation": "bilinear", "crop_pct": 1., "crop_mode": "center",
                "mean": (.485, .456, .406), "std": (.229, .224, .225),
                "num_classes": 1000, "first_conv": "stem.0.conv",
                "classifier": ("main_head.4", "aux_head.4")}

    def transforms(self):
        from .inference import preprocess
        return preprocess

    def get_state_dict(self, *, progress=True, cache_dir=None):
        # Local release staging is excluded from Git. Installed/public users use the URL.
        staged = Path(__file__).resolve().parents[2] / "release_assets" / self.filename
        if staged.is_file():
            return read_state_dict(staged, expected_sha256=self.sha256)
        cache = Path(cache_dir) if cache_dir else Path(torch.hub.get_dir()) / "checkpoints"
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / self.filename
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix=self.filename + ".", suffix=".partial", dir=cache)
            os.close(fd)
            try:
                torch.hub.download_url_to_file(self.url, temporary, progress=progress)
                if sha256(temporary) != self.sha256:
                    raise RuntimeError(f"SHA256 mismatch for download {self.url}")
                os.replace(temporary, target)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return read_state_dict(target, expected_sha256=self.sha256)


class RRWeights:
    IMAGENET1K = WeightSpec(
        "rr", "rr-imagenet1k-ed124e13.pth",
        "ed124e1364403aaae41ff21860a182b4a5137e6705a421185a77c57cfc9ccb3d",
        69.768, 88.964, 111, 120)
    DEFAULT = IMAGENET1K


class RRLiteWeights:
    IMAGENET1K = WeightSpec(
        "rr_lite", "rr-lite-imagenet1k-ce7ba090.pth",
        "ce7ba09077a1f12151265a3cf9327572e029688185204408c53ebe49b62ffad8",
        68.442, 88.284, 295, 300)
    DEFAULT = IMAGENET1K


def load_weights(weights, expected, *, progress=True, cache_dir=None):
    if isinstance(weights, WeightSpec):
        if weights != expected:
            raise ValueError("Weight descriptor belongs to a different model")
        return weights.get_state_dict(progress=progress, cache_dir=cache_dir)
    if isinstance(weights, str) and weights in ("DEFAULT", "IMAGENET1K"):
        return expected.get_state_dict(progress=progress, cache_dir=cache_dir)
    if not isinstance(weights, (str, os.PathLike)):
        raise TypeError("weights must be None, DEFAULT, a weight descriptor or a local path")
    if isinstance(weights, str) and urlparse(weights).scheme in ("http", "https"):
        raise ValueError("Use a verified release descriptor or download to a local path")
    return read_state_dict(weights)
