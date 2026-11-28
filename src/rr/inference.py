"""Image preprocessing and single-image prediction."""

from numbers import Integral
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms


def preprocess(image, *, profile="imagenet"):
    """Return CHW FP32. ImageNet uses short-side Resize224/CenterCrop224.

    ``transfer_demo`` matches the archived three-photo reproducibility example,
    including its rounded bilinear Resize256 implementation.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as original:
            return preprocess(original, profile=profile)
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image or a local image path")
    image = image.convert("RGB")
    if profile == "imagenet":
        return transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])(image)
    if profile != "transfer_demo":
        raise ValueError("profile must be 'imagenet' or 'transfer_demo'")
    width, height = image.size
    size = (round(width * 256 / min(width, height)), round(height * 256 / min(width, height)))
    image = image.resize(size, Image.Resampling.BILINEAR)
    left, top = (size[0] - 224) // 2, (size[1] - 224) // 2
    values = np.array(image.crop((left, top, left + 224, top + 224)), dtype=np.float32)
    values = values.transpose(2, 0, 1) / 255.
    mean = np.array([.485, .456, .406], np.float32)[:, None, None]
    std = np.array([.229, .224, .225], np.float32)[:, None, None]
    return torch.from_numpy(np.ascontiguousarray((values - mean) / std))


@torch.inference_mode()
def predict(model, image, *, topk=5, steps=None, profile="imagenet"):
    if any(module.training for module in model.modules()):
        raise ValueError("Call model.eval() before predict()")
    if not model.num_classes:
        raise ValueError("predict() requires a classifier, not num_classes=0")
    if isinstance(topk, bool) or not isinstance(topk, Integral) or topk < 1:
        raise ValueError("topk must be a positive integer")
    parameter = next(model.parameters())
    image = preprocess(image, profile=profile).unsqueeze(0).to(
        device=parameter.device, dtype=parameter.dtype)
    logits = model(image, steps=steps)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite prediction logits")
    scores, indices = logits.float().softmax(dim=1).topk(min(topk, model.num_classes), dim=1)
    labels = model.class_labels
    return [{"class_id": index, "label": labels[index] if labels else str(index), "probability": score}
            for index, score in zip(indices[0].tolist(), scores[0].tolist())]
