import pytest
import torch
from PIL import Image
from pathlib import Path

from rr.inference import preprocess

timm = pytest.importorskip("timm")
import rr.timm


@pytest.mark.parametrize("name", ["rr", "rr_lite"])
def test_registered_pretrained_and_transform(name):
    model = timm.create_model(name, pretrained=True).eval()
    assert model.num_classes == 1000
    cfg = timm.data.resolve_model_data_config(model)
    assert cfg["crop_pct"] == 1. and cfg["interpolation"] == "bilinear"
    image_path = Path(__file__).parent / "data/coffee.png"
    with Image.open(image_path) as image:
        actual = timm.data.create_transform(**cfg, is_training=False)(image.convert("RGB"))
        assert torch.equal(actual, preprocess(image))
    assert model(torch.zeros(1, 3, 32, 32)).shape == (1, 1000)
    model = timm.create_model(name, pretrained=True, num_classes=3).eval()
    assert model.get_classifier().out_features == 3


def test_unsupported_timm_options_are_explicit():
    with pytest.raises(ValueError, match="features_only"):
        timm.create_model("rr", features_only=True)
    with pytest.raises(ValueError, match="RGB"):
        timm.create_model("rr", in_chans=1)
