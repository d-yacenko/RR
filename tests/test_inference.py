from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torchvision import transforms

from rr import rr, rr_lite
from rr.inference import preprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data"


@pytest.mark.parametrize("factory,key", [(rr, "Dense"), (rr_lite, "Lite")])
def test_real_photos_against_archived_logits(factory, key):
    model = factory(weights="DEFAULT")
    assert not any(m.training for m in model.modules())
    with np.load(DATA / "reference_logits.npz", allow_pickle=False) as reference:
        for index, name in enumerate(reference["sample_ids"]):
            x = preprocess(DATA / str(name), profile="transfer_demo").unsqueeze(0)
            for steps in (12, 8):
                with torch.inference_mode():
                    logits = model(x, steps=steps).numpy()[0]
                np.testing.assert_allclose(logits, reference[f"{key}_T{steps}"][index],
                                           atol=1e-3, rtol=1e-4)
    prediction = model.predict(DATA / "chelsea.png")
    assert len(prediction) == 5 and all(0 <= p["probability"] <= 1 for p in prediction)
    assert all(isinstance(p["label"], str) for p in prediction)


def test_default_transform_matches_source_recipe():
    with Image.open(DATA / "coffee.png") as image:
        expected = transforms.Compose([
            transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225))])(image.convert("RGB"))
        assert torch.equal(preprocess(image), expected)
        assert not torch.equal(preprocess(image, profile="transfer_demo"), expected)


def test_prediction_requires_eval():
    model = rr(stem_channels=8, hidden_channels=16, steps=1)
    with pytest.raises(ValueError, match="eval"):
        model.predict(DATA / "coffee.png")


def test_local_torch_hub_real_weights():
    for name in ("rr", "rr_lite"):
        model = torch.hub.load(str(ROOT), name, source="local", weights="DEFAULT")
        assert len(model.predict(DATA / "chelsea.png", topk=1)) == 1
