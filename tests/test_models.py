import pytest
import torch

from rr import rr, rr_lite, RRWeights, RRLiteWeights


@pytest.mark.parametrize("factory,expected", [(rr, 3249298), (rr_lite, 1485010)])
def test_parameter_count(factory, expected):
    assert sum(p.numel() for p in factory().parameters()) == expected


@pytest.mark.parametrize("factory", [rr, rr_lite])
def test_shapes_aux_features_depth_and_backward(factory):
    model = factory(num_classes=7, stem_channels=8, hidden_channels=16, steps=3, aux_steps=2)
    x = torch.randn(2, 3, 32, 32)
    main, auxiliary = model(x, return_aux=True)
    assert main.shape == (2, 7) and len(auxiliary) == 1
    (main.sum() + auxiliary[0].sum()).backward()
    assert model.cell.hidden_scale.grad is not None
    assert model.cell.delta_scale.grad is not None
    model.eval()
    with torch.inference_mode():
        assert torch.equal(model(x), model.forward_head(model.forward_features(x)))
        assert model.forward_features(x).shape == (2, 32, 8, 8)
        assert model.forward_head(model.forward_features(x), pre_logits=True).shape == (2, 512)
        assert model(x, steps=1).shape == (2, 7)
    assert model.steps == 3


@pytest.mark.parametrize("aux_steps", [0, 1, 3])
def test_aux_disabled_or_clipped(aux_steps):
    model = rr(num_classes=2, stem_channels=8, hidden_channels=16, steps=2, aux_steps=aux_steps)
    main, aux = model(torch.randn(2, 3, 32, 32), return_aux=True)
    assert main.shape == (2, 2)
    assert len(aux) == max(0, min(aux_steps, 2) - 1)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_steps(value):
    with pytest.raises(ValueError):
        rr(steps=value)


def test_classifier_reset_preserves_dtype_device_and_mode():
    model = rr(stem_channels=8, hidden_channels=16, steps=1).double().eval()
    model.reset_classifier(5)
    assert model.get_classifier().weight.dtype == torch.float64
    assert not model.get_classifier().training
    assert model(torch.randn(2, 3, 32, 32, dtype=torch.float64)).shape == (2, 5)
    model.reset_classifier(0)
    assert model(torch.randn(2, 3, 32, 32, dtype=torch.float64)).shape == (2, 512)


def test_wrong_descriptor_and_architecture_rejected():
    with pytest.raises(ValueError):
        rr(weights=RRLiteWeights.DEFAULT)
    with pytest.raises(ValueError):
        rr(weights=RRWeights.DEFAULT, forget_bias=2.)
    with pytest.raises(ValueError):
        rr(weights="DEFAULT", num_classes=True)


@pytest.mark.parametrize("factory", [rr, rr_lite])
def test_pretrained_head_replacement(factory):
    model = factory(weights="DEFAULT", num_classes=5)
    assert not model.training and model.num_classes == 5
    assert model.class_labels is None
    assert model(torch.zeros(1, 3, 32, 32)).shape == (1, 5)
