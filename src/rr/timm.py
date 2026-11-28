"""Opt-in timm registration: import rr.timm before timm.create_model('rr').

This plugin is not an inclusion in the upstream timm model catalogue.
"""

from timm.models import register_model

from .models import rr as _rr, rr_lite as _rr_lite
from .weights import RRWeights, RRLiteWeights

default_cfgs = {"rr": RRWeights.DEFAULT.pretrained_cfg(),
                "rr_lite": RRLiteWeights.DEFAULT.pretrained_cfg()}


def _factory(factory, pretrained, pretrained_cfg, pretrained_cfg_overlay, cache_dir, kwargs):
    if pretrained_cfg is not None or pretrained_cfg_overlay:
        raise ValueError("Custom pretrained_cfg is not supported; use the native RR local-weight loader")
    if kwargs.pop("features_only", False):
        raise ValueError("features_only wrapper is not supported; use model.forward_features(x)")
    if kwargs.pop("in_chans", 3) != 3:
        raise ValueError("RR currently supports RGB input only")
    if kwargs.pop("global_pool", "avg") != "avg":
        raise ValueError("RR supports global_pool='avg' only")
    if "weights" in kwargs:
        raise ValueError("Use pretrained=True with timm, or weights= with the native factory")
    if "drop_rate" in kwargs:
        kwargs["main_dropout"] = kwargs.pop("drop_rate")
    return factory(weights="DEFAULT" if pretrained else None, cache_dir=cache_dir, **kwargs)


@register_model
def rr(pretrained=False, pretrained_cfg=None, pretrained_cfg_overlay=None, cache_dir=None, **kwargs):
    return _factory(_rr, pretrained, pretrained_cfg, pretrained_cfg_overlay, cache_dir, kwargs)


@register_model
def rr_lite(pretrained=False, pretrained_cfg=None, pretrained_cfg_overlay=None, cache_dir=None, **kwargs):
    return _factory(_rr_lite, pretrained, pretrained_cfg, pretrained_cfg_overlay, cache_dir, kwargs)
