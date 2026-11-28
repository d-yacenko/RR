"""RR classifiers. Parameter names retain compatibility with the research weights."""

from __future__ import annotations

from numbers import Integral

import torch
from torch import nn


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def choose_groups(channels: int) -> int:
    return next(g for g in range(min(32, channels), 0, -1) if channels % g == 0)


class ConvGNAct(nn.Module):
    def __init__(self, in_channels, out_channels, *, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=kernel_size // 2, bias=False)
        self.norm = nn.GroupNorm(choose_groups(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DSConv(nn.Module):
    def __init__(self, in_channels, out_channels, *, kernel_size=3):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size,
                            padding=kernel_size // 2, groups=in_channels, bias=False)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pw(self.dw(x))


class RRCell(nn.Module):
    def __init__(self, channels, *, lite=False, kernel_size=3, forget_bias=1.,
                 hidden_scale_init=-1.75, delta_scale_init=-2.75):
        super().__init__()
        groups = choose_groups(channels)
        self.forget_bias = float(forget_bias)

        def conv(in_channels, out_channels):
            if lite:
                return DSConv(in_channels, out_channels, kernel_size=kernel_size)
            return nn.Conv2d(in_channels, out_channels, kernel_size,
                             padding=kernel_size // 2, bias=False)

        self.gate_norm = nn.GroupNorm(groups, channels)
        self.gate_act = nn.SiLU(inplace=True)
        self.gate_conv = conv(channels, channels * 4)
        self.c_norm = nn.GroupNorm(groups, channels)
        self.delta = nn.Sequential(
            nn.GroupNorm(groups, channels), nn.SiLU(inplace=True), conv(channels, channels),
            nn.GroupNorm(groups, channels), nn.SiLU(inplace=True), conv(channels, channels),
        )
        self.hidden_scale = nn.Parameter(torch.tensor(float(hidden_scale_init)))
        self.delta_scale = nn.Parameter(torch.tensor(float(delta_scale_init)))

    def forward(self, h_prev, c_prev):
        gates = self.gate_conv(self.gate_act(self.gate_norm(h_prev)))
        i_raw, f_raw, o_raw, g_raw = gates.chunk(4, dim=1)
        i = torch.sigmoid(i_raw)
        f = torch.sigmoid(f_raw + self.forget_bias)
        o = torch.sigmoid(o_raw)
        g = torch.tanh(g_raw)
        c = f * c_prev + i * g
        hidden = o * torch.tanh(self.c_norm(c))
        delta = self.delta(hidden)
        h = h_prev + torch.sigmoid(self.hidden_scale) * hidden + torch.sigmoid(self.delta_scale) * delta
        return h, c


class RR(nn.Module):
    """Dense shared-cell classifier; ``forward`` returns unnormalized logits.

    ``steps`` can also be supplied per call without changing persistent state.
    ``return_aux=True`` returns the main logits and the late auxiliary logits.
    """

    _lite = False

    def __init__(self, *, num_classes=1000, stem_channels=64, hidden_channels=192,
                 steps=12, kernel_size=3, forget_bias=1., aux_steps=3,
                 aux_hidden_dim=256, main_dropout=.25, aux_dropout=.15,
                 hidden_scale_init=-1.75, delta_scale_init=-2.75, readout_mode="hc"):
        super().__init__()
        if readout_mode != "hc":
            raise ValueError("RR supports readout_mode='hc' only")
        for name, value in (("stem_channels", stem_channels), ("hidden_channels", hidden_channels),
                            ("aux_hidden_dim", aux_hidden_dim), ("kernel_size", kernel_size)):
            _positive_int(value, name)
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        if isinstance(num_classes, bool) or not isinstance(num_classes, Integral) or num_classes < 0:
            raise ValueError("num_classes must be a nonnegative integer")
        if isinstance(aux_steps, bool) or not isinstance(aux_steps, Integral) or aux_steps < 0:
            raise ValueError("aux_steps must be a nonnegative integer")
        self.steps = _positive_int(steps, "steps")
        self.hidden_channels = int(hidden_channels)
        self.aux_steps = min(int(aux_steps), self.steps)
        self.readout_mode = readout_mode
        self.num_classes = int(num_classes)
        self.class_labels = None
        self.num_features = 512
        self.stem = nn.Sequential(
            ConvGNAct(3, stem_channels, kernel_size=5, stride=2),
            ConvGNAct(stem_channels, stem_channels, kernel_size=3),
            nn.MaxPool2d(3, stride=2, padding=1),
            ConvGNAct(stem_channels, stem_channels, kernel_size=3),
        )
        self.h_seed = nn.Sequential(
            nn.Conv2d(stem_channels, hidden_channels, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.GroupNorm(choose_groups(hidden_channels), hidden_channels), nn.SiLU(inplace=True),
        )
        self.cell = RRCell(hidden_channels, lite=self._lite, kernel_size=kernel_size,
                           forget_bias=forget_bias, hidden_scale_init=hidden_scale_init,
                           delta_scale_init=delta_scale_init)
        self.main_head = nn.Sequential(
            nn.LayerNorm(hidden_channels * 2), nn.Linear(hidden_channels * 2, 512),
            nn.GELU(), nn.Dropout(main_dropout),
            nn.Linear(512, num_classes) if num_classes else nn.Identity(),
        )
        self.aux_head = nn.Sequential(
            nn.LayerNorm(hidden_channels * 2), nn.Linear(hidden_channels * 2, aux_hidden_dim),
            nn.GELU(), nn.Dropout(aux_dropout),
            nn.Linear(aux_hidden_dim, num_classes) if num_classes else nn.Identity(),
        )
        self.pretrained_cfg = {}
        self.default_cfg = self.pretrained_cfg

    @staticmethod
    def _pool_states(h, c):
        return torch.cat([h.mean(dim=(-2, -1)), c.mean(dim=(-2, -1))], dim=1)

    def _unroll(self, x, steps, collect_aux=False):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected an RGB batch with shape [B, 3, H, W]")
        steps = _positive_int(self.steps if steps is None else steps, "steps")
        h = self.h_seed(self.stem(x))
        c = torch.zeros_like(h)
        late = []
        for index in range(steps):
            h, c = self.cell(h, c)
            if collect_aux and index >= steps - min(self.aux_steps, steps) and index < steps - 1:
                late.append(self._pool_states(h, c))
        return h, c, late

    def forward_features(self, x, *, steps=None):
        """Return the concatenated spatial H/C states, shape [B, 2C, H/4, W/4]."""
        h, c, _ = self._unroll(x, steps)
        return torch.cat([h, c], dim=1)

    def forward_head(self, features, pre_logits=False):
        if features.ndim != 4 or features.shape[1] != self.hidden_channels * 2:
            raise ValueError("Expected concatenated spatial H/C features")
        h, c = features.chunk(2, dim=1)
        pooled = self._pool_states(h, c)
        if pre_logits:
            for layer in list(self.main_head.children())[:-1]:
                pooled = layer(pooled)
            return pooled
        return self.main_head(pooled)

    def forward(self, x, *, steps=None, return_aux=False):
        h, c, late = self._unroll(x, steps, collect_aux=return_aux)
        logits = self.main_head(self._pool_states(h, c))
        return (logits, [self.aux_head(value) for value in late]) if return_aux else logits

    def get_classifier(self):
        return self.main_head[-1]

    def reset_classifier(self, num_classes, global_pool="avg"):
        if global_pool != "avg":
            raise ValueError("Only global_pool='avg' is supported")
        if isinstance(num_classes, bool) or not isinstance(num_classes, Integral) or num_classes < 0:
            raise ValueError("num_classes must be a nonnegative integer")
        for head in (self.main_head, self.aux_head):
            old = head[-1]
            reference = head[1].weight
            new = nn.Linear(head[1].out_features, num_classes,
                            device=reference.device, dtype=reference.dtype) if num_classes else nn.Identity()
            new.train(old.training)
            head[-1] = new
        self.num_classes = int(num_classes)
        self.class_labels = None

    def predict(self, image, *, topk=5, steps=None, profile="imagenet"):
        """Predict one PIL image or local image path; return labels and probabilities."""
        from .inference import predict
        return predict(self, image, topk=topk, steps=steps, profile=profile)


class RRLite(RR):
    """RR-Lite: depthwise-separable convolutions in the shared recurrent cell."""

    _lite = True


def _create(model_type, weights_type, weights, progress, cache_dir, **kwargs):
    from .weights import load_weights
    descriptor = weights_type.IMAGENET1K
    # Pretrained tensors describe a specific architecture, not every constructor variant.
    if weights is not None:
        defaults = {"stem_channels": 64, "hidden_channels": 192, "kernel_size": 3,
                    "forget_bias": 1., "aux_hidden_dim": 256, "readout_mode": "hc"}
        for key, expected in defaults.items():
            if key in kwargs and kwargs[key] != expected:
                raise ValueError(f"Pretrained weights require {key}={expected!r}")
    target_classes = kwargs.pop("num_classes", 1000)
    if isinstance(target_classes, bool) or not isinstance(target_classes, Integral) or target_classes < 0:
        raise ValueError("num_classes must be a nonnegative integer")
    model = model_type(num_classes=1000 if weights is not None else target_classes, **kwargs)
    if weights is not None:
        state = load_weights(weights, descriptor, progress=progress, cache_dir=cache_dir)
        model.load_state_dict(state, strict=True)
        if target_classes != 1000:
            model.reset_classifier(target_classes)
        elif weights is descriptor or (isinstance(weights, str) and weights in ("DEFAULT", "IMAGENET1K")):
            from torchvision.models import ResNet18_Weights
            model.class_labels = tuple(ResNet18_Weights.IMAGENET1K_V1.meta["categories"])
        model.eval()
    model.pretrained_cfg = descriptor.pretrained_cfg()
    model.default_cfg = model.pretrained_cfg
    return model


def rr(*, weights=None, progress=True, cache_dir=None, **kwargs):
    """Build RR; ``weights='DEFAULT'`` loads the selected ImageNet-1K EMA weights."""
    from .weights import RRWeights
    return _create(RR, RRWeights, weights, progress, cache_dir, **kwargs)


def rr_lite(*, weights=None, progress=True, cache_dir=None, **kwargs):
    """Build RR-Lite; DEFAULT is the completed-training checkpoint, epoch 295."""
    from .weights import RRLiteWeights
    return _create(RRLite, RRLiteWeights, weights, progress, cache_dir, **kwargs)
