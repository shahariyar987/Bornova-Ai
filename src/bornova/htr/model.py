"""Stage 1 models: CNN backbone + sequence model + CTC head.

The CRNN baseline and the CNN+Transformer model share the backbone and the
CTC head, so experiment E1 changes only the sequence model:

    sequence: bilstm       -> CRNN baseline
    sequence: transformer  -> CNN + Transformer encoder

Output: log-probabilities shaped (T, B, num_classes), as torch.nn.CTCLoss wants.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _conv(cin: int, cout: int, pool=None) -> nn.Sequential:
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


class SmallCNN(nn.Module):
    """Light VGG-style backbone, no download needed. Width shrinks 4x."""

    out_channels = 256

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _conv(1, 32, (2, 2)),
            _conv(32, 64, (2, 2)),
            _conv(64, 128),
            _conv(128, 128, (2, 1)),
            _conv(128, 256),
            _conv(256, 256, (2, 1)),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        return self.net(x)


class ResNet18Backbone(nn.Module):
    """ImageNet-pretrained ResNet-18 adapted to 1-channel line images.

    The last two stages downsample height only, so the width (= time axis)
    shrinks 8x instead of 32x. Needs internet the first time to download weights.
    """

    out_channels = 512

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        rgb_w = m.conv1.weight.data
        m.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        m.conv1.weight.data = rgb_w.mean(dim=1, keepdim=True)
        for stage in (m.layer3, m.layer4):
            stage[0].conv1.stride = (2, 1)
            stage[0].downsample[0].stride = (2, 1)
        self.body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)

    def forward(self, x):
        return self.body(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(pos * div)
        pe[:, 0, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):  # x: (T, B, d)
        return x + self.pe[: x.size(0)]


class HTRModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "small",
        sequence: str = "bilstm",
        hidden: int = 256,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
        pretrained: bool = True,
    ):
        super().__init__()
        if backbone == "small":
            self.backbone = SmallCNN()
        elif backbone == "resnet18":
            self.backbone = ResNet18Backbone(pretrained)
        else:
            raise ValueError(f"unknown backbone {backbone!r}")
        self.proj = nn.Linear(self.backbone.out_channels, hidden)
        self.sequence = sequence
        if sequence == "bilstm":
            self.seq = nn.LSTM(hidden, hidden, num_layers=layers, bidirectional=True,
                               dropout=dropout if layers > 1 else 0.0)
            out_dim = 2 * hidden
        elif sequence == "transformer":
            self.pos = PositionalEncoding(hidden)
            layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=4 * hidden, dropout=dropout)
            self.seq = nn.TransformerEncoder(layer, num_layers=layers)
            out_dim = hidden
        else:
            raise ValueError(f"unknown sequence model {sequence!r}")
        self.head = nn.Linear(out_dim, num_classes)

    def forward(self, x):  # x: (B, 1, H, W)
        f = self.backbone(x)  # (B, C, h, T)
        f = f.mean(dim=2).permute(2, 0, 1)  # (T, B, C)
        f = self.proj(f)
        if self.sequence == "bilstm":
            f, _ = self.seq(f)
        else:
            f = self.seq(self.pos(f))
        return self.head(f).log_softmax(dim=-1)  # (T, B, K)
