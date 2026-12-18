"""Pure-PyTorch official ResNet-50 (`resnet50_sepfc_us`, Bottleneck [3, 4, 6, 3]) for CIFAR-MNIST.

Exact Bottleneck counterpart to `resnet18_pure.py`: identical CIFAR-MNIST stem (`3x3 stride-1 + maxpool`),
identical spatial grid progression (`32x16 -> 16x8 -> 8x4 -> 4x2`), `expansion = 4` (`256 -> 512 -> 1024 -> 2048`),
and zero-parameter pre-ReLU orthant-cone diagnostic hooks (`encode_with_stages`).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from resnet18_pure import ResNetUS, conv1x1, conv3x3


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer=None,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

    def forward_with_pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(u_pre, out_post)` at the residual merge ReLU without in-place mutation."""
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=False)

        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out, inplace=False)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        u_pre = out + identity
        out_post = F.relu(u_pre, inplace=False)
        return u_pre, out_post


class ResNet50US(ResNetUS):
    def encode_with_stages(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return pre-ReLU and post-ReLU spatial maps across all 4 stages for arbitrary stage block counts."""
        u_stem = self.bn1(self.conv1(x))
        s_stem = self.maxpool(F.relu(u_stem, inplace=False))

        u1, s1 = self.layer1[-1].forward_with_pre(self.layer1[:-1](s_stem))
        u2, s2 = self.layer2[-1].forward_with_pre(self.layer2[:-1](s1))
        u3, s3 = self.layer3[-1].forward_with_pre(self.layer3[:-1](s2))
        u4, s4 = self.layer4[-1].forward_with_pre(self.layer4[:-1](s3))

        h = torch.flatten(self.avgpool(s4), 1)
        return {
            "u_stem": u_stem,
            "s_stem": s_stem,
            "u1": u1,
            "s1": s1,
            "u2": u2,
            "s2": s2,
            "u3": u3,
            "s3": s3,
            "u4": u4,
            "s4": s4,
            "h": h,
        }


def resnet50_sepfc_us(pretrained: bool = False, num_classes: int = 1, **kwargs) -> ResNet50US:
    if pretrained:
        raise ValueError("pretrained=True is disabled in pure offline mode")
    return ResNet50US(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, **kwargs)
