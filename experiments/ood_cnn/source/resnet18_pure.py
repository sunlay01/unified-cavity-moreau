"""Pure-PyTorch official ResNet-18 (`resnet18_sepfc_us`) without torchvision dependency.

Matches `birm_official/model.py` submodule names,
parameter shapes, BatchNorm buffers, and RNG initialization order bit-for-bit, while adding
zero-parameter diagnostic hooks (`encode_with_stages`) for pre-ReLU orthant-cone analysis.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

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
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

    def forward_with_pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(u_pre, out_post)` without in-place mutation of `u_pre`."""
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=False)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        u_pre = out + identity
        out_post = F.relu(u_pre, inplace=False)
        return u_pre, out_post


class ResNetUS(nn.Module):
    def __init__(
        self,
        block,
        layers: list[int],
        num_classes: int = 1,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation=None,
        norm_layer=None,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError(f"Expected 3-element replace_stride_with_dilation, got {replace_stride_with_dilation}")
        self.groups = groups
        self.base_width = width_per_group

        # CIFAR-MNIST stem: 3x3 stride 1 padding 1 + maxpool 3x3 stride 2
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.num_classes = num_classes
        self.class_classifier = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1, dilate: bool = False) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation,
                norm_layer,
            )
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )
        return nn.Sequential(*layers)

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def encode_with_stages(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return pre-ReLU and post-ReLU spatial maps across all stages without mutating tensors."""
        u_stem = self.bn1(self.conv1(x))
        s_stem = self.maxpool(F.relu(u_stem, inplace=False))

        u1, s1 = self.layer1[1].forward_with_pre(self.layer1[0](s_stem))
        u2, s2 = self.layer2[1].forward_with_pre(self.layer2[0](s1))
        u3, s3 = self.layer3[1].forward_with_pre(self.layer3[0](s2))
        u4, s4 = self.layer4[1].forward_with_pre(self.layer4[0](s3))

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        self.fp = x
        return self.class_classifier(x)


def resnet18_sepfc_us(pretrained: bool = False, num_classes: int = 1, **kwargs) -> ResNetUS:
    if pretrained:
        raise ValueError("pretrained=True is disabled in pure offline mode")
    return ResNetUS(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, **kwargs)
