"""Self-contained EEGNet-v4 and ShallowConvNet classifiers for Stage B2.

The implementations accept (batch, channels, times) tensors. Kernel and pooling
lengths are explicit 200-Hz adaptations of the published 250-Hz reference
architectures; no test-set information is used to choose them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Conv2dWithMaxNorm(nn.Conv2d):
    """Conv2d with the per-output-filter max-norm constraint used by EEGNet."""

    def __init__(self, *args, max_norm: float, **kwargs) -> None:
        if max_norm <= 0:
            raise ValueError("max_norm must be positive.")
        super().__init__(*args, **kwargs)
        self.max_norm = float(max_norm)

    def enforce_constraint(self) -> None:
        """Project each output filter onto the max-norm ball."""
        with torch.no_grad():
            norm = self.weight.norm(p=2, dim=(1, 2, 3), keepdim=True)
            scale = (norm / self.max_norm).clamp(min=1.0)
            self.weight.div_(scale)

    def forward(self, x: Tensor) -> Tensor:
        self.enforce_constraint()
        return super().forward(x)


@dataclass(frozen=True)
class EEGNetConfig:
    n_channels: int = 64
    n_times: int = 800
    n_classes: int = 2
    temporal_filters: int = 8
    depth: int = 2
    separable_filters: int = 16
    temporal_kernel: int = 51
    separable_kernel: int = 13
    pool_1: int = 4
    pool_2: int = 8
    dropout: float = 0.5
    max_norm: float = 1.0

    def __post_init__(self) -> None:
        positive = (
            self.n_channels,
            self.n_times,
            self.n_classes,
            self.temporal_filters,
            self.depth,
            self.separable_filters,
            self.temporal_kernel,
            self.separable_kernel,
            self.pool_1,
            self.pool_2,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("EEGNet dimensions and kernel/pool lengths must be positive.")
        if self.separable_filters != self.temporal_filters * self.depth:
            raise ValueError("This EEGNet configuration requires F2 = F1 * D.")
        if not 0 <= self.dropout < 1 or self.max_norm <= 0:
            raise ValueError("Invalid EEGNet dropout or max-norm constraint.")


class EEGNet(nn.Module):
    """EEGNet-v4 with temporal, depthwise-spatial, and separable convolutions."""

    def __init__(self, cfg: EEGNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.temporal = Conv2dWithMaxNorm(
            1,
            cfg.temporal_filters,
            (1, cfg.temporal_kernel),
            padding="same",
            bias=False,
            max_norm=cfg.max_norm,
        )
        self.temporal_bn = nn.BatchNorm2d(cfg.temporal_filters)
        self.spatial = Conv2dWithMaxNorm(
            cfg.temporal_filters,
            cfg.temporal_filters * cfg.depth,
            (cfg.n_channels, 1),
            groups=cfg.temporal_filters,
            bias=False,
            max_norm=cfg.max_norm,
        )
        self.spatial_bn = nn.BatchNorm2d(cfg.temporal_filters * cfg.depth)
        self.pool_1 = nn.AvgPool2d((1, cfg.pool_1))
        self.dropout = nn.Dropout(cfg.dropout)
        self.separable_depthwise = nn.Conv2d(
            cfg.separable_filters,
            cfg.separable_filters,
            (1, cfg.separable_kernel),
            padding="same",
            groups=cfg.separable_filters,
            bias=False,
        )
        self.separable_pointwise = nn.Conv2d(
            cfg.separable_filters, cfg.separable_filters, (1, 1), bias=False
        )
        self.separable_bn = nn.BatchNorm2d(cfg.separable_filters)
        self.pool_2 = nn.AvgPool2d((1, cfg.pool_2))
        n_times_out = cfg.n_times // cfg.pool_1 // cfg.pool_2
        if n_times_out <= 0:
            raise ValueError("EEGNet pooling removes the complete temporal axis.")
        self.head = nn.Linear(cfg.separable_filters * n_times_out, cfg.n_classes)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.cfg.n_channels, self.cfg.n_times):
            raise ValueError(
                f"Expected (B, {self.cfg.n_channels}, {self.cfg.n_times}), got {tuple(x.shape)}."
            )
        batch, channels, times = x.shape
        self.temporal.enforce_constraint()
        x = F.conv1d(
            x.reshape(batch * channels, 1, times),
            self.temporal.weight.squeeze(1),
            padding="same",
        )
        x = x.reshape(batch, channels, self.cfg.temporal_filters, -1).permute(0, 2, 1, 3)
        x = self.temporal_bn(x.contiguous())
        self.spatial.enforce_constraint()
        spatial_weight = self.spatial.weight.reshape(
            self.cfg.temporal_filters, self.cfg.depth, channels
        )
        x = torch.einsum("bfct,fdc->bfdt", x, spatial_weight)
        x = x.reshape(batch, self.cfg.separable_filters, 1, -1)
        x = self.spatial_bn(x.contiguous())
        x = self.dropout(self.pool_1(F.elu(x)))
        x = self.separable_pointwise(self.separable_depthwise(x))
        x = self.separable_bn(x.contiguous())
        x = self.dropout(self.pool_2(F.elu(x)))
        return self.head(x.flatten(start_dim=1))

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


@dataclass(frozen=True)
class ShallowConvNetConfig:
    n_channels: int = 64
    n_times: int = 800
    n_classes: int = 2
    temporal_filters: int = 40
    spatial_filters: int = 40
    temporal_kernel: int = 20
    pool_length: int = 60
    pool_stride: int = 12
    dropout: float = 0.5
    max_norm: float = 2.0
    log_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        positive = (
            self.n_channels,
            self.n_times,
            self.n_classes,
            self.temporal_filters,
            self.spatial_filters,
            self.temporal_kernel,
            self.pool_length,
            self.pool_stride,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("ShallowConvNet dimensions and kernel/pool lengths must be positive.")
        if not 0 <= self.dropout < 1 or self.max_norm <= 0 or self.log_epsilon <= 0:
            raise ValueError("Invalid ShallowConvNet dropout, constraint, or log epsilon.")


class ShallowConvNet(nn.Module):
    """Shallow ConvNet with square, average pooling, and safe log activation."""

    def __init__(self, cfg: ShallowConvNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.temporal = Conv2dWithMaxNorm(
            1, cfg.temporal_filters, (1, cfg.temporal_kernel), max_norm=cfg.max_norm
        )
        self.spatial = Conv2dWithMaxNorm(
            cfg.temporal_filters,
            cfg.spatial_filters,
            (cfg.n_channels, 1),
            bias=False,
            max_norm=cfg.max_norm,
        )
        self.bn = nn.BatchNorm2d(cfg.spatial_filters)
        self.pool = nn.AvgPool2d((1, cfg.pool_length), stride=(1, cfg.pool_stride))
        self.dropout = nn.Dropout(cfg.dropout)
        n_times_conv = cfg.n_times - cfg.temporal_kernel + 1
        n_times_out = (n_times_conv - cfg.pool_length) // cfg.pool_stride + 1
        if n_times_out <= 0:
            raise ValueError("ShallowConvNet pooling removes the complete temporal axis.")
        self.head = nn.Linear(cfg.spatial_filters * n_times_out, cfg.n_classes)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.cfg.n_channels, self.cfg.n_times):
            raise ValueError(
                f"Expected (B, {self.cfg.n_channels}, {self.cfg.n_times}), got {tuple(x.shape)}."
            )
        batch, channels, times = x.shape
        self.temporal.enforce_constraint()
        x = F.conv1d(
            x.reshape(batch * channels, 1, times),
            self.temporal.weight.squeeze(1),
            bias=self.temporal.bias,
        )
        x = x.reshape(batch, channels, self.cfg.temporal_filters, -1).permute(0, 2, 1, 3)
        self.spatial.enforce_constraint()
        times = x.shape[-1]
        x = x.permute(0, 3, 1, 2).reshape(batch * times, -1)
        spatial_weight = (
            self.spatial.weight.reshape(self.cfg.spatial_filters, -1).transpose(0, 1).contiguous()
        )
        x = x.matmul(spatial_weight)
        x = (
            x.reshape(batch, times, self.cfg.spatial_filters)
            .permute(0, 2, 1)
            .unsqueeze(2)
            .contiguous()
        )
        x = self.bn(x)
        x = self.pool(x.square())
        x = torch.log(x.clamp(min=self.cfg.log_epsilon))
        x = self.dropout(x)
        return self.head(x.flatten(start_dim=1))

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
