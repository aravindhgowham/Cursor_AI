from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avg_pool(x)
        scale = self.fc(scale)
        return x * scale


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class ResidualDSBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 9,
        dropout_p: float = 0.1,
        se_reduction: int = 8,
        expansion: int = 4,
    ):
        super().__init__()
        hidden = max(out_channels, in_channels) * expansion

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.act1 = nn.SiLU(inplace=True)
        self.pw1 = nn.Conv1d(in_channels, hidden, kernel_size=1, bias=False)

        self.bn2 = nn.BatchNorm1d(hidden)
        self.act2 = nn.SiLU(inplace=True)
        self.dw = DepthwiseSeparableConv1d(
            hidden, hidden, kernel_size=kernel_size, stride=stride, bias=False
        )

        self.se = SqueezeExcite1D(hidden, reduction=se_reduction)

        self.bn3 = nn.BatchNorm1d(hidden)
        self.act3 = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv1d(hidden, out_channels, kernel_size=1, bias=False)

        self.dropout = nn.Dropout(p=dropout_p) if dropout_p and dropout_p > 0 else nn.Identity()

        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            if (stride != 1 or in_channels != out_channels)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.bn1(x)
        out = self.act1(out)
        out = self.pw1(out)

        out = self.bn2(out)
        out = self.act2(out)
        out = self.dw(out)

        out = self.se(out)

        out = self.bn3(out)
        out = self.act3(out)
        out = self.pw2(out)

        out = self.dropout(out)

        out = out + identity
        return out


class HornCNN1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,  # single logit for binary
        base_channels: int = 32,
        stages: Tuple[int, int, int, int] = (2, 2, 3, 3),
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=11, stride=4, padding=5, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.SiLU(inplace=True),
        )

        channels = base_channels
        stage_channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]

        blocks: List[nn.Module] = []
        for stage_index, num_blocks in enumerate(stages):
            out_channels = stage_channels[stage_index]
            for block_index in range(num_blocks):
                stride = 2 if block_index == 0 and stage_index > 0 else 1
                blocks.append(
                    ResidualDSBlock(
                        in_channels=channels,
                        out_channels=out_channels,
                        stride=stride,
                        kernel_size=9,
                        dropout_p=dropout_p,
                        se_reduction=8,
                        expansion=2,
                    )
                )
                channels = out_channels
        self.backbone = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(64, channels // 4)),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(max(64, channels // 4), num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.backbone(x)
        x = self.head(x)
        return x