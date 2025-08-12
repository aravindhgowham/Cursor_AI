from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: Optional[int] = None, groups: int = 1, bias: bool = False, activation: str = "swish") -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=groups, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)
        if activation == "relu":
            self.act = nn.ReLU(inplace=True)
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            self.act = nn.SiLU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SqueezeExcitation1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.avg(x)
        w = self.fc(w)
        return x * w


class TemporalAttention1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_pool, max_pool], dim=1)
        attn = self.sigmoid(self.conv(attn))
        return x * attn


class ResidualDSBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int, stride: int = 1, use_se: bool = True, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.depthwise = ConvBNAct1D(channels, channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=channels)
        self.pointwise = ConvBNAct1D(channels, channels, kernel_size=1, stride=1)
        self.use_se = use_se
        self.se = SqueezeExcitation1D(channels) if use_se else nn.Identity()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.se(out)
        out = out + identity
        return out


class HornWaveNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        channel_multipliers: Optional[List[int]] = None,
        kernel_size: int = 7,
        dropout: float = 0.2,
        use_squeeze_excitation: bool = True,
        use_temporal_attention: bool = True,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if channel_multipliers is None:
            channel_multipliers = [1, 2, 4, 8]
        channels_list = [base_channels * m for m in channel_multipliers]

        # Stem
        self.stem = nn.Sequential(
            ConvBNAct1D(in_channels, base_channels, kernel_size=kernel_size, stride=2),
            ConvBNAct1D(base_channels, base_channels, kernel_size=kernel_size, stride=1),
        )

        # Stages with residual depthwise-separable blocks
        stages = []
        in_ch = base_channels
        dilations = [1, 2, 4, 1]
        for stage_index, out_ch in enumerate(channels_list):
            blocks = []
            # Downsample at the start of each stage except the first
            stride = 2 if stage_index > 0 else 1
            blocks.append(ConvBNAct1D(in_ch, out_ch, kernel_size=kernel_size, stride=stride))
            # Residual blocks
            for b in range(2):
                d = dilations[stage_index % len(dilations)]
                blocks.append(ResidualDSBlock1D(out_ch, kernel_size=kernel_size, stride=1, use_se=use_squeeze_excitation, dilation=d))
            if use_temporal_attention:
                blocks.append(TemporalAttention1D(out_ch))
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

        self.head = nn.Sequential(
            nn.Conv1d(in_ch, max(in_ch // 2, 16), kernel_size=1, bias=False),
            nn.BatchNorm1d(max(in_ch // 2, 16)),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(max(in_ch // 2, 16) * 2, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.head(x)
        gap = torch.mean(x, dim=-1)  # (B, C)
        gmp, _ = torch.max(x, dim=-1)  # (B, C)
        x = torch.cat([gap, gmp], dim=1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits