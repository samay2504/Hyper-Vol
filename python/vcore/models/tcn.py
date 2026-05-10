from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

__all__ = ["CausalConv1d", "TemporalBlock", "VolatilityTCN", "TCNShape"]


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int, dilation: int) -> None:
        super().__init__()
        if kernel_size < 2:
            raise ValueError("kernel_size must be at least 2")
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        padded = nn.functional.pad(inputs, (self.left_padding, 0))
        return self.conv(padded)


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.norm2 = nn.GroupNorm(1, out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.residual(inputs)
        outputs = self.conv1(inputs)
        outputs = self.activation(self.norm1(outputs))
        outputs = self.dropout(outputs)
        outputs = self.conv2(outputs)
        outputs = self.activation(self.norm2(outputs))
        outputs = self.dropout(outputs)
        return self.activation(outputs + residual)


@dataclass(slots=True, frozen=True)
class TCNShape:
    sequence_length: int
    input_dim: int


class VolatilityTCN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        *,
        hidden_channels: int = 64,
        num_levels: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if num_levels <= 0:
            raise ValueError("num_levels must be positive")
        self.shape = TCNShape(sequence_length=0, input_dim=input_dim)
        blocks: list[nn.Module] = []
        in_channels = input_dim
        for level in range(num_levels):
            dilation = 2**level
            blocks.append(
                TemporalBlock(
                    in_channels,
                    hidden_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_channels = hidden_channels
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
            nn.Softplus(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError("inputs must be [batch, sequence, features]")
        outputs = inputs.transpose(1, 2)
        for block in self.blocks:
            outputs = block(outputs)
        last_step = outputs[:, :, -1]
        forecast = self.head(last_step)
        return forecast.squeeze(-1)
