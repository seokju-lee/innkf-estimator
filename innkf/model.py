"""Neural compensator of the InNKF: the SE_2(3) group generation network (SEGGN).

The temporal convolutional network follows locuslab/TCN (MIT) and TLIO (BSD).
"""
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

INPUT_DIM = 67  # proprioception (54), contacts (4), InEKF state (9)


class TemporalBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size,
                                           padding=self.padding, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size,
                                           padding=self.padding, dilation=dilation))
        self.downsample = (nn.Conv1d(in_channels, out_channels, 1)
                           if in_channels != out_channels else None)
        self.dropout = nn.Dropout(dropout)
        for layer in (self.conv1, self.conv2, self.downsample):
            if layer is not None:
                layer.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = x
        for conv in (self.conv1, self.conv2):
            out = conv(out)[:, :, :-self.padding]  # drop the non-causal tail
            out = self.dropout(torch.relu(out))
        residual = x if self.downsample is None else self.downsample(x)
        return torch.relu(out + residual)


class TCN(nn.Module):
    """Maps a window (batch, channels, time) to one vector for the last time step."""

    def __init__(self, input_dim, output_dim, channels, kernel_size=2, dropout=0.5):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        widths = [input_dim] + list(channels)
        self.blocks = nn.Sequential(*[
            TemporalBlock(widths[i], widths[i + 1], kernel_size, 2 ** i, dropout)
            for i in range(len(channels))
        ])
        self.linear = nn.Linear(widths[-1], output_dim)
        self.linear.weight.data.normal_(0, 0.01)

    def forward(self, x):
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        return self.linear(self.blocks(x)[:, :, -1])


def se23_hat(xi):
    """se_2(3) coefficients (..., 9) = [rotation, velocity, position] -> (..., 5, 5)."""
    out = xi.new_zeros(*xi.shape[:-1], 5, 5)
    out[..., 2, 1], out[..., 1, 2] = xi[..., 0], -xi[..., 0]
    out[..., 0, 2], out[..., 2, 0] = xi[..., 1], -xi[..., 1]
    out[..., 1, 0], out[..., 0, 1] = xi[..., 2], -xi[..., 2]
    out[..., :3, 3] = xi[..., 3:6]
    out[..., :3, 4] = xi[..., 6:9]
    return out


class SEGGN(nn.Module):
    """Predicts the right-invariant InEKF error as an element of SE_2(3).

    1. The TCN outputs nine coefficients.
    2. The coefficients weight the generators of the Lie algebra se_2(3).
    3. The matrix exponential maps the result onto the group.
    """

    def __init__(self, input_dim=INPUT_DIM, channels=(128, 128, 128, 256, 256), dropout=0.5):
        super().__init__()
        self.tcn = TCN(input_dim, 9, channels, dropout=dropout)

    def forward(self, x):
        """x: (batch, input_dim, window) -> (batch, 5, 5)."""
        return torch.matrix_exp(se23_hat(self.tcn(x)))


def se23_inverse(X):
    """Inverse of SE_2(3) matrices (..., 5, 5)."""
    inverse = torch.zeros_like(X)
    Rt = X[..., :3, :3].transpose(-1, -2)
    inverse[..., :3, :3] = Rt
    inverse[..., :3, 3:] = -Rt @ X[..., :3, 3:]
    inverse[..., 3, 3] = 1.0
    inverse[..., 4, 4] = 1.0
    return inverse
