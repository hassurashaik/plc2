# highband_module.py
"""
High-Band Module (Figure 2c)

Purpose:
- Refine decoder features for high-frequency reconstruction
- Emphasize temporal continuity using GRU

Input :
    real : (B, C, T)
    imag : (B, C, T)
Output:
    (B, C, T)
"""

import torch
import torch.nn as nn


class HighBandModule(nn.Module):
    def __init__(self, channels, hidden_gru=128):
        super().__init__()

        # Input is real + imag → 2C
        self.conv_in = nn.Conv1d(channels * 2, hidden_gru, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(hidden_gru)
        self.act = nn.ELU()

        # Temporal modeling
        self.gru = nn.GRU(
            input_size=hidden_gru,
            hidden_size=hidden_gru,
            batch_first=True
        )

        # Back to original channel size
        self.conv_out = nn.Conv1d(hidden_gru, channels, kernel_size=1)

        # Init
        nn.init.kaiming_normal_(self.conv_in.weight)
        nn.init.zeros_(self.conv_in.bias)
        nn.init.kaiming_normal_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, real, imag):
        """
        real: (B, C, T)
        imag: (B, C, T)
        """

        # Concatenate real & imag
        x = torch.cat([real, imag], dim=1)  # (B, 2C, T)

        # Feature extraction
        x = self.conv_in(x)
        x = self.bn(x)
        x = self.act(x)

        # GRU expects (B, T, C)
        x = x.permute(0, 2, 1).contiguous()
        x, _ = self.gru(x)
        x = x.permute(0, 2, 1).contiguous()

        # Project back
        x = self.conv_out(x)

        return x



# -----------------------
# Test
# -----------------------
if __name__ == "__main__":
    B, C, T = 2, 32, 200
    x = torch.randn(B, C, T)

    hb = HighBandModule(channels=C)
    y = hb(x)

    print("Input :", x.shape)
    print("Output:", y.shape)

    loss = y.mean()
    loss.backward()
    print("Grad OK:", any(p.grad is not None for p in hb.parameters()))
