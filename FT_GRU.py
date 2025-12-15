# ft_gru_simple.py
"""
Simple & robust Frame-to-Time GRU (F-T-GRU)

Input  : (B, C, T)
Process: GRU runs over T (time axis)
Output : (B, C, T)
"""

import torch
import torch.nn as nn


class FTGRU(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_size: int,
        num_layers: int = 1,
        causal: bool = True
    ):
        super().__init__()

        self.causal = causal

        # GRU operates on (B, T, C)
        self.gru = nn.GRU(
            input_size=channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=not causal
        )

        # If bidirectional, GRU output size doubles
        out_dim = hidden_size if causal else hidden_size * 2

        # Project GRU output back to original channel size
        self.proj = nn.Linear(out_dim, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, T)
        return: (B, C, T)
        """

        # (B, C, T) -> (B, T, C)
        x_t = x.permute(0, 2, 1).contiguous()

        # GRU over time
        y_t, _ = self.gru(x_t)

        # Project back to channel dimension
        y_t = self.proj(y_t)

        # (B, T, C) -> (B, C, T)
        y = y_t.permute(0, 2, 1).contiguous()

        return y


# ---------------------------
# Quick test
# ---------------------------
if __name__ == "__main__":
    B, C, T = 2, 32, 100
    x = torch.randn(B, C, T)

    ftgru = FTGRU(channels=C, hidden_size=64, num_layers=1, causal=True)
    y = ftgru(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)

    # Gradient test
    loss = y.mean()
    loss.backward()
    print("Gradients OK:", any(p.grad is not None for p in ftgru.parameters()))
