# causal_encoder_simple.py
"""
Simple & robust causal encoder (Figure 2a style):
  - Each encoder layer = Causal Gated Conv (GConv) -> TF block (conv + BN + ELU + residual)
  - Strict causality via Chomp1d (removes right-side padding)
  - Minimal, easy-to-follow code with a runnable test at the bottom
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    """Removes extra right-side padding to ensure causality."""
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class CausalGatedConv1d(nn.Module):
    """
    Causal gated conv block:
      two Conv1d branches (main & gate) with same padding,
      then chomp to remove future-samples, output = tanh(main) * sigmoid(gate)
    Input: (B, C, T) -> Output: (B, out_ch, T)
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv_main = nn.Conv1d(in_ch, out_ch, kernel_size,
                                   padding=padding, dilation=dilation)
        self.conv_gate = nn.Conv1d(in_ch, out_ch, kernel_size,
                                   padding=padding, dilation=dilation)
        self.chomp = Chomp1d(padding)

        # simple, stable init
        nn.init.kaiming_normal_(self.conv_main.weight, nonlinearity='tanh')
        nn.init.zeros_(self.conv_main.bias)
        nn.init.kaiming_normal_(self.conv_gate.weight, nonlinearity='sigmoid')
        nn.init.zeros_(self.conv_gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.conv_main(x)
        g = self.conv_gate(x)
        m = self.chomp(m)
        g = self.chomp(g)
        return torch.tanh(m) * torch.sigmoid(g)


class CausalTFDCM(nn.Module):
    """
    Fully causal TFDCM for PLC:
    Conv1d (left padding) → Chomp → Channel-LayerNorm → ELU → Residual
    """
    def __init__(self, channels, kernel_size=3, residual=True):
        super().__init__()
        padding = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.chomp = Chomp1d(padding)

        # LayerNorm over CHANNELS ONLY
        self.ln = nn.LayerNorm(channels)

        self.act = nn.ELU()
        self.residual = residual

    def forward(self, x):
        out = self.conv(x)
        out = self.chomp(out)

        # (B, C, T) → (B, T, C)
        out = out.transpose(1, 2)
        out = self.ln(out)
        out = out.transpose(1, 2)

        out = self.act(out)
        return x + out if self.residual else out




class EncoderLayerA(nn.Module):
    """
    Figure (a): GConv → TFDCM
    (strictly causal version for PLC)
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        self.gconv = CausalGatedConv1d(
            in_ch, out_ch,
            kernel_size=kernel_size,
            dilation=dilation
        )
        self.tfdcm = CausalTFDCM(out_ch, kernel_size)

    def forward(self, x):
        x = self.gconv(x)
        x = self.tfdcm(x)
        return x



class CausalEncoder(nn.Module):
    """
    Stack of EncoderLayerA blocks.

    Args:
      in_ch: input channels
      hidden_ch: channels of internal layers (all layers will output hidden_ch)
      n_layers: number of layers to stack
      kernel_size: conv kernel size
      dilation_growth: base of exponential dilation (use 1 for no dilation)
      use_layer_residual: add skip x->x+layer(x) if in_ch == out_ch
    """
    def __init__(self, in_ch=1, hidden_ch=64, n_layers=4, kernel_size=3,
                 dilation_growth=2, use_layer_residual=True):
        super().__init__()
        self.layers = nn.ModuleList()
        ch = in_ch
        for i in range(n_layers):
            dilation = dilation_growth ** i if dilation_growth > 1 else 1
            layer = EncoderLayerA(ch, hidden_ch, kernel_size=kernel_size, dilation=dilation)
            if use_layer_residual and ch == hidden_ch:
                # wrap manual residual so we keep shape safe
                layer = ResidualWrap(layer)
            self.layers.append(layer)
            ch = hidden_ch
        self.out_ch = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResidualWrap(nn.Module):
    """Wrap module and return x + module(x)"""
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.module(x)


# ---------------------------
# Quick runnable test
# ---------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    B = 2
    C_in = 1
    T = 1600  # short test signal
    x = torch.randn(B, C_in, T, requires_grad=True)

    enc = CausalEncoder(in_ch=C_in, hidden_ch=32, n_layers=4, kernel_size=3,
                        dilation_growth=2, use_layer_residual=True)
    print("Encoder params:", sum(p.numel() for p in enc.parameters()))
    y = enc(x)
    print("input shape:", x.shape)
    print("output shape:", y.shape)
    assert y.shape[2] == x.shape[2], "Time dimension changed (should not)."

    # quick gradient check
    loss = y.mean()
    loss.backward()
    grad_ok = any(p.grad is not None for p in enc.parameters())
    print("Gradients present:", grad_ok)

    # verify causality (very simple check):
    # run two forwards where last sample of input differs and ensure outputs up to T-1 equal
    x1 = torch.randn(1, C_in, T)
    x2 = x1.clone()
    x2[..., -1] += 10.0  # change only the last (future) sample
    with torch.no_grad():
        y1 = enc(x1)
        y2 = enc(x2)
    # outputs excluding last sample should be identical if strictly causal
    eq = torch.allclose(y1[..., :-1], y2[..., :-1], atol=1e-6)
    print("Causality test (outputs up to T-1 identical):", eq)

    if not eq:
        print("WARNING: causality check failed! Inspect paddings/dilations.")
    else:
        print("Causal encoder looks good.")
