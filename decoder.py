"""
Complete Decoder Implementation (Figure 2b + Real/Imag Heads)

Architecture:
    DecoderLayer (TrGConv -> TFCM) x N
            ↓
        Decoder Features
         ↙        ↘
     Real Head   Imag Head
"""

import torch
import torch.nn as nn


# =========================================================
# 1. Transposed Gated Convolution (Upsampling)
# =========================================================
class TrGConv(nn.Module):
    """
    Transposed Gated Convolution
    Input : (B, C_in, T)
    Output: (B, C_out, T * stride)
    """
    def __init__(self, in_ch, out_ch, kernel_size=4, stride=2):
        super().__init__()
        padding = (kernel_size - stride) // 2

        self.conv = nn.ConvTranspose1d(
            in_ch, out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.gate = nn.ConvTranspose1d(
            in_ch, out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )

        nn.init.kaiming_normal_(self.conv.weight)
        nn.init.kaiming_normal_(self.gate.weight)

    def forward(self, x):
        v = self.conv(x)
        g = torch.sigmoid(self.gate(x))
        return torch.tanh(v) * g


# =========================================================
# 2. Time-Frequency Convolution Module (TFCM)
# =========================================================
class TFCM(nn.Module):
    """
    Conv1d -> BatchNorm -> ReLU + Residual
    """
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        padding = (kernel_size - 1) // 2

        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()

        nn.init.kaiming_normal_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return x + self.act(self.bn(self.conv(x)))


# =========================================================
# 3. Decoder Layer (Figure 2b)
# =========================================================
class DecoderLayer(nn.Module):
    """
    Decoder Layer = TrGConv -> TFCM
    """
    def __init__(self, in_ch, out_ch, up_kernel=4, up_stride=2):
        super().__init__()
        self.up = TrGConv(in_ch, out_ch, up_kernel, up_stride)
        self.tfcm = TFCM(out_ch)

    def forward(self, x):
        x = self.up(x)
        x = self.tfcm(x)
        return x


# =========================================================
# 4. Real / Imaginary Decoder Heads
# =========================================================
class SpectralDecoder(nn.Module):
    """
    Feature → Spectrum projection
    Input : (B, C, T)
    Output: (B, F, T)
    """
    def __init__(self, in_ch, n_freq):
        super().__init__()
        self.proj = nn.Conv1d(in_ch, n_freq, kernel_size=1)

        nn.init.kaiming_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(x)


class RealDecoder(SpectralDecoder):
    """Predicts Real(STFT)"""
    pass


class ImagDecoder(SpectralDecoder):
    """Predicts Imag(STFT)"""
    pass


# =========================================================
# 5. Full Decoder (Layers + Real/Imag)
# =========================================================
class FullDecoder(nn.Module):
    """
    Full decoder module:
        DecoderLayer x N -> Real & Imag heads
    """
    def __init__(self, in_ch, hidden_ch, n_layers, n_freq):
        super().__init__()

        layers = []
        ch = in_ch
        for _ in range(n_layers):
            layers.append(DecoderLayer(ch, hidden_ch))
            ch = hidden_ch

        self.decoder = nn.Sequential(*layers)

        self.real_head = RealDecoder(hidden_ch, n_freq)
        self.imag_head = ImagDecoder(hidden_ch, n_freq)

    def forward(self, x):
        features = self.decoder(x)
        real = self.real_head(features)
        imag = self.imag_head(features)
        return real, imag


# =========================================================
# 6. Test (Run this file directly)
# =========================================================
if __name__ == "__main__":
    B = 2
    C_in = 64
    T = 50
    F = 257  # n_fft=512 → 257 bins

    x = torch.randn(B, C_in, T)

    decoder = FullDecoder(
        in_ch=C_in,
        hidden_ch=32,
        n_layers=2,
        n_freq=F
    )

    real, imag = decoder(x)

    print("Input :", x.shape)
    print("Real  :", real.shape)
    print("Imag  :", imag.shape)

    loss = real.mean() + imag.mean()
    loss.backward()

    print("Grad OK:", any(p.grad is not None for p in decoder.parameters()))

