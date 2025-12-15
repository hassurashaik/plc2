import torch
import torch.nn as nn


class SpectralProjection(nn.Module):
    """
    Projects decoder features to STFT real/imag bins
    """
    def __init__(self, in_ch, n_fft):
        super().__init__()
        self.n_bins = n_fft // 2 + 1

        self.real_proj = nn.Conv1d(in_ch, self.n_bins, kernel_size=1)
        self.imag_proj = nn.Conv1d(in_ch, self.n_bins, kernel_size=1)

    def forward(self, real_feat, imag_feat):
        """
        real_feat, imag_feat: (B, C, T)
        returns:
            real_spec, imag_spec: (B, F, T)
        """
        real = self.real_proj(real_feat)
        imag = self.imag_proj(imag_feat)
        return real, imag
