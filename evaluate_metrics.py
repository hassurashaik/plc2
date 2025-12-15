"""
eval_metrics.py

Reusable evaluation metrics for PLC
"""

import torch


def compute_mse(clean, recon):
    """
    clean, recon: (B, 1, T) or (1, T)
    """
    return torch.mean((clean - recon) ** 2)


def compute_snr(clean, recon, eps=1e-8):
    """
    Signal-to-Noise Ratio in dB
    """
    noise = clean - recon
    signal_power = torch.mean(clean ** 2)
    noise_power = torch.mean(noise ** 2) + eps
    return 10 * torch.log10(signal_power / noise_power)
