import torch


def istft_reconstruction(
    real,
    imag,
    length,                 # <<< REQUIRED
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    window=None
):
    """
    real, imag: (B, F, T)
    length    : target waveform length in samples
    """

    if window is None:
        window = torch.hann_window(win_length, device=real.device)

    complex_spec = torch.complex(real, imag)

    waveform = torch.istft(
        complex_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=length      # <<< THIS FIXES EVERYTHING
    )

    return waveform
