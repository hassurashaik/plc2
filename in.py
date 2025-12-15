import torch
import torchaudio

from bp2 import BS_PLCNet2
from spectral_projection import SpectralProjection
from reconstruction import istft_reconstruction
from evaluate_metrics import compute_mse, compute_snr

# -----------------------
# Load lossy audio
# -----------------------
wav, sr = torchaudio.load("real_lossy_example.wav")
clean, sr = torchaudio.load("real_clean_example.wav")
wav = wav.unsqueeze(0) if wav.dim() == 2 else wav

mask = torch.from_numpy(
    __import__("numpy").load("real_loss_mask.npy")
).unsqueeze(0).unsqueeze(0)

# -----------------------
# Model
# -----------------------
model = BS_PLCNet2()
model.eval()

proj = SpectralProjection(in_ch=64, n_fft=1024)

with torch.no_grad():
    out = model(wav, mask)

    real_feat = out["real"]
    imag_feat = out["imag"]

    # Project to STFT bins
    real_spec, imag_spec = proj(real_feat, imag_feat)

    # Reconstruct waveform
    target_len = wav.shape[-1]  # original lossy audio length

    recon = istft_reconstruction(
    real_spec,
    imag_spec,
    length=target_len
)

# -----------------------
# Save output audio
# -----------------------
torchaudio.save(
    "reconstructed_output.wav",
    recon.cpu(),
    sample_rate=16000
)

print("Saved reconstructed_output.wav")
# -----------------------
# Metric evaluation
# -----------------------
min_len = min(clean.shape[-1], recon.shape[-1])
clean_eval = clean[..., :min_len]
recon_eval = recon[..., :min_len]

mse_val = compute_mse(clean_eval, recon_eval)
snr_val = compute_snr(clean_eval, recon_eval)

print("\n=== PLC Metrics ===")
print(f"MSE       : {mse_val.item():.6f}")
print(f"SNR (dB)  : {snr_val.item():.2f}")
