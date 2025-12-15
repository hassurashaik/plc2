"""
bs_plcnet2.py

Top-level model that connects:
- causal_encoder.py
- FT_GRU.py
- decoder.py
- hbm.py

Implements Figure 1 (BS-PLCNet-2) wiring.
"""

import torch
import torch.nn as nn

from causal_encoder import CausalEncoder
from FT_GRU import FTGRU
from decoder import RealDecoder, ImagDecoder
from hbm import HighBandModule


class BS_PLCNet2(nn.Module):
    def __init__(
        self,
        in_ch=2,            # lossy_wav + lossy_label
        enc_ch=64,
        n_enc_layers=4,
        dec_ch=64,
        sample_rate=16000,
    ):
        super().__init__()

        # -----------------------
        # Encoders (WB)
        # -----------------------
        self.encoder = CausalEncoder(
            in_ch=in_ch,
            hidden_ch=enc_ch,
            n_layers=n_enc_layers
        )

        # -----------------------
        # F-T-GRU (temporal modeling)
        # -----------------------
        self.ft_gru = FTGRU(
    channels=enc_ch,
    hidden_size=enc_ch,
    num_layers=1,
    causal=True
)


        # -----------------------
        # Decoders (Real / Imag)
        # -----------------------
        self.real_decoder = RealDecoder(enc_ch, dec_ch)
        self.imag_decoder = ImagDecoder(enc_ch, dec_ch)

        # -----------------------
        # High-band module
        # -----------------------
        self.hbm = HighBandModule(dec_ch)

    def forward(self, lossy_wav, lossy_label):
        """
        Args:
            lossy_wav   : (B, 1, T)
            lossy_label : (B, 1, T)

        Returns:
            real, imag, highband
        """

        # -----------------------
        # Input composition
        # -----------------------
        # I_WB = concat(lossy_wav, lossy_label)
        x = torch.cat([lossy_wav, lossy_label], dim=1)  # (B, 2, T)

        # -----------------------
        # Encoder
        # -----------------------
        feat = self.encoder(x)  # (B, C, T)

        # -----------------------
        # F-T-GRU
        # -----------------------
        feat = self.ft_gru(feat)  # (B, C, T)

        # -----------------------
        # Real / Imag decoding
        # -----------------------
        real = self.real_decoder(feat)
        imag = self.imag_decoder(feat)

        # -----------------------
        # High-band enhancement
        # -----------------------
        hb = self.hbm(real, imag)

        return {
            "real": real,
            "imag": imag,
            "highband": hb
        }


# -----------------------
# Quick sanity test
# -----------------------
if __name__ == "__main__":
    B, T = 2, 1600

    lossy_wav = torch.randn(B, 1, T)
    lossy_label = torch.zeros(B, 1, T)

    model = BS_PLCNet2()
    out = model(lossy_wav, lossy_label)

    print("Real:", out["real"].shape)
    print("Imag:", out["imag"].shape)
    print("High-band:", out["highband"].shape)
