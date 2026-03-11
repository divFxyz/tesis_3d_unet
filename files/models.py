"""
models.py — 3D U-Net untuk Prediksi Dosis IMRT/VMAT Paru-paru
==============================================================
Arsitektur:
  - Encoder-Decoder dengan skip connections
  - Multi-scale feature extraction
  - Attention Gate pada skip connections (mengurangi noise dari jaringan sehat)
  - Deep supervision (auxiliary outputs di setiap decoder level)
  - Squeeze-and-Excitation (channel attention) di setiap blok

Input  : (B, C_in, D, H, W)
         C_in = jumlah channel:
           [0] CT HU normalized
           [1] PTV mask
           [2] Lung_L mask
           [3] Lung_R mask
           [4] Heart mask
           [5] Esophagus mask
           [6] SpinalCord mask
           [7] Body/External mask
           [8] Beam arrangement density map (BEV projection)

Output : (B, 1, D, H, W) — predicted dose dalam Gy (dinormalisasi ke Rx dose)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


# ──────────────────────────────────────────────────────────────
# Squeeze-and-Excitation (Channel Attention)
# ──────────────────────────────────────────────────────────────

class SEBlock3D(nn.Module):
    """
    Squeeze-and-Excitation block: belajar bobot kepentingan per channel.
    Sangat berguna untuk membedakan channel CT vs channel struktur OAR.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se(x).view(x.size(0), x.size(1), 1, 1, 1)
        return x * w


# ──────────────────────────────────────────────────────────────
# Double Conv Block dengan SE
# ──────────────────────────────────────────────────────────────

class ConvBlock3D(nn.Module):
    """
    Conv3D → InstanceNorm → ReLU (×2) + SE block.
    Menggunakan InstanceNorm karena batch size kecil pada 3D medical imaging.
    """
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.se      = SEBlock3D(out_ch)
        self.dropout = nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity()

        # Residual connection
        self.residual = (
            nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.conv(x))
        out = self.dropout(out)
        return F.leaky_relu(out + self.residual(x), 0.2, inplace=True)


# ──────────────────────────────────────────────────────────────
# Attention Gate
# ──────────────────────────────────────────────────────────────

class AttentionGate3D(nn.Module):
    """
    Attention gate (Oktay et al., 2018).
    Mengarahkan model fokus ke area relevan (PTV, OAR dekat PTV)
    dan menekan kontribusi jaringan sehat yang jauh dari target.

    g  : gating signal dari decoder (resolusi rendah)
    x  : skip connection dari encoder (resolusi tinggi)
    """
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, 1, bias=False),
            nn.InstanceNorm3d(F_int, affine=True),
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, 1, bias=False),
            nn.InstanceNorm3d(F_int, affine=True),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, 1, bias=False),
            nn.InstanceNorm3d(1, affine=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Upsample g ke ukuran x jika perlu
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="trilinear", align_corners=False)
        alpha = self.psi(F.relu(self.W_g(g) + self.W_x(x), inplace=True))
        return x * alpha


# ──────────────────────────────────────────────────────────────
# Encoder / Decoder Building Blocks
# ──────────────────────────────────────────────────────────────

class DownBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0):
        super().__init__()
        self.pool = nn.MaxPool3d(2, 2)
        self.conv = ConvBlock3D(in_ch, out_ch, dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 trilinear: bool = True, dropout_p: float = 0.0):
        super().__init__()
        if trilinear:
            self.up   = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
            self.conv = ConvBlock3D(in_ch + skip_ch, out_ch, dropout_p)
        else:
            self.up   = nn.ConvTranspose3d(in_ch, in_ch // 2, 2, stride=2)
            self.conv = ConvBlock3D(in_ch // 2 + skip_ch, out_ch, dropout_p)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad jika ukuran tidak sama persis
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


# ──────────────────────────────────────────────────────────────
# Deep Supervision Head
# ──────────────────────────────────────────────────────────────

class DSHead(nn.Module):
    """Auxiliary output head untuk deep supervision."""
    def __init__(self, in_ch: int, scale_factor: int = 1):
        super().__init__()
        self.head  = nn.Conv3d(in_ch, 1, 1)
        self.scale = scale_factor

    def forward(self, x: torch.Tensor, target_size: Tuple) -> torch.Tensor:
        out = self.head(x)
        if out.shape[2:] != target_size:
            out = F.interpolate(out, size=target_size, mode="trilinear", align_corners=False)
        return F.softplus(out)   # Dosis selalu non-negatif


# ──────────────────────────────────────────────────────────────
# 3D Dose Prediction U-Net (Full Model)
# ──────────────────────────────────────────────────────────────

class DoseUNet3D(nn.Module):
    """
    3D U-Net untuk prediksi distribusi dosis radiasi paru-paru IMRT/VMAT.

    Input channels (default 9):
      [0]  CT image (HU normalized ke [-1, 1])
      [1]  PTV mask (planning target volume)
      [2]  Lung_L mask
      [3]  Lung_R mask
      [4]  Heart mask
      [5]  Esophagus mask
      [6]  SpinalCord mask
      [7]  Body/External mask
      [8]  Beam density map (BEV projection accumulated)

    Output:
      Dose map (Gy), dinormalisasi ke fraksi Rx (0.0 = 0%, 1.0 = Rx dose, >1.0 = hotspot)

    Args:
        in_channels    : jumlah channel input (default 9)
        base_filters   : filter di encoder level 1 (default 32)
        depth          : kedalaman encoder (default 4)
        trilinear      : True = trilinear upsample, False = transposed conv
        deep_supervision: aktifkan auxiliary loss heads
        dropout_p      : dropout probability (default 0.1)
    """

    def __init__(
        self,
        in_channels:     int   = 9,
        base_filters:    int   = 32,
        depth:           int   = 4,
        trilinear:       bool  = True,
        deep_supervision: bool = True,
        dropout_p:       float = 0.1,
    ):
        super().__init__()
        self.depth            = depth
        self.deep_supervision = deep_supervision
        f = base_filters

        # ── Encoder ──────────────────────────────────────────
        self.enc0 = ConvBlock3D(in_channels, f,           dropout_p=0.0)
        self.enc1 = DownBlock3D(f,     f * 2,             dropout_p=0.0)
        self.enc2 = DownBlock3D(f * 2, f * 4,             dropout_p=0.0)
        self.enc3 = DownBlock3D(f * 4, f * 8,             dropout_p=dropout_p)

        # ── Bottleneck ────────────────────────────────────────
        self.bottleneck = DownBlock3D(f * 8,  f * 16,     dropout_p=dropout_p)

        # ── Attention Gates ───────────────────────────────────
        self.att3 = AttentionGate3D(F_g=f * 16, F_l=f * 8,  F_int=f * 4)
        self.att2 = AttentionGate3D(F_g=f * 8,  F_l=f * 4,  F_int=f * 2)
        self.att1 = AttentionGate3D(F_g=f * 4,  F_l=f * 2,  F_int=f)
        self.att0 = AttentionGate3D(F_g=f * 2,  F_l=f,      F_int=f // 2)

        # ── Decoder ───────────────────────────────────────────
        self.dec3 = UpBlock3D(f * 16, f * 8,  f * 8,  trilinear, dropout_p)
        self.dec2 = UpBlock3D(f * 8,  f * 4,  f * 4,  trilinear, dropout_p)
        self.dec1 = UpBlock3D(f * 4,  f * 2,  f * 2,  trilinear, dropout_p)
        self.dec0 = UpBlock3D(f * 2,  f,      f,      trilinear, 0.0)

        # ── Output head ───────────────────────────────────────
        self.out_conv = nn.Sequential(
            nn.Conv3d(f, f // 2, 3, padding=1, bias=False),
            nn.InstanceNorm3d(f // 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(f // 2, 1, 1),
        )

        # ── Deep Supervision Heads ────────────────────────────
        if deep_supervision:
            self.ds3 = DSHead(f * 8)
            self.ds2 = DSHead(f * 4)
            self.ds1 = DSHead(f * 2)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.InstanceNorm3d, nn.BatchNorm3d)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """
        Returns:
            training: dict {"main": dose_map, "ds3": ..., "ds2": ..., "ds1": ...}
            eval    : dose_map tensor (B, 1, D, H, W)
        """
        target_size = x.shape[2:]

        # ── Encoder ──────────────────────────────────────────
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        bn = self.bottleneck(e3)

        # ── Decoder + Attention ───────────────────────────────
        d3 = self.dec3(bn,  self.att3(bn,  e3))
        d2 = self.dec2(d3,  self.att2(d3,  e2))
        d1 = self.dec1(d2,  self.att1(d2,  e1))
        d0 = self.dec0(d1,  self.att0(d1,  e0))

        # ── Output: dosis non-negatif via Softplus ─────────────
        dose = F.softplus(self.out_conv(d0))   # (B, 1, D, H, W), unit: Gy_norm

        if self.training and self.deep_supervision:
            return {
                "main": dose,
                "ds3" : self.ds3(d3, target_size),
                "ds2" : self.ds2(d2, target_size),
                "ds1" : self.ds1(d1, target_size),
            }
        return dose

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Inferensi tanpa gradient."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
        return out if isinstance(out, torch.Tensor) else out["main"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ──────────────────────────────────────────────────────────────
# Beam Density Map Generator
# ──────────────────────────────────────────────────────────────

class BeamDensityMap(nn.Module):
    """
    Menghasilkan channel ke-9: peta kepadatan beam berdasarkan
    gantry angles dan posisi isocenter.

    Digunakan saat data tersedia (menambah akurasi prediksi dosis).
    """
    def __init__(self, volume_shape: Tuple[int, int, int]):
        super().__init__()
        self.shape = volume_shape

    @torch.no_grad()
    def forward(
        self,
        gantry_angles_deg: List[float],
        isocenter_voxel: Tuple[int, int, int],
        volume_shape: Tuple[int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Membuat ray-traced beam density map.
        Returns: (1, D, H, W) float tensor dalam [0, 1]
        """
        D, H, W = volume_shape
        density = torch.zeros(1, D, H, W, device=device)
        iz, iy, ix = isocenter_voxel

        for angle_deg in gantry_angles_deg:
            angle_rad = torch.tensor(angle_deg * 3.14159265 / 180.0)
            dx = torch.sin(angle_rad).item()
            dy = -torch.cos(angle_rad).item()

            # Ray marching sederhana dari isocenter ke arah beam
            for t in torch.linspace(-max(D, H, W), max(D, H, W), steps=500):
                vx = int(ix + t * dx)
                vy = int(iy + t * dy)
                vz = iz
                if 0 <= vx < W and 0 <= vy < H and 0 <= vz < D:
                    density[0, vz, vy, vx] += 1.0

        # Normalisasi
        if density.max() > 0:
            density = density / density.max()
        return density


# ──────────────────────────────────────────────────────────────
# Smoke Test
# ──────────────────────────────────────────────────────────────

def smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = DoseUNet3D(
        in_channels=9,
        base_filters=32,
        depth=4,
        trilinear=True,
        deep_supervision=True,
        dropout_p=0.1,
    ).to(device)

    print(f"Parameters: {model.count_parameters():,}")

    # Input: batch=1, 9 channels, volume 96×128×128
    x = torch.randn(1, 9, 96, 128, 128).to(device)

    model.train()
    out = model(x)
    print(f"Input    : {x.shape}")
    print(f"Main out : {out['main'].shape}")
    print(f"DS3      : {out['ds3'].shape}")
    print(f"DS2      : {out['ds2'].shape}")
    print(f"DS1      : {out['ds1'].shape}")
    print(f"Dose min/max: {out['main'].min():.4f} / {out['main'].max():.4f}")

    model.eval()
    dose = model.predict(x)
    print(f"Predict  : {dose.shape}")
    print("Smoke test OK ✓")


if __name__ == "__main__":
    smoke_test()
