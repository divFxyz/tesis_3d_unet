"""
losses.py — Loss Functions Fisika Dosis untuk Prediksi IMRT/VMAT
=================================================================
Loss yang digunakan:
  1. MAE / MSE Loss          — pixel-wise accuracy
  2. DVH Loss                — kesesuaian kurva DVH per struktur
  3. Structure-weighted Loss — bobot lebih besar di PTV & OAR kritis
  4. Gradient Loss           — mempertahankan dose gradient (penalti blur)
  5. Isodose Contour Loss    — kesesuaian kontur isodosis
  6. Deep Supervision Loss   — auxiliary outputs di setiap decoder level
  7. Dose-Volume Loss        — penalti langsung pada Vxx% constraints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────

def masked_loss(pred, target, mask, loss_fn=F.l1_loss):
    """Hitung loss hanya dalam region mask."""
    if mask is None or mask.sum() < 1:
        return loss_fn(pred, target, reduction="mean")
    p = pred[mask.bool()]
    t = target[mask.bool()]
    return loss_fn(p, t, reduction="mean")


# ──────────────────────────────────────────────────────────────
# 1. Structure-Weighted MAE + MSE
# ──────────────────────────────────────────────────────────────

class StructureWeightedLoss(nn.Module):
    """
    MAE + MSE loss dengan bobot berbeda per struktur anatomi.

    Bobot tinggi pada:
      - PTV     : akurasi dosis preskreipsi sangat kritis
      - OAR kritis (SpinalCord, Esophagus): menghindari overdosis
      - Paru    : bobot sedang (large volume, MLD constraint)

    Args:
        weights: dict {nama_struktur: bobot_float}
                 Struktur yang tidak terdaftar mendapat bobot background (default 0.5)
    """
    DEFAULT_WEIGHTS = {
        "PTV"        : 3.0,
        "SpinalCord" : 4.0,
        "Esophagus"  : 3.0,
        "Heart"      : 2.0,
        "Lung_L"     : 1.5,
        "Lung_R"     : 1.5,
        "background" : 0.5,
    }

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        alpha: float = 0.7,   # α * MAE + (1-α) * MSE
    ):
        super().__init__()
        self.weights = weights or self.DEFAULT_WEIGHTS
        self.alpha   = alpha

    def forward(
        self,
        pred    : torch.Tensor,    # (B, 1, D, H, W)
        target  : torch.Tensor,    # (B, 1, D, H, W)
        masks   : Dict[str, torch.Tensor],  # {struct: (B, 1, D, H, W)}
    ) -> Tuple[torch.Tensor, Dict]:
        """Returns: (total_loss, loss_dict)"""
        # Buat weight map
        weight_map = torch.full_like(target, self.weights.get("background", 0.5))

        for struct, w in self.weights.items():
            if struct != "background" and struct in masks:
                weight_map = torch.where(masks[struct].bool(), torch.full_like(weight_map, w), weight_map)

        diff     = pred - target
        mae_map  = diff.abs()
        mse_map  = diff ** 2

        # Weighted combination
        loss_map = self.alpha * mae_map + (1 - self.alpha) * mse_map
        weighted = (loss_map * weight_map).mean()

        # Per-structure breakdown untuk logging
        loss_dict = {"weighted_total": weighted.item()}
        for struct in masks:
            m = masks[struct].bool()
            if m.sum() > 0:
                loss_dict[f"mae_{struct}"] = float(mae_map[m].mean().item())

        return weighted, loss_dict


# ──────────────────────────────────────────────────────────────
# 2. DVH Loss
# ──────────────────────────────────────────────────────────────

class DVHLoss(nn.Module):
    """
    Differentiable DVH Loss (Nguyen et al., 2019).
    Membandingkan histogram volume-dosis antara prediksi dan target.

    Menggunakan soft binning dengan sigmoid untuk differentiability.

    Args:
        n_bins    : jumlah bin histogram
        sigma     : lebar soft bin (lebih kecil = lebih akurat tapi gradient lebih tajam)
        structures: list nama struktur yang digunakan (jika None, pakai semua mask)
        struct_weights: bobot per struktur
    """

    def __init__(
        self,
        n_bins: int         = 100,
        sigma: float        = 0.05,
        struct_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.sigma  = sigma
        self.struct_weights = struct_weights or {
            "PTV"       : 2.0,
            "Lung_L"    : 1.5,
            "Lung_R"    : 1.5,
            "Heart"     : 1.5,
            "Esophagus" : 2.0,
            "SpinalCord": 2.5,
        }

    def _soft_dvh(self, dose: torch.Tensor, mask: torch.Tensor,
                  dose_bins: torch.Tensor) -> torch.Tensor:
        """
        Hitung soft DVH (differentiable).
        dose, mask: (B, 1, D, H, W)
        dose_bins : (n_bins,)
        Returns   : (B, n_bins)
        """
        B = dose.shape[0]
        dose_flat = dose.view(B, -1)    # (B, N_voxels)
        mask_flat = mask.view(B, -1).float()

        # Soft indicator: voxel dengan dosis >= threshold
        # P(d >= b) ≈ sigmoid((d - b) / sigma)
        # dose_flat: (B, N), dose_bins: (n_bins,) → broadcast
        indicator = torch.sigmoid(
            (dose_flat.unsqueeze(2) - dose_bins.view(1, 1, -1)) / self.sigma
        )  # (B, N, n_bins)

        mask_exp  = mask_flat.unsqueeze(2)  # (B, N, 1)
        n_voxels  = mask_flat.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)

        # DVH[b] = sum(indicator * mask) / N_voxels_in_mask
        dvh = (indicator * mask_exp).sum(dim=1) / n_voxels.unsqueeze(2)  # (B, n_bins)
        return dvh

    def forward(
        self,
        pred  : torch.Tensor,
        target: torch.Tensor,
        masks : Dict[str, torch.Tensor],
        rx_dose: float = 1.0,   # normalisasi dosis (prediksi sudah dinormalisasi)
    ) -> Tuple[torch.Tensor, Dict]:
        device    = pred.device
        dose_bins = torch.linspace(0, rx_dose * 1.2, self.n_bins).to(device)

        total_loss = torch.tensor(0.0, device=device)
        loss_dict  = {}

        for struct, mask in masks.items():
            if mask.sum() < 10:
                continue

            w    = self.struct_weights.get(struct, 1.0)
            dvh_pred = self._soft_dvh(pred,   mask, dose_bins)
            dvh_true = self._soft_dvh(target, mask, dose_bins)

            # L2 loss antara kedua kurva DVH
            loss_struct = F.mse_loss(dvh_pred, dvh_true)
            total_loss  += w * loss_struct
            loss_dict[f"dvh_{struct}"] = loss_struct.item()

        loss_dict["dvh_total"] = total_loss.item()
        return total_loss, loss_dict


# ──────────────────────────────────────────────────────────────
# 3. Dose Gradient Loss (anti-blur)
# ──────────────────────────────────────────────────────────────

class DoseGradientLoss(nn.Module):
    """
    Penalti jika gradient dosis prediksi tidak sesuai dengan GT.
    Mencegah output terlalu halus/blurry yang tidak realistis secara fisika.
    """
    def __init__(self):
        super().__init__()
        # Sobel-like kernels untuk 3D
        kx = torch.tensor([[[[-1, 0, 1]]]], dtype=torch.float32)  # (1,1,1,3)
        ky = torch.tensor([[[[-1], [0], [1]]]], dtype=torch.float32)
        kz = torch.tensor([[[[-1]], [[0]], [[1]]]], dtype=torch.float32)

        self.register_buffer("kx", kx.unsqueeze(0))  # (1,1,1,1,3)
        self.register_buffer("ky", ky.unsqueeze(0))
        self.register_buffer("kz", kz.unsqueeze(0))

    def _gradient3d(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        gx = F.conv3d(x, self.kx, padding=(0, 0, 1))
        gy = F.conv3d(x, self.ky, padding=(0, 1, 0))
        gz = F.conv3d(x, self.kz, padding=(1, 0, 0))
        return gx, gy, gz

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gx_p, gy_p, gz_p = self._gradient3d(pred)
        gx_t, gy_t, gz_t = self._gradient3d(target)
        return (
            F.l1_loss(gx_p, gx_t) +
            F.l1_loss(gy_p, gy_t) +
            F.l1_loss(gz_p, gz_t)
        ) / 3.0


# ──────────────────────────────────────────────────────────────
# 4. Dose-Volume Constraint Loss
# ──────────────────────────────────────────────────────────────

class DoseVolumeConstraintLoss(nn.Module):
    """
    Penalti jika prediksi melanggar QUANTEC constraints.
    Differentiable approximation menggunakan sigmoid.

    Contoh constraint:
      V20Gy(Lung) ≤ 35%  →  penalti jika predicted > 35%
      Dmax(SpinalCord) ≤ 45 Gy
    """

    # Format: {struktur: [(threshold_gy, max_volume_pct, weight), ...]}
    CONSTRAINTS = {
        "Lung_L"     : [(20.0, 35.0, 2.0), (5.0, 65.0, 1.5)],
        "Lung_R"     : [(20.0, 35.0, 2.0), (5.0, 65.0, 1.5)],
        "Heart"      : [(30.0, 46.0, 1.5), (25.0, 10.0, 2.0)],
        "SpinalCord" : [(45.0,  5.0, 3.0)],
        "Esophagus"  : [(60.0, 17.0, 2.0)],
    }

    def __init__(self, rx_dose: float = 1.0, sigma: float = 0.02):
        super().__init__()
        self.rx_dose = rx_dose
        self.sigma   = sigma

    def forward(
        self,
        pred : torch.Tensor,
        masks: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict]:
        device     = pred.device
        total_loss = torch.tensor(0.0, device=device)
        loss_dict  = {}

        for struct, constraints in self.CONSTRAINTS.items():
            if struct not in masks:
                continue
            mask      = masks[struct].float()
            n_voxels  = mask.sum().clamp(min=1)

            for (thresh_gy, max_vol_pct, w) in constraints:
                thresh_norm = thresh_gy / (self.rx_dose * 60.0 + 1e-6)
                # Soft V(thresh): fraksi voxel yang menerima ≥ threshold
                soft_v = (torch.sigmoid((pred - thresh_norm) / self.sigma) * mask).sum() / n_voxels
                soft_v_pct = soft_v * 100.0

                # Penalti hanya jika melebihi limit
                violation  = F.relu(soft_v_pct - max_vol_pct)
                loss_val   = w * violation
                total_loss += loss_val
                key         = f"dvc_{struct}_V{thresh_gy:.0f}"
                loss_dict[key] = loss_val.item()

        loss_dict["dvc_total"] = total_loss.item()
        return total_loss, loss_dict


# ──────────────────────────────────────────────────────────────
# 5. Combined Dose Prediction Loss
# ──────────────────────────────────────────────────────────────

class DosePredictionLoss(nn.Module):
    """
    Loss gabungan untuk prediksi dosis IMRT/VMAT paru-paru.

    Total = λ_sw * L_struct_weighted
           + λ_dvh * L_dvh
           + λ_grad * L_gradient
           + λ_dvc * L_constraint
           + λ_ds * L_deep_supervision
    """

    def __init__(
        self,
        lambda_sw   : float = 1.0,    # structure-weighted MAE+MSE
        lambda_dvh  : float = 0.5,    # DVH matching
        lambda_grad : float = 0.1,    # gradient preservation
        lambda_dvc  : float = 0.3,    # dose-volume constraint
        lambda_ds   : float = 0.4,    # deep supervision
        ds_weights  : List[float] = (0.5, 0.3, 0.2),  # ds3, ds2, ds1
        rx_dose_gy  : float = 60.0,
    ):
        super().__init__()
        self.lambda_sw    = lambda_sw
        self.lambda_dvh   = lambda_dvh
        self.lambda_grad  = lambda_grad
        self.lambda_dvc   = lambda_dvc
        self.lambda_ds    = lambda_ds
        self.ds_weights   = ds_weights
        self.rx_dose_gy   = rx_dose_gy

        self.L_sw   = StructureWeightedLoss()
        self.L_dvh  = DVHLoss()
        self.L_grad = DoseGradientLoss()
        self.L_dvc  = DoseVolumeConstraintLoss(rx_dose=rx_dose_gy / 60.0)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],   # output dict dari model (training mode)
        target : torch.Tensor,              # (B, 1, D, H, W) ground truth dose
        masks  : Dict[str, torch.Tensor],   # {struct: (B, 1, D, H, W)}
    ) -> Tuple[torch.Tensor, Dict]:

        pred     = outputs["main"]
        all_loss = {}

        # 1. Structure-weighted loss
        l_sw, d_sw = self.L_sw(pred, target, masks)
        all_loss.update(d_sw)

        # 2. DVH loss
        l_dvh, d_dvh = self.L_dvh(pred, target, masks,
                                   rx_dose=self.rx_dose_gy / 60.0)
        all_loss.update(d_dvh)

        # 3. Gradient loss
        l_grad = self.L_grad(pred, target)
        all_loss["grad_loss"] = l_grad.item()

        # 4. Dose-volume constraint
        l_dvc, d_dvc = self.L_dvc(pred, masks)
        all_loss.update(d_dvc)

        # 5. Deep supervision
        l_ds = torch.tensor(0.0, device=pred.device)
        for i, key in enumerate(["ds3", "ds2", "ds1"]):
            if key in outputs:
                w_i  = self.ds_weights[i] if i < len(self.ds_weights) else 0.1
                l_ds += w_i * F.l1_loss(outputs[key], target)
        all_loss["ds_loss"] = l_ds.item()

        # Total
        total = (
            self.lambda_sw   * l_sw   +
            self.lambda_dvh  * l_dvh  +
            self.lambda_grad * l_grad +
            self.lambda_dvc  * l_dvc  +
            self.lambda_ds   * l_ds
        )
        all_loss["total"] = total.item()

        return total, all_loss
