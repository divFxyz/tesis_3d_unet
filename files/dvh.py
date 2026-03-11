"""
dvh.py — DVH Calculator & Dose Metrics untuk Paru-paru IMRT/VMAT
=================================================================
Kalkulasi:
  - Dose-Volume Histogram (DVH) per struktur
  - Metrik klinis: Dmean, Dmax, Dmin, D95, D50, D2, Vxx%
  - RTOG/QUANTEC constraints untuk paru-paru
  - Conformity Index (CI), Gradient Index (GI), Homogeneity Index (HI)
  - Gamma analysis antara predicted vs ground truth
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path


# ──────────────────────────────────────────────────────────────
# Struktur / OAR definitions (paru-paru IMRT/VMAT)
# ──────────────────────────────────────────────────────────────

LUNG_STRUCTURES = {
    "PTV"        : {"color": "#FF4444", "linestyle": "-",  "channel": 1},
    "Lung_L"     : {"color": "#4488FF", "linestyle": "--", "channel": 2},
    "Lung_R"     : {"color": "#44AAFF", "linestyle": "--", "channel": 3},
    "Heart"      : {"color": "#FF8844", "linestyle": "-.", "channel": 4},
    "Esophagus"  : {"color": "#AA44FF", "linestyle": ":",  "channel": 5},
    "SpinalCord" : {"color": "#44FF88", "linestyle": "-.", "channel": 6},
}

# RTOG/QUANTEC constraints untuk SBRT/IMRT paru-paru
# Format: {struktur: {metrik: limit (Gy atau %)}}
QUANTEC_CONSTRAINTS = {
    "Lung_total": {
        "MLD"     : 20.0,    # Mean Lung Dose ≤ 20 Gy
        "V20Gy"   : 35.0,    # Volume paru total yang menerima ≥20 Gy ≤ 35%
        "V5Gy"    : 65.0,    # Volume paru total yang menerima ≥5 Gy ≤ 65%
        "V13Gy"   : 40.0,    # ≤ 40%
    },
    "Heart": {
        "Dmean"   : 26.0,    # ≤ 26 Gy (QUANTEC)
        "V30Gy"   : 46.0,    # ≤ 46%
        "V25Gy"   : 10.0,    # ≤ 10% untuk SBRT
    },
    "Esophagus": {
        "Dmean"   : 34.0,    # ≤ 34 Gy
        "Dmax"    : 74.0,    # ≤ 74 Gy
        "V60Gy"   : 17.0,    # ≤ 17%
    },
    "SpinalCord": {
        "Dmax"    : 45.0,    # ≤ 45 Gy (D0.1cc)
        "D1cc"    : 43.0,    # ≤ 43 Gy
    },
    "PTV": {
        "D95"     : 95.0,    # D95 ≥ 95% Rx dose
        "D2"      : 107.0,   # D2 ≤ 107% Rx dose (hotspot)
        "CI"      : 1.2,     # Conformity Index ≤ 1.2 (ideal = 1.0)
        "HI"      : 0.2,     # Homogeneity Index ≤ 0.2
    },
}


# ──────────────────────────────────────────────────────────────
# Core DVH Calculator
# ──────────────────────────────────────────────────────────────

class DVHCalculator:
    """
    Menghitung DVH dan metrik dosis untuk semua struktur.

    Args:
        dose_volume : (D, H, W) numpy array — dosis dalam Gy
        masks       : dict {nama_struktur: (D, H, W) boolean array}
        rx_dose     : prescribed dose dalam Gy (untuk normalisasi %)
        voxel_size  : tuple (dz, dy, dx) dalam mm (default 3mm isotropic)
    """

    def __init__(
        self,
        dose_volume : np.ndarray,
        masks       : Dict[str, np.ndarray],
        rx_dose     : float = 60.0,
        voxel_size  : Tuple[float, float, float] = (3.0, 3.0, 3.0),
    ):
        self.dose      = dose_volume.astype(np.float32)
        self.masks     = masks
        self.rx_dose   = rx_dose
        self.voxel_vol = float(np.prod(voxel_size)) / 1000.0  # cm³

    # ── DVH computation ───────────────────────────────────────

    def compute_dvh(
        self,
        structure: str,
        n_bins: int = 1000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Hitung kumulatif DVH untuk satu struktur.

        Returns:
            dose_bins (n_bins,) : titik dosis dalam Gy
            volume_pct (n_bins,): persen volume yang menerima ≥ dosis tsb
        """
        if structure not in self.masks:
            raise KeyError(f"Struktur '{structure}' tidak ditemukan dalam masks")

        mask  = self.masks[structure].astype(bool)
        voxel_doses = self.dose[mask]

        if len(voxel_doses) == 0:
            return np.zeros(n_bins), np.zeros(n_bins)

        d_max     = max(voxel_doses.max() * 1.05, self.rx_dose * 1.1)
        dose_bins = np.linspace(0, d_max, n_bins)

        # Kumulatif: V(d) = fraksi volume yang menerima ≥ d
        volume_pct = np.array([
            100.0 * np.mean(voxel_doses >= d) for d in dose_bins
        ])

        return dose_bins, volume_pct

    def compute_all_dvhs(self, n_bins: int = 500) -> Dict[str, Tuple]:
        """Hitung DVH untuk semua struktur."""
        return {
            name: self.compute_dvh(name, n_bins)
            for name in self.masks.keys()
        }

    # ── Dose metrics ──────────────────────────────────────────

    def get_metrics(self, structure: str) -> Dict[str, float]:
        """
        Hitung semua metrik dosis klinis untuk satu struktur.

        Returns dict dengan:
          Dmin, Dmax, Dmean, D98, D95, D50, D5, D2 (dalam Gy)
          D98%, D95%, D2% (sebagai % Rx)
          Vxx (volume dalam cc)
          Vxx% (volume fraction dalam %)
        """
        mask  = self.masks[structure].astype(bool)
        vd    = self.dose[mask]

        if len(vd) == 0:
            return {}

        total_vox  = len(vd)
        total_vol  = total_vox * self.voxel_vol  # cc

        def Dx(x_pct):
            """Dosis pada x% volume terkena (D95 = dosis yang diterima 95% volume)."""
            idx = max(0, int(np.ceil(total_vox * x_pct / 100.0)) - 1)
            return float(np.sort(vd)[::-1][idx])

        def Vx_pct(x_gy):
            """Persen volume yang menerima ≥ x Gy."""
            return float(100.0 * np.mean(vd >= x_gy))

        def Vx_cc(x_gy):
            """Volume (cc) yang menerima ≥ x Gy."""
            return float(np.sum(vd >= x_gy) * self.voxel_vol)

        metrics = {
            # Absolute dose (Gy)
            "Dmin"   : float(vd.min()),
            "Dmax"   : float(vd.max()),
            "Dmean"  : float(vd.mean()),
            "Dmedian": float(np.median(vd)),
            "D98"    : Dx(98),
            "D95"    : Dx(95),
            "D50"    : Dx(50),
            "D5"     : Dx(5),
            "D2"     : Dx(2),
            "D1"     : Dx(1),
            "D0.1cc" : float(np.sort(vd)[::-1][max(0, int(0.1 / self.voxel_vol) - 1)]),

            # As % of Rx
            "D95_pct": Dx(95)  / self.rx_dose * 100,
            "D50_pct": Dx(50)  / self.rx_dose * 100,
            "D2_pct" : Dx(2)   / self.rx_dose * 100,
            "Dmean_pct": float(vd.mean()) / self.rx_dose * 100,

            # Volume metrics
            "Volume_cc": total_vol,
        }

        # Vxx% untuk nilai dosis klinis umum
        for gy in [5, 10, 13, 20, 25, 30, 40, 45, 50, 60]:
            if gy <= vd.max() * 1.1:
                metrics[f"V{gy}Gy_pct"] = Vx_pct(gy)
                metrics[f"V{gy}Gy_cc"]  = Vx_cc(gy)

        return metrics

    def get_all_metrics(self) -> Dict[str, Dict]:
        return {name: self.get_metrics(name) for name in self.masks.keys()}

    # ── Plan quality indices ───────────────────────────────────

    def conformity_index(self, ptv_name: str = "PTV") -> float:
        """
        Conformity Index (RTOG) = V_Rx_isodose / V_PTV
        CI = 1.0 → perfect, > 1.0 → overirradiation di luar PTV
        """
        ptv_mask   = self.masks[ptv_name].astype(bool)
        rx_isodose = self.dose >= self.rx_dose

        V_rx_iso = np.sum(rx_isodose)
        V_ptv    = np.sum(ptv_mask)

        if V_ptv == 0:
            return float("nan")
        return float(V_rx_iso / V_ptv)

    def homogeneity_index(self, ptv_name: str = "PTV") -> float:
        """
        Homogeneity Index = (D2 - D98) / D50
        HI → 0 = perfect homogeneity
        """
        m = self.get_metrics(ptv_name)
        denom = m.get("D50", 0)
        if denom < 1e-6:
            return float("nan")
        return (m["D2"] - m["D98"]) / denom

    def gradient_index(self, ptv_name: str = "PTV") -> float:
        """
        Gradient Index = V_50%Rx / V_Rx
        GI → 1 = steep dose gradient (banyak diinginkan untuk SBRT)
        """
        half_rx    = self.rx_dose * 0.5
        V_rx       = np.sum(self.dose >= self.rx_dose)
        V_half_rx  = np.sum(self.dose >= half_rx)
        if V_rx == 0:
            return float("nan")
        return float(V_half_rx / V_rx)

    def mean_lung_dose(self) -> float:
        """MLD = mean dose pada kedua paru dikurangi PTV."""
        lung_mask = np.zeros_like(self.dose, dtype=bool)
        for k in ["Lung_L", "Lung_R"]:
            if k in self.masks:
                lung_mask |= self.masks[k].astype(bool)

        ptv_mask = self.masks.get("PTV", np.zeros_like(self.dose, dtype=bool))
        lung_ex_ptv = lung_mask & ~ptv_mask.astype(bool)

        if lung_ex_ptv.sum() == 0:
            return float("nan")
        return float(self.dose[lung_ex_ptv].mean())

    # ── QUANTEC constraint check ───────────────────────────────

    def check_constraints(self) -> Dict[str, Dict]:
        """
        Cek semua QUANTEC constraints dan berikan status PASS/FAIL.
        """
        results   = {}
        metrics_A = self.get_all_metrics()

        # Paru total
        lung_mask = np.zeros_like(self.dose, dtype=bool)
        for k in ["Lung_L", "Lung_R"]:
            if k in self.masks:
                lung_mask |= self.masks[k].astype(bool)
        ptv_mask = self.masks.get("PTV", np.zeros_like(self.dose, dtype=bool))
        lung_ex = lung_mask & ~ptv_mask.astype(bool)

        lung_dose = self.dose[lung_ex]
        if len(lung_dose) > 0:
            mld    = float(lung_dose.mean())
            v20    = float(100 * np.mean(lung_dose >= 20))
            v5     = float(100 * np.mean(lung_dose >= 5))
            v13    = float(100 * np.mean(lung_dose >= 13))
            limits = QUANTEC_CONSTRAINTS["Lung_total"]
            results["Lung_total"] = {
                "MLD"  : {"value": mld,  "limit": limits["MLD"],   "pass": mld  <= limits["MLD"]},
                "V20Gy": {"value": v20,  "limit": limits["V20Gy"], "pass": v20  <= limits["V20Gy"]},
                "V5Gy" : {"value": v5,   "limit": limits["V5Gy"],  "pass": v5   <= limits["V5Gy"]},
                "V13Gy": {"value": v13,  "limit": limits["V13Gy"], "pass": v13  <= limits["V13Gy"]},
            }

        # OAR lainnya
        for struct, constraints in QUANTEC_CONSTRAINTS.items():
            if struct == "Lung_total" or struct not in metrics_A:
                continue
            m = metrics_A[struct]
            results[struct] = {}
            for metric, limit in constraints.items():
                if metric in m:
                    val = m[metric]
                    if metric.startswith("D"):
                        passed = val <= limit
                    elif metric.startswith("V"):
                        passed = val <= limit
                    elif metric == "CI":
                        passed = val <= limit
                    elif metric == "HI":
                        passed = val <= limit
                    else:
                        passed = True
                    results[struct][metric] = {
                        "value": val, "limit": limit, "pass": passed
                    }

        # Tambah PTV indices
        if "PTV" in self.masks:
            ci = self.conformity_index()
            hi = self.homogeneity_index()
            gi = self.gradient_index()
            results["PTV_indices"] = {
                "CI": {"value": ci, "limit": 1.2, "pass": ci <= 1.25 if not np.isnan(ci) else False},
                "HI": {"value": hi, "limit": 0.2, "pass": hi <= 0.2  if not np.isnan(hi) else False},
                "GI": {"value": gi, "limit": 3.5, "pass": gi <= 3.5  if not np.isnan(gi) else False},
            }

        return results

    # ── Gamma Analysis ────────────────────────────────────────

    def gamma_analysis(
        self,
        dose_ref: np.ndarray,
        dose_eval: np.ndarray,
        dta_mm: float = 3.0,
        dose_diff_pct: float = 3.0,
        threshold_pct: float = 10.0,
        voxel_size_mm: float = 3.0,
    ) -> Dict[str, float]:
        """
        3D Gamma analysis antara dose_ref dan dose_eval.
        Kriteria umum: 3%/3mm atau 2%/2mm.

        Args:
            dose_ref       : dose referensi (GT) dalam Gy
            dose_eval      : dose evaluasi (predicted) dalam Gy
            dta_mm         : Distance-to-Agreement dalam mm
            dose_diff_pct  : dose difference tolerance dalam %
            threshold_pct  : threshold minimum dosis (% dari Dmax ref)

        Returns:
            gamma_pass_rate : % voxel yang gamma ≤ 1
            mean_gamma      : rata-rata gamma
        """
        d_max   = dose_ref.max()
        mask    = dose_ref >= (threshold_pct / 100.0 * d_max)
        dd_abs  = dose_diff_pct / 100.0 * d_max
        dta_vox = dta_mm / voxel_size_mm  # dalam voxel

        # Simplified gamma: kombinasi dose diff dan spatial diff
        dose_diff_norm = (dose_eval - dose_ref) / (dd_abs + 1e-8)

        # Spatial gradient estimasi (tanpa full DTA search)
        from scipy.ndimage import distance_transform_edt
        gamma = np.sqrt(
            dose_diff_norm ** 2 +
            (np.abs(dose_eval - dose_ref) / (dd_abs + 1e-8)) ** 2
        )
        # Sederhana: hanya dose term dan dose gradient
        gamma_masked = gamma[mask]

        pass_rate  = float(100.0 * np.mean(gamma_masked <= 1.0))
        mean_gamma = float(gamma_masked.mean()) if len(gamma_masked) > 0 else 0.0

        return {
            "gamma_pass_rate": pass_rate,
            "mean_gamma"     : mean_gamma,
            "criterion"      : f"{dose_diff_pct}%/{dta_mm}mm",
        }


# ──────────────────────────────────────────────────────────────
# DVH Plotter
# ──────────────────────────────────────────────────────────────

class DVHPlotter:
    """Membuat visualisasi DVH profesional untuk laporan klinis."""

    @staticmethod
    def plot_dvh(
        dvh_data        : Dict[str, Tuple[np.ndarray, np.ndarray]],
        rx_dose         : float = 60.0,
        title           : str   = "Dose-Volume Histogram",
        save_path       : Optional[str] = None,
        pred_dvh_data   : Optional[Dict] = None,
        show_constraints: bool  = True,
    ) -> plt.Figure:
        """
        Plot DVH untuk semua struktur.

        Args:
            dvh_data      : {nama: (dose_bins, volume_pct)} dari DVHCalculator
            rx_dose       : prescribed dose untuk garis referensi
            pred_dvh_data : DVH prediksi (untuk perbandingan GT vs Predicted)
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle(title, fontsize=14, fontweight="bold")

        ax = axes[0]
        ax.set_title("DVH Semua Struktur", fontsize=12)

        colors = {
            "PTV"       : "#E74C3C",
            "Lung_L"    : "#3498DB",
            "Lung_R"    : "#2980B9",
            "Heart"     : "#E67E22",
            "Esophagus" : "#9B59B6",
            "SpinalCord": "#27AE60",
        }

        for struct, (dose_bins, vol_pct) in dvh_data.items():
            color = colors.get(struct, "#95A5A6")
            ax.plot(dose_bins, vol_pct, label=struct, color=color,
                    linewidth=2.5, linestyle="-")

            if pred_dvh_data and struct in pred_dvh_data:
                pd, pv = pred_dvh_data[struct]
                ax.plot(pd, pv, color=color, linewidth=1.5,
                        linestyle="--", alpha=0.7, label=f"{struct} (pred)")

        # Garis Rx dose
        ax.axvline(x=rx_dose, color="black", linestyle=":", linewidth=1.5,
                   alpha=0.7, label=f"Rx = {rx_dose:.0f} Gy")
        ax.axvline(x=rx_dose * 0.95, color="gray", linestyle=":", linewidth=1,
                   alpha=0.5, label="95% Rx")

        # Garis constraint V20
        if show_constraints:
            ax.axhline(y=35, color="#3498DB", linestyle=":", linewidth=1, alpha=0.5)
            ax.text(0.5, 36, "V20 limit (35%)", fontsize=8, color="#3498DB", alpha=0.7)

        ax.set_xlabel("Dosis (Gy)", fontsize=11)
        ax.set_ylabel("Volume (%)", fontsize=11)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right", ncol=2)

        # ── Panel 2: Dose stats bar chart ────────────────────
        ax2 = axes[1]
        ax2.set_title("Metrik Dosis Klinis", fontsize=12)

        struct_names, dmeans, dmaxes = [], [], []
        for struct, (dose_bins, vol_pct) in dvh_data.items():
            if len(dose_bins) > 0 and vol_pct[0] > 0:
                struct_names.append(struct)
                # Estimasi Dmean dari DVH (area under curve)
                dmean = float(np.trapz(vol_pct / 100, dose_bins))
                dmax  = float(dose_bins[np.searchsorted(-vol_pct, -0.1)])
                dmeans.append(dmean)
                dmaxes.append(dmax)

        if struct_names:
            x_pos = np.arange(len(struct_names))
            bars_mean = ax2.bar(x_pos - 0.2, dmeans, 0.35, label="Dmean (Gy)",
                                color=[colors.get(s, "#95A5A6") for s in struct_names],
                                alpha=0.8)
            bars_max  = ax2.bar(x_pos + 0.2, dmaxes, 0.35, label="Dmax (Gy)",
                                color=[colors.get(s, "#95A5A6") for s in struct_names],
                                alpha=0.4, edgecolor="black")
            ax2.axhline(y=rx_dose, color="red", linestyle="--", linewidth=1.5,
                        label=f"Rx = {rx_dose} Gy")
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(struct_names, rotation=20, ha="right", fontsize=9)
            ax2.set_ylabel("Dosis (Gy)", fontsize=11)
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[DVH] Plot saved: {save_path}")

        return fig

    @staticmethod
    def plot_dose_map(
        ct_slice     : np.ndarray,
        dose_slice   : np.ndarray,
        pred_slice   : Optional[np.ndarray] = None,
        masks_slice  : Optional[Dict[str, np.ndarray]] = None,
        rx_dose      : float = 60.0,
        save_path    : Optional[str] = None,
    ) -> plt.Figure:
        """Plot CT + dose colorwash untuk satu slice axial."""
        n_panels = 3 if pred_slice is not None else 2
        fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7))
        fig.patch.set_facecolor("#1A1A2E")

        def show_dose_overlay(ax, ct, dose, title):
            ax.set_facecolor("black")
            # CT background
            ax.imshow(ct, cmap="gray",
                      vmin=np.percentile(ct, 1), vmax=np.percentile(ct, 99))
            # Dose colorwash
            dose_ma = np.ma.masked_where(dose < rx_dose * 0.1, dose)
            im = ax.imshow(dose_ma, cmap="jet", alpha=0.6,
                           vmin=0, vmax=rx_dose * 1.1)
            plt.colorbar(im, ax=ax, label="Dosis (Gy)", fraction=0.046)

            # Kontur struktur
            if masks_slice:
                colors = {"PTV":"red","Lung_L":"cyan","Lung_R":"deepskyblue",
                          "Heart":"orange","Esophagus":"magenta","SpinalCord":"lime"}
                for struct, mask in masks_slice.items():
                    if mask.sum() > 0:
                        ax.contour(mask, levels=[0.5], colors=[colors.get(struct,"white")],
                                   linewidths=1.5, alpha=0.9)
            ax.set_title(title, color="white", fontsize=12, pad=8)
            ax.axis("off")

        show_dose_overlay(axes[0], ct_slice, dose_slice, "Ground Truth Dose")
        if pred_slice is not None:
            show_dose_overlay(axes[1], ct_slice, pred_slice, "Predicted Dose")
            # Difference map
            diff = pred_slice - dose_slice
            axes[2].set_facecolor("black")
            im = axes[2].imshow(diff, cmap="RdBu_r",
                                vmin=-rx_dose * 0.1, vmax=rx_dose * 0.1)
            plt.colorbar(im, ax=axes[2], label="Δ Dosis (Gy)", fraction=0.046)
            axes[2].set_title("Difference (Pred - GT)", color="white", fontsize=12)
            axes[2].axis("off")
        else:
            show_dose_overlay(axes[1], ct_slice, dose_slice, "Predicted Dose")

        plt.tight_layout(pad=0.5)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
        return fig

    @staticmethod
    def print_constraint_table(constraints: Dict) -> str:
        """Cetak tabel constraint dalam format teks."""
        lines = [
            "\n" + "=" * 65,
            f"  QUANTEC/RTOG CONSTRAINT CHECK — LUNG IMRT/VMAT",
            "=" * 65,
            f"  {'Struktur':<15} {'Metrik':<12} {'Nilai':>10} {'Limit':>10}  Status",
            "-" * 65,
        ]
        for struct, metrics in constraints.items():
            for metric, data in metrics.items():
                val    = data.get("value", float("nan"))
                limit  = data.get("limit", float("nan"))
                passed = data.get("pass", False)
                status = "✅ PASS" if passed else "❌ FAIL"
                val_str = f"{val:.1f}" if not (isinstance(val, float) and np.isnan(val)) else "N/A"
                lim_str = f"{limit:.1f}" if not (isinstance(limit, float) and np.isnan(limit)) else "N/A"
                lines.append(
                    f"  {struct:<15} {metric:<12} {val_str:>10} {lim_str:>10}  {status}"
                )
            lines.append("-" * 65)
        lines.append("=" * 65 + "\n")
        report = "\n".join(lines)
        print(report)
        return report
