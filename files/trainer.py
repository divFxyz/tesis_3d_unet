"""
trainer.py — Training & Evaluasi 3D U-Net Prediksi Dosis Paru-paru
===================================================================
Fitur:
  - Training loop dengan AMP (mixed precision)
  - Evaluasi per-epoch: MAE HU, DVH error, QUANTEC compliance
  - TensorBoard logging: loss curves, DVH plots, dose map visualisasi
  - Checkpoint dengan best model tracking
  - Learning rate scheduling (cosine dengan warm restart)
"""

import os
import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from models  import DoseUNet3D
from losses  import DosePredictionLoss
from dvh     import DVHCalculator, DVHPlotter
from dataset import STRUCTURES, denormalize_dose


# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

class TrainingConfig:
    # Model
    in_channels    : int   = 9
    base_filters   : int   = 32
    depth          : int   = 4
    trilinear      : bool  = True
    deep_supervision: bool = True
    dropout_p      : float = 0.1

    # Training
    n_epochs       : int   = 150
    batch_size     : int   = 1
    lr             : float = 3e-4
    weight_decay   : float = 1e-5
    warmup_epochs  : int   = 5
    clip_grad_norm : float = 1.0
    use_amp        : bool  = True

    # Loss weights
    lambda_sw      : float = 1.0
    lambda_dvh     : float = 0.5
    lambda_grad    : float = 0.1
    lambda_dvc     : float = 0.3
    lambda_ds      : float = 0.4

    # Data
    volume_size    : Tuple = (96, 128, 128)
    rx_dose_gy     : float = 60.0
    num_workers    : int   = 4

    # Output
    output_dir     : str   = "outputs"
    checkpoint_dir : str   = "checkpoints"
    save_epoch_freq: int   = 10
    log_step_freq  : int   = 20
    val_dvh_freq   : int   = 5    # hitung DVH setiap N epoch (berat)


# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────

def compute_dose_metrics(
    pred_gy  : np.ndarray,   # (D, H, W) dalam Gy
    true_gy  : np.ndarray,   # (D, H, W) dalam Gy
    body_mask: Optional[np.ndarray] = None,
    rx_dose  : float = 60.0,
) -> Dict[str, float]:
    """Metrik evaluasi dosis komprehensif."""
    if body_mask is not None:
        mask = body_mask.astype(bool)
        p = pred_gy[mask]
        t = true_gy[mask]
    else:
        p = pred_gy.flatten()
        t = true_gy.flatten()

    mae   = float(np.mean(np.abs(p - t)))
    mse   = float(np.mean((p - t) ** 2))
    rmse  = float(np.sqrt(mse))
    psnr  = float(20 * np.log10(rx_dose / (rmse + 1e-8)))

    # DVH D95 error pada body
    d95_pred = float(np.percentile(p, 5))   # D95 = nilai yang 95% volume ≥
    d95_true = float(np.percentile(t, 5))
    d95_err  = abs(d95_pred - d95_true)

    # Dmax error
    dmax_err = abs(float(p.max()) - float(t.max()))

    return {
        "MAE_Gy"   : mae,
        "RMSE_Gy"  : rmse,
        "PSNR_dB"  : psnr,
        "D95_err_Gy": d95_err,
        "Dmax_err_Gy": dmax_err,
    }


# ──────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────

class DoseUNetTrainer:

    def __init__(self, cfg: TrainingConfig, device: Optional[torch.device] = None):
        self.cfg    = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n[Trainer] Device: {self.device}")

        os.makedirs(cfg.output_dir,     exist_ok=True)
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)

        self._build_model()
        self._build_loss()
        self._build_optimizer()

        self.scaler      = GradScaler() if (cfg.use_amp and self.device.type == "cuda") else None
        self.writer      = SummaryWriter(log_dir=os.path.join(cfg.output_dir, "tensorboard"))
        self.global_step = 0
        self.best_mae    = float("inf")

    # ── Setup ─────────────────────────────────────────────────

    def _build_model(self):
        cfg = self.cfg
        self.model = DoseUNet3D(
            in_channels     = cfg.in_channels,
            base_filters    = cfg.base_filters,
            depth           = cfg.depth,
            trilinear       = cfg.trilinear,
            deep_supervision= cfg.deep_supervision,
            dropout_p       = cfg.dropout_p,
        ).to(self.device)
        print(f"[Model] Parameters: {self.model.count_parameters():,}")

    def _build_loss(self):
        cfg = self.cfg
        self.criterion = DosePredictionLoss(
            lambda_sw    = cfg.lambda_sw,
            lambda_dvh   = cfg.lambda_dvh,
            lambda_grad  = cfg.lambda_grad,
            lambda_dvc   = cfg.lambda_dvc,
            lambda_ds    = cfg.lambda_ds,
            rx_dose_gy   = cfg.rx_dose_gy,
        )

    def _build_optimizer(self):
        cfg = self.cfg
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr           = cfg.lr,
            weight_decay = cfg.weight_decay,
            betas        = (0.9, 0.999),
        )
        # Cosine Annealing dengan warm restart
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=50, T_mult=1, eta_min=1e-6,
        )

    # ── Training step ─────────────────────────────────────────

    def _train_step(self, batch: Dict) -> Dict:
        x      = batch["input"].to(self.device)   # (B, 9, D, H, W)
        dose   = batch["dose"].to(self.device)    # (B, 1, D, H, W)
        masks  = {k: v.to(self.device) for k, v in batch["masks"].items()}

        self.optimizer.zero_grad()

        if self.scaler is not None:
            with autocast():
                outputs = self.model(x)
                loss, loss_dict = self.criterion(outputs, dose, masks)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            outputs = self.model(x)
            loss, loss_dict = self.criterion(outputs, dose, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad_norm)
            self.optimizer.step()

        return loss_dict

    # ── Training epoch ────────────────────────────────────────

    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict:
        self.model.train()
        epoch_losses = {}
        t0 = time.time()

        for step, batch in enumerate(loader):
            loss_dict = self._train_step(batch)

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v

            if self.global_step % self.cfg.log_step_freq == 0:
                for k, v in loss_dict.items():
                    self.writer.add_scalar(f"Train/{k}", v, self.global_step)
                self.writer.add_scalar("Train/lr",
                    self.optimizer.param_groups[0]["lr"], self.global_step)

            self.global_step += 1

        n   = len(loader)
        avg = {k: v / n for k, v in epoch_losses.items()}
        dt  = time.time() - t0

        print(
            f"Epoch [{epoch:03d}] "
            f"Total: {avg.get('total', 0):.4f} | "
            f"SW: {avg.get('weighted_total', 0):.4f} | "
            f"DVH: {avg.get('dvh_total', 0):.4f} | "
            f"Grad: {avg.get('grad_loss', 0):.4f} | "
            f"DVC: {avg.get('dvc_total', 0):.4f} | "
            f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
            f"Time: {dt:.1f}s"
        )

        for k, v in avg.items():
            self.writer.add_scalar(f"EpochTrain/{k}", v, epoch)

        return avg

    # ── Validation ────────────────────────────────────────────

    @torch.no_grad()
    def validate(self, loader: DataLoader, epoch: int, compute_dvh: bool = False) -> Dict:
        self.model.eval()
        all_metrics = []
        dvh_errors  = {"PTV_D95": [], "Lung_MLD": []}

        for batch in loader:
            x      = batch["input"].to(self.device)
            dose   = batch["dose"].to(self.device)
            masks  = {k: v.to(self.device) for k, v in batch["masks"].items()}
            rx     = float(batch["rx_dose"][0])

            pred = self.model(x)  # (1, 1, D, H, W)

            # Convert ke Gy
            pred_gy = denormalize_dose(pred.squeeze().cpu().numpy(), rx)
            true_gy = denormalize_dose(dose.squeeze().cpu().numpy(), rx)

            body_mask_np = None
            if "Body" in batch["masks"]:
                body_mask_np = batch["masks"]["Body"].squeeze().cpu().numpy().astype(bool)

            m = compute_dose_metrics(pred_gy, true_gy, body_mask_np, rx)
            all_metrics.append(m)

            # DVH metrics (heavy, hitung setiap val_dvh_freq epoch)
            if compute_dvh:
                np_masks = {
                    k: v.squeeze().cpu().numpy().astype(bool)
                    for k, v in batch["masks"].items()
                }
                dvh_calc_pred = DVHCalculator(pred_gy, np_masks, rx)
                dvh_calc_true = DVHCalculator(true_gy, np_masks, rx)

                if "PTV" in np_masks:
                    d95_pred = dvh_calc_pred.get_metrics("PTV").get("D95", 0)
                    d95_true = dvh_calc_true.get_metrics("PTV").get("D95", 0)
                    dvh_errors["PTV_D95"].append(abs(d95_pred - d95_true))

                mld_pred = dvh_calc_pred.mean_lung_dose()
                mld_true = dvh_calc_true.mean_lung_dose()
                if not (np.isnan(mld_pred) or np.isnan(mld_true)):
                    dvh_errors["Lung_MLD"].append(abs(mld_pred - mld_true))

        # Agregasi
        avg = {}
        for k in all_metrics[0].keys():
            avg[k] = float(np.mean([m[k] for m in all_metrics]))

        if compute_dvh and dvh_errors["PTV_D95"]:
            avg["PTV_D95_err_Gy"] = float(np.mean(dvh_errors["PTV_D95"]))
            avg["Lung_MLD_err_Gy"]= float(np.mean(dvh_errors["Lung_MLD"]))

        print(
            f"  [Val] MAE: {avg['MAE_Gy']:.3f} Gy | "
            f"RMSE: {avg['RMSE_Gy']:.3f} Gy | "
            f"PSNR: {avg['PSNR_dB']:.2f} dB | "
            f"D95err: {avg['D95_err_Gy']:.3f} Gy"
            + (f" | PTV_D95err: {avg.get('PTV_D95_err_Gy', -1):.3f} Gy"
               if compute_dvh and "PTV_D95_err_Gy" in avg else "")
        )

        for k, v in avg.items():
            self.writer.add_scalar(f"Val/{k}", v, epoch)

        return avg

    # ── Checkpoint ────────────────────────────────────────────

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        ckpt = {
            "epoch"      : epoch,
            "model"      : self.model.state_dict(),
            "optimizer"  : self.optimizer.state_dict(),
            "scheduler"  : self.scheduler.state_dict(),
            "global_step": self.global_step,
            "metrics"    : metrics,
            "config"     : self.cfg.__dict__ if hasattr(self.cfg, "__dict__") else {},
        }
        path = os.path.join(self.cfg.checkpoint_dir, f"epoch_{epoch:04d}.pth")
        torch.save(ckpt, path)
        if is_best:
            best_path = os.path.join(self.cfg.checkpoint_dir, "best_model.pth")
            torch.save(ckpt, best_path)
            print(f"  ★ New best model! MAE: {metrics.get('MAE_Gy', 0):.3f} Gy → {best_path}")
        else:
            print(f"  [Ckpt] Saved: {path}")

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.global_step = ckpt.get("global_step", 0)
        epoch = ckpt["epoch"]
        print(f"  [Ckpt] Loaded: {path} (epoch {epoch})")
        return epoch

    # ── Full training ─────────────────────────────────────────

    def train(
        self,
        train_loader: DataLoader,
        val_loader  : Optional[DataLoader] = None,
        resume_path : Optional[str]        = None,
    ):
        cfg         = self.cfg
        start_epoch = 1

        if resume_path:
            start_epoch = self.load_checkpoint(resume_path) + 1

        print(f"\n{'='*65}")
        print(f"  3D U-Net: Prediksi Dosis Paru-paru IMRT/VMAT")
        print(f"  Epochs: {cfg.n_epochs} | LR: {cfg.lr} | Device: {self.device}")
        print(f"  λ_sw={cfg.lambda_sw} | λ_dvh={cfg.lambda_dvh} | λ_dvc={cfg.lambda_dvc}")
        print(f"{'='*65}\n")

        for epoch in range(start_epoch, cfg.n_epochs + 1):
            self.train_epoch(train_loader, epoch)
            self.scheduler.step()

            val_metrics = {}
            if val_loader is not None:
                compute_dvh = (epoch % cfg.val_dvh_freq == 0)
                val_metrics = self.validate(val_loader, epoch, compute_dvh=compute_dvh)

                mae = val_metrics.get("MAE_Gy", float("inf"))
                is_best = mae < self.best_mae
                if is_best:
                    self.best_mae = mae

                if epoch % cfg.save_epoch_freq == 0 or is_best:
                    self.save_checkpoint(epoch, val_metrics, is_best=is_best)

        self.save_checkpoint(cfg.n_epochs, val_metrics)
        self.writer.close()
        print(f"\n[Done] Training selesai. Best MAE: {self.best_mae:.3f} Gy")


# ──────────────────────────────────────────────────────────────
# Full Evaluation with DVH Report
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_patient(
    model       : DoseUNet3D,
    batch       : Dict,
    output_dir  : str,
    patient_id  : str,
    device      : torch.device,
):
    """Evaluasi lengkap satu pasien: DVH, metrics, constraint check, visualisasi."""
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    x      = batch["input"].unsqueeze(0).to(device)
    rx     = float(batch["rx_dose"])
    np_masks = {k: v.squeeze().cpu().numpy().astype(bool) for k, v in batch["masks"].items()}

    pred      = model.predict(x)
    pred_gy   = denormalize_dose(pred.squeeze().cpu().numpy(), rx)
    true_gy   = denormalize_dose(batch["dose"].squeeze().cpu().numpy(), rx)
    ct_np     = batch["input"][0].cpu().numpy()  # (1, D, H, W) → take CT channel

    # ── DVH calculation ───────────────────────────────────────
    dvh_pred = DVHCalculator(pred_gy,  np_masks, rx)
    dvh_true = DVHCalculator(true_gy,  np_masks, rx)

    dvhs_pred = dvh_pred.compute_all_dvhs()
    dvhs_true = dvh_true.compute_all_dvhs()

    # Metrics
    metrics_pred = dvh_pred.get_all_metrics()
    metrics_true = dvh_true.get_all_metrics()
    constraints  = dvh_pred.check_constraints()

    # Gamma analysis
    gamma = dvh_pred.gamma_analysis(true_gy, pred_gy, dta_mm=3.0, dose_diff_pct=3.0)

    # Plan indices
    ci = dvh_pred.conformity_index()
    hi = dvh_pred.homogeneity_index()
    gi = dvh_pred.gradient_index()
    mld = dvh_pred.mean_lung_dose()

    # ── Save DVH plot ──────────────────────────────────────────
    DVHPlotter.plot_dvh(
        dvh_data      = dvhs_true,
        rx_dose       = rx,
        title         = f"DVH — {patient_id} (GT vs Predicted)",
        save_path     = os.path.join(output_dir, f"{patient_id}_dvh.png"),
        pred_dvh_data = dvhs_pred,
    )

    # ── Save dose map visualisasi ──────────────────────────────
    ct_slice   = ct_np[0, ct_np.shape[1] // 2]  # tengah axial
    dose_slice = true_gy[true_gy.shape[0] // 2]
    pred_slice = pred_gy[pred_gy.shape[0] // 2]
    masks_2d   = {k: v[v.shape[0] // 2] for k, v in np_masks.items()}

    DVHPlotter.plot_dose_map(
        ct_slice   = ct_slice,
        dose_slice = dose_slice,
        pred_slice = pred_slice,
        masks_slice= masks_2d,
        rx_dose    = rx,
        save_path  = os.path.join(output_dir, f"{patient_id}_dose_map.png"),
    )

    # ── Print constraint table ─────────────────────────────────
    constraint_report = DVHPlotter.print_constraint_table(constraints)

    # ── Save JSON report ──────────────────────────────────────
    report = {
        "patient"     : patient_id,
        "rx_dose_gy"  : rx,
        "plan_indices": {
            "CI": ci, "HI": hi, "GI": gi, "MLD_Gy": mld,
        },
        "gamma"       : gamma,
        "constraints" : {
            struct: {m: {"value": round(v["value"], 3), "limit": v["limit"], "pass": v["pass"]}
                     for m, v in data.items()}
            for struct, data in constraints.items()
        },
        "metrics_predicted": {
            k: {m: round(v, 3) for m, v in vals.items() if isinstance(v, float)}
            for k, vals in metrics_pred.items()
        },
        "metrics_groundtruth": {
            k: {m: round(v, 3) for m, v in vals.items() if isinstance(v, float)}
            for k, vals in metrics_true.items()
        },
    }

    json_path = os.path.join(output_dir, f"{patient_id}_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[Eval] {patient_id}: CI={ci:.3f} | HI={hi:.3f} | MLD={mld:.1f}Gy | "
          f"γ pass={gamma['gamma_pass_rate']:.1f}%")
    print(f"[Eval] Reports → {output_dir}/")

    return report
