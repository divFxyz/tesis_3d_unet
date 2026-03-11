"""
train.py — Entry Point Training & Evaluasi
==========================================
Penggunaan:

  # Demo cepat (data sintetis, tanpa data nyata):
  python train.py --synthetic --n_epochs 10 --batch_size 2

  # Training dengan data nyata:
  python train.py --data_root ./data --n_epochs 150 --batch_size 1

  # Evaluasi satu pasien dari checkpoint:
  python train.py --eval --checkpoint checkpoints/best_model.pth --data_root ./data

  # Lanjut training:
  python train.py --data_root ./data --resume checkpoints/epoch_0050.pth
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader

from models  import DoseUNet3D
from trainer import DoseUNetTrainer, TrainingConfig, evaluate_patient
from dataset import (
    LungDoseDataset, SyntheticLungDoseDataset,
    create_dataloaders, dose_collate_fn
)


def parse_args():
    p = argparse.ArgumentParser(description="3D U-Net Dose Prediction — Lung IMRT/VMAT")

    # Mode
    p.add_argument("--synthetic",  action="store_true",
                   help="Demo menggunakan dataset sintetis")
    p.add_argument("--eval",       action="store_true",
                   help="Mode evaluasi saja (perlu --checkpoint)")

    # Data
    p.add_argument("--data_root",  type=str, default="./data")
    p.add_argument("--vol_d",      type=int, default=96,  help="Depth volume")
    p.add_argument("--vol_h",      type=int, default=128, help="Height volume")
    p.add_argument("--vol_w",      type=int, default=128, help="Width volume")
    p.add_argument("--num_workers",type=int, default=4)

    # Model
    p.add_argument("--base_filters",    type=int,   default=32)
    p.add_argument("--depth",           type=int,   default=4)
    p.add_argument("--no_deep_sup",     action="store_true")
    p.add_argument("--dropout",         type=float, default=0.1)

    # Training
    p.add_argument("--n_epochs",   type=int,   default=150)
    p.add_argument("--batch_size", type=int,   default=1)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--rx_dose",    type=float, default=60.0, help="Prescribed dose (Gy)")
    p.add_argument("--no_amp",     action="store_true", help="Nonaktifkan AMP")

    # Loss
    p.add_argument("--lambda_sw",   type=float, default=1.0)
    p.add_argument("--lambda_dvh",  type=float, default=0.5)
    p.add_argument("--lambda_grad", type=float, default=0.1)
    p.add_argument("--lambda_dvc",  type=float, default=0.3)
    p.add_argument("--lambda_ds",   type=float, default=0.4)

    # Output
    p.add_argument("--output_dir",      type=str, default="outputs")
    p.add_argument("--checkpoint_dir",  type=str, default="checkpoints")
    p.add_argument("--save_freq",       type=int, default=10)
    p.add_argument("--resume",          type=str, default="")
    p.add_argument("--checkpoint",      type=str, default="",
                   help="Checkpoint untuk mode eval")

    return p.parse_args()


def build_config(args) -> TrainingConfig:
    cfg = TrainingConfig()
    cfg.base_filters     = args.base_filters
    cfg.depth            = args.depth
    cfg.deep_supervision = not args.no_deep_sup
    cfg.dropout_p        = args.dropout
    cfg.n_epochs         = args.n_epochs
    cfg.batch_size       = args.batch_size
    cfg.lr               = args.lr
    cfg.use_amp          = not args.no_amp
    cfg.rx_dose_gy       = args.rx_dose
    cfg.volume_size      = (args.vol_d, args.vol_h, args.vol_w)
    cfg.num_workers      = args.num_workers
    cfg.lambda_sw        = args.lambda_sw
    cfg.lambda_dvh       = args.lambda_dvh
    cfg.lambda_grad      = args.lambda_grad
    cfg.lambda_dvc       = args.lambda_dvc
    cfg.lambda_ds        = args.lambda_ds
    cfg.output_dir       = args.output_dir
    cfg.checkpoint_dir   = args.checkpoint_dir
    cfg.save_epoch_freq  = args.save_freq
    return cfg


def main():
    args   = parse_args()
    cfg    = build_config(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nPyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | {device}")

    vol_size = cfg.volume_size

    # ── Mode Evaluasi ─────────────────────────────────────────
    if args.eval:
        assert args.checkpoint, "Perlu --checkpoint untuk mode eval"

        model = DoseUNet3D(
            in_channels     = 9,
            base_filters    = cfg.base_filters,
            depth           = cfg.depth,
            deep_supervision= False,
            dropout_p       = 0.0,
        ).to(device)

        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[Eval] Model loaded: {args.checkpoint}")

        if args.synthetic:
            from dataset import SyntheticLungDoseDataset
            test_ds = SyntheticLungDoseDataset(n_samples=10, volume_size=vol_size, rx_dose=args.rx_dose)
        else:
            test_ds = LungDoseDataset(args.data_root, "test", vol_size, augment=False, rx_dose=args.rx_dose)

        for i in range(min(5, len(test_ds))):
            batch = test_ds[i]
            evaluate_patient(
                model       = model,
                batch       = batch,
                output_dir  = os.path.join(args.output_dir, "eval"),
                patient_id  = batch["patient"],
                device      = device,
            )
        return

    # ── Mode Training ─────────────────────────────────────────
    if args.synthetic:
        print("\n[Data] Menggunakan dataset SINTETIS")
        n_train, n_val = 200, 40
        if args.n_epochs > 20:
            print("  Tip: untuk demo gunakan --n_epochs 10 --batch_size 2")

        train_ds = SyntheticLungDoseDataset(n_train, vol_size, args.rx_dose)
        val_ds   = SyntheticLungDoseDataset(n_val,   vol_size, args.rx_dose)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True,  num_workers=0,
                                  collate_fn=dose_collate_fn)
        val_loader   = DataLoader(val_ds,   batch_size=1,
                                  shuffle=False, num_workers=0,
                                  collate_fn=dose_collate_fn)
    else:
        print(f"\n[Data] Dataset dari: {args.data_root}")
        train_loader, val_loader = create_dataloaders(
            root        = args.data_root,
            volume_size = vol_size,
            batch_size  = args.batch_size,
            num_workers = args.num_workers,
            rx_dose     = args.rx_dose,
        )

    trainer = DoseUNetTrainer(cfg, device=device)
    trainer.train(
        train_loader = train_loader,
        val_loader   = val_loader,
        resume_path  = args.resume if args.resume else None,
    )


if __name__ == "__main__":
    main()
