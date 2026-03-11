# 3D U-Net — Prediksi Dosis DVH untuk Paru-paru IMRT/VMAT

Sistem prediksi distribusi dosis 3D berbasis deep learning untuk kasus paru-paru menggunakan IMRT dan VMAT, dengan evaluasi DVH klinis lengkap.

---

## Arsitektur Model

```
Input (B, 9, D, H, W)
  │  [CT HU | PTV | Lung_L | Lung_R | Heart | Esophagus | SpinalCord | Body | Beam Map]
  │
  ├─ Encoder: ConvBlock3D + SE → DownBlock × 4
  │               │         ↓ Attention Gate
  ├─ Bottleneck: ConvBlock3D + Dropout
  │               │
  └─ Decoder: UpBlock × 4 ──► Output Conv ──► Softplus ──► Dose (Gy_norm)
             ↑ Deep Supervision Heads (ds3, ds2, ds1)

Output (B, 1, D, H, W): dose map dinormalisasi ke Rx dose
```

### Komponen Kunci

| Modul | Fungsi |
|-------|--------|
| `SEBlock3D` | Channel attention — belajar kepentingan CT vs mask OAR |
| `AttentionGate3D` | Spatial attention — fokus ke area PTV & OAR kritis |
| `Softplus output` | Menjamin dosis selalu non-negatif |
| `Deep Supervision` | Auxiliary loss di setiap decoder level |

---

## Loss Functions (Fisika Dosis)

| Loss | Bobot | Deskripsi |
|------|-------|-----------|
| `StructureWeightedLoss` | λ=1.0 | MAE+MSE dengan bobot tinggi di PTV & SpinalCord |
| `DVHLoss` | λ=0.5 | Soft DVH matching via differentiable binning |
| `DoseGradientLoss` | λ=0.1 | Pertahankan dose gradient realistis (anti-blur) |
| `DoseVolumeConstraintLoss` | λ=0.3 | Penalti langsung jika QUANTEC constraint dilanggar |
| `DeepSupervisionLoss` | λ=0.4 | Auxiliary outputs (ds3, ds2, ds1) |

---

## QUANTEC Constraints yang Dievaluasi

| Struktur | Metrik | Limit |
|----------|--------|-------|
| Paru total | MLD | ≤ 20 Gy |
| Paru total | V20Gy | ≤ 35% |
| Paru total | V5Gy | ≤ 65% |
| Heart | Dmean | ≤ 26 Gy |
| Esophagus | Dmax | ≤ 74 Gy |
| SpinalCord | Dmax | ≤ 45 Gy |
| PTV | D95 | ≥ 95% Rx |
| PTV | CI | ≤ 1.2 |
| PTV | HI | ≤ 0.2 |

---

## Instalasi

```bash
pip install torch torchvision tensorboard numpy matplotlib scipy
pip install pydicom nibabel SimpleITK  # untuk data medis
```

---

## Struktur Dataset

```
data/
  patient_001/
    ct.npy              ← CT (D, H, W) dalam HU
    dose.npy            ← dose ground truth (D, H, W) dalam Gy
    mask_PTV.npy        ← binary mask (0/1)
    mask_Lung_L.npy
    mask_Lung_R.npy
    mask_Heart.npy
    mask_Esophagus.npy
    mask_SpinalCord.npy
    mask_Body.npy
    beams.json          ← {"gantry_angles": [0,72,144,216,288], "rx_dose": 60}
  patient_002/ ...
  
  [Buat trainA/trainB/testA/testB atau pisahkan manual]
```

---

## Training

```bash
# Demo cepat (data sintetis):
python train.py --synthetic --n_epochs 10 --batch_size 2

# Training penuh dengan data nyata:
python train.py \
    --data_root ./data \
    --n_epochs 150 \
    --batch_size 1 \
    --rx_dose 60.0 \
    --vol_d 96 --vol_h 128 --vol_w 128 \
    --lambda_dvh 0.5 \
    --lambda_dvc 0.3

# Monitor:
tensorboard --logdir outputs/tensorboard

# Lanjut dari checkpoint:
python train.py --data_root ./data --resume checkpoints/epoch_0050.pth
```

---

## Evaluasi

```bash
python train.py --eval \
    --checkpoint checkpoints/best_model.pth \
    --data_root ./data

# Output:
#   outputs/eval/<patient_id>_dvh.png        ← DVH plot (GT vs Predicted)
#   outputs/eval/<patient_id>_dose_map.png   ← Axial dose colorwash
#   outputs/eval/<patient_id>_report.json    ← Laporan metrik & constraints
```

---

## Metrik Evaluasi

- **MAE (Gy)** — target < 3 Gy untuk paru IMRT
- **RMSE (Gy)** — target < 5 Gy
- **PSNR (dB)** — target > 30 dB
- **D95 error (Gy)** — target < 2 Gy
- **Gamma pass rate** — target > 95% (kriteria 3%/3mm)
- **MLD error (Gy)** — target < 1 Gy
- **PTV CI, HI** — Conformity & Homogeneity Index

---

## Referensi

- Ronneberger et al. (2015) — "U-Net: Convolutional Networks for Biomedical Image Segmentation"
- Oktay et al. (2018) — "Attention U-Net"
- Nguyen et al. (2019) — "A Feasibility Study for Predicting Optimal Radiation Therapy Dose Distributions"
- Barragán-Montero et al. (2021) — "Artificial intelligence and machine learning for medical imaging: A technology review"
- QUANTEC (2010) — "Quantitative Analyses of Normal Tissue Effects in the Clinic"
