"""
dataset.py — Dataset Paru-paru IMRT/VMAT untuk Prediksi Dosis
=============================================================
Input yang dibutuhkan per pasien:
  - CT volume   (.npy atau .nii)
  - Dose volume (.npy atau .nii) — dalam Gy
  - Mask per struktur: PTV, Lung_L, Lung_R, Heart, Esophagus, SpinalCord, Body
  - (Opsional) Beam configuration: gantry angles, collimator, MU weights

Struktur direktori:
  root/
    patient_001/
      ct.npy              ← CT (D, H, W) dalam HU
      dose.npy            ← dose (D, H, W) dalam Gy
      mask_PTV.npy        ← binary mask
      mask_Lung_L.npy
      mask_Lung_R.npy
      mask_Heart.npy
      mask_Esophagus.npy
      mask_SpinalCord.npy
      mask_Body.npy
      beams.json          ← (opsional) {"gantry_angles": [0, 72, 144, 216, 288], "rx_dose": 60}
    patient_002/
      ...
"""

import os
import json
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

STRUCTURES    = ["PTV", "Lung_L", "Lung_R", "Heart", "Esophagus", "SpinalCord", "Body"]
HU_MIN, HU_MAX = -1000.0, 3000.0
DEFAULT_RX_DOSE = 60.0      # Gy
DEFAULT_VOL     = (96, 128, 128)   # (D, H, W) setelah resize


# ──────────────────────────────────────────────────────────────
# Normalization
# ──────────────────────────────────────────────────────────────

def normalize_ct(ct: np.ndarray) -> np.ndarray:
    """Clip + normalize CT HU ke [-1, 1]."""
    ct = np.clip(ct, HU_MIN, HU_MAX)
    ct = (ct - HU_MIN) / (HU_MAX - HU_MIN) * 2.0 - 1.0
    return ct.astype(np.float32)


def normalize_dose(dose: np.ndarray, rx_dose: float) -> np.ndarray:
    """
    Normalisasi dosis ke fraksi Rx (0 = tidak ada dosis, 1.0 = Rx dose).
    Hotspot (> Rx) tetap dipertahankan sebagai nilai > 1.0.
    """
    return (dose / rx_dose).astype(np.float32)


def denormalize_dose(dose_norm: np.ndarray, rx_dose: float) -> np.ndarray:
    """Kembalikan ke nilai Gy."""
    return dose_norm * rx_dose


# ──────────────────────────────────────────────────────────────
# Beam Density Map Generator
# ──────────────────────────────────────────────────────────────

def generate_beam_map(
    gantry_angles : List[float],
    volume_shape  : Tuple[int, int, int],
    isocenter     : Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """
    Membuat simple beam density map berdasarkan gantry angles.
    Output: (D, H, W) float32 dalam [0, 1]
    """
    D, H, W = volume_shape
    density = np.zeros((D, H, W), dtype=np.float32)
    iz = isocenter[0] if isocenter else D // 2
    iy = isocenter[1] if isocenter else H // 2
    ix = isocenter[2] if isocenter else W // 2

    for angle_deg in gantry_angles:
        angle_rad = np.deg2rad(angle_deg)
        dx = np.sin(angle_rad)
        dy = -np.cos(angle_rad)

        t_range = max(D, H, W)
        for t in np.linspace(-t_range, t_range, 600):
            vx = int(round(ix + t * dx))
            vy = int(round(iy + t * dy))
            vz = iz
            if 0 <= vx < W and 0 <= vy < H and 0 <= vz < D:
                density[vz, vy, vx] += 1.0

    if density.max() > 0:
        density /= density.max()
    return density


# ──────────────────────────────────────────────────────────────
# Augmentation
# ──────────────────────────────────────────────────────────────

def augment_3d(
    ct        : torch.Tensor,   # (1, D, H, W)
    dose      : torch.Tensor,   # (1, D, H, W)
    masks     : Dict[str, torch.Tensor],  # {str: (1, D, H, W)}
    beam_map  : torch.Tensor,   # (1, D, H, W)
    p_flip    : float = 0.5,
    p_rotate  : float = 0.3,
    p_noise   : float = 0.5,
    p_scale   : float = 0.3,
) -> Tuple:
    """Augmentasi geometri 3D (flip, rotasi) + intensitas (noise, gamma CT)."""

    # Random LR flip (axial)
    if random.random() < p_flip:
        ct       = ct.flip(-1)
        dose     = dose.flip(-1)
        beam_map = beam_map.flip(-1)
        masks    = {k: v.flip(-1) for k, v in masks.items()}

    # Random AP flip
    if random.random() < p_flip * 0.5:
        ct       = ct.flip(-2)
        dose     = dose.flip(-2)
        beam_map = beam_map.flip(-2)
        masks    = {k: v.flip(-2) for k, v in masks.items()}

    # Random Gaussian noise pada CT (simulasi CBCT noise)
    if random.random() < p_noise:
        noise = torch.randn_like(ct) * random.uniform(0.01, 0.04)
        ct    = torch.clamp(ct + noise, -1.0, 1.0)

    # Random CT intensity scaling (simulasi variasi scanner)
    if random.random() < p_scale:
        scale = random.uniform(0.95, 1.05)
        ct    = torch.clamp(ct * scale, -1.0, 1.0)

    return ct, dose, masks, beam_map


# ──────────────────────────────────────────────────────────────
# Main Dataset
# ──────────────────────────────────────────────────────────────

class LungDoseDataset(Dataset):
    """
    Dataset untuk prediksi dosis paru-paru IMRT/VMAT.

    Setiap sample menghasilkan:
        "input"   : (B, 9, D, H, W) — CT + 7 mask + beam map
        "dose"    : (B, 1, D, H, W) — dose ground truth (dinormalisasi)
        "masks"   : dict {struct: (B, 1, D, H, W)}
        "rx_dose" : prescribed dose (Gy)
        "patient" : patient ID string
    """

    def __init__(
        self,
        root       : str,
        phase      : str   = "train",
        volume_size: Tuple = DEFAULT_VOL,
        augment    : bool  = True,
        rx_dose    : float = DEFAULT_RX_DOSE,
        use_beam_map: bool = True,
    ):
        super().__init__()
        self.root        = Path(root)
        self.phase       = phase
        self.volume_size = volume_size
        self.augment     = augment and (phase == "train")
        self.rx_dose     = rx_dose
        self.use_beam_map = use_beam_map

        self.patients = self._find_patients()
        print(f"[Dataset/{phase}] {len(self.patients)} pasien ditemukan di {root}")

    def _find_patients(self) -> List[Path]:
        """Cari semua subdirektori pasien yang memiliki CT + dose."""
        patients = []
        for d in sorted(self.root.iterdir()):
            if d.is_dir() and (d / "ct.npy").exists() and (d / "dose.npy").exists():
                patients.append(d)
        return patients

    def __len__(self) -> int:
        return len(self.patients)

    def _load_volume(self, path: Path) -> np.ndarray:
        ext = path.suffix.lower()
        if ext == ".npy":
            return np.load(str(path)).astype(np.float32)
        elif ext in (".nii", ".gz"):
            try:
                import nibabel as nib
                return np.asarray(nib.load(str(path)).dataobj).astype(np.float32)
            except ImportError:
                raise ImportError("pip install nibabel untuk membaca .nii")
        else:
            raise ValueError(f"Format tidak didukung: {ext}")

    def _resize(self, vol: np.ndarray, is_mask: bool = False) -> torch.Tensor:
        """Resize ke target volume_size menggunakan trilinear / nearest."""
        t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0).float()
        mode = "nearest" if is_mask else "trilinear"
        align = False if is_mask else False
        t = F.interpolate(t, size=self.volume_size, mode=mode, align_corners=None if is_mask else False)
        return t.squeeze(0)  # (1, D, H, W)

    def __getitem__(self, idx: int) -> Dict:
        pat_dir = self.patients[idx]

        # ── Load CT ──────────────────────────────────────────
        ct_raw   = self._load_volume(pat_dir / "ct.npy")
        ct_norm  = normalize_ct(ct_raw)
        ct_t     = self._resize(ct_norm)           # (1, D, H, W)

        # ── Load Dose ─────────────────────────────────────────
        dose_raw  = self._load_volume(pat_dir / "dose.npy")

        # Coba baca rx_dose dari beams.json
        rx_dose = self.rx_dose
        gantry_angles = [0, 72, 144, 216, 288]   # default 5-field IMRT
        beams_file = pat_dir / "beams.json"
        if beams_file.exists():
            with open(beams_file) as f:
                beams = json.load(f)
                rx_dose = float(beams.get("rx_dose", self.rx_dose))
                gantry_angles = beams.get("gantry_angles", gantry_angles)

        dose_norm = normalize_dose(dose_raw, rx_dose)
        dose_t    = self._resize(dose_norm)        # (1, D, H, W)

        # ── Load Masks ────────────────────────────────────────
        masks = {}
        mask_tensors = {}
        for struct in STRUCTURES:
            mask_path = pat_dir / f"mask_{struct}.npy"
            if mask_path.exists():
                m = self._load_volume(mask_path)
                masks[struct]        = (m > 0.5).astype(np.float32)
                mask_tensors[struct] = self._resize(masks[struct], is_mask=True)
            else:
                mask_tensors[struct] = torch.zeros(1, *self.volume_size)

        # ── Beam Map ──────────────────────────────────────────
        if self.use_beam_map:
            beam_np  = generate_beam_map(gantry_angles, self.volume_size)
            beam_t   = torch.from_numpy(beam_np).unsqueeze(0).float()  # (1, D, H, W)
        else:
            beam_t   = torch.zeros(1, *self.volume_size)

        # ── Augmentation ──────────────────────────────────────
        if self.augment:
            ct_t, dose_t, mask_tensors, beam_t = augment_3d(
                ct_t, dose_t, mask_tensors, beam_t
            )

        # ── Stack input channels ───────────────────────────────
        # Channel order: CT, PTV, Lung_L, Lung_R, Heart, Esophagus, SpinalCord, Body, Beam
        channel_order = ["PTV", "Lung_L", "Lung_R", "Heart", "Esophagus", "SpinalCord", "Body"]
        input_tensor  = torch.cat(
            [ct_t] + [mask_tensors[s] for s in channel_order] + [beam_t],
            dim=0,
        )  # (9, D, H, W)

        return {
            "input"   : input_tensor,                    # (9, D, H, W)
            "dose"    : dose_t,                          # (1, D, H, W)
            "masks"   : mask_tensors,                    # dict {str: (1, D, H, W)}
            "rx_dose" : rx_dose,
            "patient" : pat_dir.name,
        }


# ──────────────────────────────────────────────────────────────
# Collate function (untuk handle variabel mask dict di DataLoader)
# ──────────────────────────────────────────────────────────────

def dose_collate_fn(batch: List[Dict]) -> Dict:
    inputs   = torch.stack([b["input"]  for b in batch])  # (B, 9, D, H, W)
    doses    = torch.stack([b["dose"]   for b in batch])  # (B, 1, D, H, W)
    rx_doses = torch.tensor([b["rx_dose"] for b in batch])
    patients = [b["patient"] for b in batch]

    masks = {}
    for struct in STRUCTURES:
        if struct in batch[0]["masks"]:
            masks[struct] = torch.stack([b["masks"][struct] for b in batch])  # (B, 1, D, H, W)

    return {
        "input"   : inputs,
        "dose"    : doses,
        "masks"   : masks,
        "rx_dose" : rx_doses,
        "patient" : patients,
    }


def create_dataloaders(
    root        : str,
    volume_size : Tuple = DEFAULT_VOL,
    batch_size  : int   = 1,
    num_workers : int   = 4,
    train_ratio : float = 0.8,
    rx_dose     : float = DEFAULT_RX_DOSE,
) -> Tuple[DataLoader, DataLoader]:
    """Train/val split dari satu direktori."""
    train_ds = LungDoseDataset(root, "train", volume_size, augment=True,  rx_dose=rx_dose)
    val_ds   = LungDoseDataset(root, "val",   volume_size, augment=False, rx_dose=rx_dose)

    train_loader = DataLoader(train_ds, batch_size=batch_size,  shuffle=True,
                              num_workers=num_workers, collate_fn=dose_collate_fn,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              num_workers=num_workers, collate_fn=dose_collate_fn,
                              pin_memory=True)
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────
# Synthetic Dataset (demo tanpa data nyata)
# ──────────────────────────────────────────────────────────────

class SyntheticLungDoseDataset(Dataset):
    """
    Dataset sintetis untuk demo / unit test.
    Mensimulasikan distribusi dosis fisika IMRT realistis
    (Gaussian spread dari isocenter di PTV).
    """

    def __init__(
        self,
        n_samples   : int   = 100,
        volume_size : Tuple = (64, 96, 96),
        rx_dose     : float = 60.0,
    ):
        self.n          = n_samples
        self.size       = volume_size
        self.rx_dose    = rx_dose

    def __len__(self): return self.n

    def __getitem__(self, idx):
        D, H, W = self.size
        rng = np.random.RandomState(idx)

        # ── Buat CT ───────────────────────────────────────────
        ct = rng.randn(D, H, W).astype(np.float32) * 0.1
        # Simulasi tulang iga (ring di slice tengah)
        for s in range(D):
            for r in [H//4, 3*H//4]:
                ct[s, r-2:r+2, :] += 0.6

        # ── Buat Masks ────────────────────────────────────────
        cy, cx = H//2, W//2
        cz     = D//2
        y_g, x_g = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        z_g = np.arange(D)[:, None, None] * np.ones((D, H, W))

        def ellipsoid(z0, y0, x0, rz, ry, rx):
            return (
                ((z_g - z0)/rz)**2 +
                ((y_g[None,:,:] - y0)/ry)**2 +
                ((x_g[None,:,:] - x0)/rx)**2
            ) < 1.0

        ptv_mask   = ellipsoid(cz, cy + rng.randint(-5, 5),
                               cx + rng.randint(-5, 5), D//6, H//8, W//8)
        lung_l     = ellipsoid(cz, cy, cx - W//4, D//3, H//4, W//5)
        lung_r     = ellipsoid(cz, cy, cx + W//4, D//3, H//4, W//5)
        heart      = ellipsoid(cz, cy + H//6, cx - W//8, D//5, H//6, W//7)
        esophagus  = ellipsoid(cz, cy + H//4, cx, D//2, H//20, W//20)
        spinal     = ellipsoid(cz, cy + H//3, cx, D//2, H//20, W//20)
        body       = ellipsoid(cz, cy, cx, D//2 + 2, H//2 + 2, W//2 + 2)

        # ── Simulasi Dosis (Gaussian dari isocenter) ──────────
        sig_z, sig_y, sig_x = D // 5, H // 6, W // 6
        dose = np.exp(
            -((z_g - cz)**2 / (2*sig_z**2) +
              (y_g[None,:,:] - cy)**2 / (2*sig_y**2) +
              (x_g[None,:,:] - cx)**2 / (2*sig_x**2))
        )
        dose = dose * self.rx_dose * 1.05   # sedikit hotspot

        # ── Normalisasi ───────────────────────────────────────
        ct_norm   = normalize_ct(ct)
        dose_norm = normalize_dose(dose, self.rx_dose)

        # ── Beam map ─────────────────────────────────────────
        angles = [0, 72, 144, 216, 288]
        beam   = generate_beam_map(angles, self.size)

        def to_t(a, is_mask=False):
            t = torch.from_numpy(a.astype(np.float32)).unsqueeze(0)
            return t

        masks = {
            "PTV"       : to_t(ptv_mask.astype(np.float32)),
            "Lung_L"    : to_t(lung_l.astype(np.float32)),
            "Lung_R"    : to_t(lung_r.astype(np.float32)),
            "Heart"     : to_t(heart.astype(np.float32)),
            "Esophagus" : to_t(esophagus.astype(np.float32)),
            "SpinalCord": to_t(spinal.astype(np.float32)),
            "Body"      : to_t(body.astype(np.float32)),
        }

        channel_order = ["PTV","Lung_L","Lung_R","Heart","Esophagus","SpinalCord","Body"]
        input_t = torch.cat(
            [to_t(ct_norm)] + [masks[s] for s in channel_order] + [to_t(beam)],
            dim=0,
        )  # (9, D, H, W)

        return {
            "input"  : input_t,
            "dose"   : to_t(dose_norm),
            "masks"  : masks,
            "rx_dose": self.rx_dose,
            "patient": f"synth_{idx:04d}",
        }
