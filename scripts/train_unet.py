#!/usr/bin/env python3
"""Train the U-Net Lite model on synthetic noisy/clean document image pairs.

Generates training data on-the-fly by adding synthetic noise to clean
document images, then trains the U-Net to recover the clean version.

Loss: L1 + SSIM (perceptually better than pure MSE).

Usage:
    python scripts/train_unet.py [--epochs 50] [--batch-size 8] [--lr 1e-3]
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.denoiser.unet_lite import UNetLite


# ---------------------------------------------------------------------------
# SSIM Loss
# ---------------------------------------------------------------------------


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Create a 1D Gaussian window."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g


class SSIMLoss(nn.Module):
    """Structural Similarity Index loss (1 - SSIM)."""

    def __init__(self, window_size: int = 11, channels: int = 3):
        super().__init__()
        self.window_size = window_size
        window_1d = _gaussian_window(window_size)
        window_2d = window_1d.unsqueeze(1) * window_1d.unsqueeze(0)
        window_2d = window_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
        self.register_buffer("window", window_2d)
        self.channels = channels

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        mu_pred = torch.nn.functional.conv2d(
            pred, self.window, padding=self.window_size // 2, groups=self.channels
        )
        mu_target = torch.nn.functional.conv2d(
            target, self.window, padding=self.window_size // 2, groups=self.channels
        )

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_cross = mu_pred * mu_target

        sigma_pred_sq = (
            torch.nn.functional.conv2d(
                pred ** 2, self.window, padding=self.window_size // 2, groups=self.channels
            )
            - mu_pred_sq
        )
        sigma_target_sq = (
            torch.nn.functional.conv2d(
                target ** 2, self.window, padding=self.window_size // 2, groups=self.channels
            )
            - mu_target_sq
        )
        sigma_cross = (
            torch.nn.functional.conv2d(
                pred * target, self.window, padding=self.window_size // 2, groups=self.channels
            )
            - mu_cross
        )

        ssim = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / (
            (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
        )
        return 1 - ssim.mean()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SyntheticNoiseDataset(Dataset):
    """Generate noisy/clean pairs from clean document images on the fly.

    If no clean images exist, generates simple synthetic documents.
    """

    def __init__(
        self,
        clean_dir: str,
        patch_size: int = 256,
        num_samples: int = 2000,
        noise_sigma_range: tuple[float, float] = (10.0, 40.0),
    ):
        self.patch_size = patch_size
        self.num_samples = num_samples
        self.noise_sigma_range = noise_sigma_range

        # Load clean images
        self.clean_images = []
        if os.path.exists(clean_dir):
            for fname in sorted(os.listdir(clean_dir)):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    img = cv2.imread(os.path.join(clean_dir, fname))
                    if img is not None:
                        self.clean_images.append(img)

        if not self.clean_images:
            print("No clean images found. Generating synthetic documents...")
            self._generate_synthetic_docs()

    def _generate_synthetic_docs(self) -> None:
        """Create simple synthetic document images for training."""
        from scripts.generate_test_images import generate_clean_document, SAMPLE_TEXTS

        for text in SAMPLE_TEXTS:
            img = generate_clean_document(text)
            self.clean_images.append(img)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Pick a random clean image
        img = self.clean_images[idx % len(self.clean_images)]
        h, w = img.shape[:2]

        # Random crop
        crop_h = min(self.patch_size, h)
        crop_w = min(self.patch_size, w)
        y = np.random.randint(0, h - crop_h + 1) if h > crop_h else 0
        x = np.random.randint(0, w - crop_w + 1) if w > crop_w else 0
        patch = img[y : y + crop_h, x : x + crop_w]

        # Pad to patch_size if needed
        if patch.shape[0] < self.patch_size or patch.shape[1] < self.patch_size:
            padded = np.full(
                (self.patch_size, self.patch_size, 3), 255, dtype=np.uint8
            )
            padded[: patch.shape[0], : patch.shape[1]] = patch
            patch = padded

        # Random augmentation
        if np.random.rand() > 0.5:
            patch = cv2.flip(patch, 1)  # horizontal flip
        if np.random.rand() > 0.5:
            patch = cv2.flip(patch, 0)  # vertical flip

        # Convert to float [0, 1]
        clean = patch.astype(np.float32) / 255.0

        # Add noise
        sigma = np.random.uniform(*self.noise_sigma_range)
        noise = np.random.normal(0, sigma / 255.0, clean.shape).astype(np.float32)
        noisy = np.clip(clean + noise, 0, 1)

        # Optionally darken to simulate low-light
        if np.random.rand() > 0.5:
            factor = np.random.uniform(0.15, 0.6)
            noisy = noisy * factor
            clean = clean * factor  # Also darken clean for consistency

        # To tensors (HWC -> CHW, BGR -> RGB)
        clean_t = torch.from_numpy(clean[:, :, ::-1].copy()).permute(2, 0, 1)
        noisy_t = torch.from_numpy(noisy[:, :, ::-1].copy()).permute(2, 0, 1)

        return noisy_t, clean_t


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(
    output_path: str = "models/unet_lite.pth",
    quantized_path: str = "models/unet_lite_int8.pth",
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-3,
    patch_size: int = 256,
    num_samples: int = 2000,
    clean_dir: str = "assets/test_images/clean",
) -> None:
    """Train the U-Net Lite denoiser.

    Args:
        output_path: Where to save trained weights.
        quantized_path: Where to save INT8 quantized weights.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        lr: Learning rate.
        patch_size: Size of training patches.
        num_samples: Number of synthetic samples per epoch.
        clean_dir: Directory with clean reference images.
    """
    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training on: {device}")

    # Model
    model = UNetLite(in_channels=3, out_channels=3, base_features=16)
    model.to(device)
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Model size: {model.model_size_mb():.1f} MB")

    # Dataset
    dataset = SyntheticNoiseDataset(
        clean_dir=clean_dir,
        patch_size=patch_size,
        num_samples=num_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Keep simple for synthetic data
        drop_last=True,
    )

    # Loss: L1 + SSIM
    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss(channels=3).to(device)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training
    print(f"\nTraining for {epochs} epochs, {len(loader)} batches/epoch...")
    best_loss = float("inf")
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for noisy, clean in pbar:
            noisy = noisy.to(device)
            clean = clean.to(device)

            optimizer.zero_grad()
            output = model(noisy)

            loss_l1 = l1_loss(output, clean)
            loss_ssim = ssim_loss(output, clean)
            loss = loss_l1 + 0.5 * loss_ssim

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)

        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), output_path)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss: {avg_loss:.4f} | "
                f"Best: {best_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Time: {elapsed:.0f}s"
            )

    elapsed = time.time() - t_start
    print(f"\nTraining complete in {elapsed:.0f}s")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Weights saved to: {output_path}")

    # Save model size info
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.1f} MB (FP32)")

    # Quantize
    print("\nGenerating INT8 quantized model...")
    model_cpu = UNetLite(in_channels=3, out_channels=3, base_features=16)
    model_cpu.load_state_dict(torch.load(output_path, map_location="cpu", weights_only=True))
    model_cpu.eval()

    quantized = torch.quantization.quantize_dynamic(
        model_cpu, {nn.Conv2d, nn.Linear}, dtype=torch.qint8
    )
    torch.save(quantized.state_dict(), quantized_path)
    q_size_mb = os.path.getsize(quantized_path) / (1024 * 1024)
    print(f"Quantized model size: {q_size_mb:.1f} MB (INT8)")
    print(f"Quantized weights saved to: {quantized_path}")


def main():
    parser = argparse.ArgumentParser(description="Train U-Net Lite denoiser")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--clean-dir", type=str, default="assets/test_images/clean")
    parser.add_argument("--output", type=str, default="models/unet_lite.pth")
    parser.add_argument("--quantized-output", type=str, default="models/unet_lite_int8.pth")
    args = parser.parse_args()

    train(
        output_path=args.output,
        quantized_path=args.quantized_output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patch_size=args.patch_size,
        num_samples=args.num_samples,
        clean_dir=args.clean_dir,
    )


if __name__ == "__main__":
    main()
