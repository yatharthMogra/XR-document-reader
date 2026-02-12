"""U-Net Lite: A compact 4-level encoder/decoder for document denoising.

Architecture:
    - 4-level encoder with Conv2d -> BatchNorm -> ReLU -> MaxPool
    - Bottleneck block
    - 4-level decoder with ConvTranspose2d (upsample) + skip connections
    - Final 1x1 conv to produce 3-channel output

Target model size: ~5 MB (FP32), ~1.3 MB (INT8 quantized).
Input/Output: 3-channel RGB images, any spatial resolution (must be divisible by 16).
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double convolution block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetLite(nn.Module):
    """Compact U-Net for real-time document image denoising.

    Parameters:
        in_channels:  Number of input channels (default: 3 for RGB).
        out_channels: Number of output channels (default: 3 for RGB).
        base_features: Number of features in the first encoder level.
            Subsequent levels double this. Default 16 keeps the model
            compact (~5 MB FP32) for mobile/XR deployment.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_features: int = 16,
    ):
        super().__init__()
        f = base_features  # shorthand

        # ---- Encoder ----
        self.enc1 = ConvBlock(in_channels, f)       # 32
        self.enc2 = ConvBlock(f, f * 2)              # 64
        self.enc3 = ConvBlock(f * 2, f * 4)          # 128
        self.enc4 = ConvBlock(f * 4, f * 8)          # 256

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ---- Bottleneck ----
        self.bottleneck = ConvBlock(f * 8, f * 16)   # 512

        # ---- Decoder ----
        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(f * 16, f * 8)         # skip + up = 256 + 256

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f * 8, f * 4)          # 128 + 128

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f * 4, f * 2)          # 64 + 64

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f * 2, f)              # 32 + 32

        # ---- Output ----
        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, C, H, W). H and W must be
               divisible by 16.

        Returns:
            Denoised image tensor of same shape as input.
        """
        # Encoder
        e1 = self.enc1(x)                        # (B, 32, H, W)
        e2 = self.enc2(self.pool(e1))             # (B, 64, H/2, W/2)
        e3 = self.enc3(self.pool(e2))             # (B, 128, H/4, W/4)
        e4 = self.enc4(self.pool(e3))             # (B, 256, H/8, W/8)

        # Bottleneck
        b = self.bottleneck(self.pool(e4))        # (B, 512, H/16, W/16)

        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_size_mb(self) -> float:
        """Estimate model size in megabytes (FP32)."""
        param_bytes = sum(
            p.numel() * p.element_size() for p in self.parameters()
        )
        buffer_bytes = sum(
            b.numel() * b.element_size() for b in self.buffers()
        )
        return (param_bytes + buffer_bytes) / (1024 * 1024)
