"""CNN-based denoiser using the U-Net Lite architecture.

Handles pretrained weight loading, GPU/CPU device selection,
optional INT8 quantization, and graceful fallback to classical
filters when weights are unavailable.
"""

import logging
import os
import time
from typing import Optional

import cv2
import numpy as np
import torch

from .unet_lite import UNetLite
from .classical import bilateral_denoise

logger = logging.getLogger(__name__)

# Default weight paths (relative to project root)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_WEIGHTS = os.path.join(_PROJECT_ROOT, "models", "unet_lite.pth")
QUANTIZED_WEIGHTS = os.path.join(_PROJECT_ROOT, "models", "unet_lite_int8.pth")


class CNNDenoiser:
    """U-Net Lite inference wrapper with device management and quantization.

    Args:
        weights_path: Path to pretrained weights (.pth file).
            If None, uses the default path. Falls back to classical
            denoising if weights are not found.
        use_gpu: Whether to use CUDA if available.
        quantized: Use INT8 quantized model for lower memory and latency.
        base_features: Base feature count for U-Net architecture.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        use_gpu: bool = True,
        quantized: bool = False,
        base_features: int = 16,
    ):
        self.weights_path = weights_path or DEFAULT_WEIGHTS
        self.quantized = quantized
        self.model: Optional[UNetLite] = None
        self._fallback = False

        # Device selection
        if use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif use_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self._load_model(base_features)

    def _load_model(self, base_features: int) -> None:
        """Load the U-Net model and weights."""
        self.model = UNetLite(
            in_channels=3,
            out_channels=3,
            base_features=base_features,
        )

        weight_file = self.weights_path
        if self.quantized and os.path.exists(QUANTIZED_WEIGHTS):
            weight_file = QUANTIZED_WEIGHTS

        if os.path.exists(weight_file):
            try:
                state_dict = torch.load(weight_file, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict)
                size_mb = os.path.getsize(weight_file) / (1024 * 1024)
                logger.info(
                    f"Loaded weights from {weight_file} ({size_mb:.1f} MB) "
                    f"on {self.device}"
                )
            except Exception as e:
                logger.warning(f"Failed to load weights: {e}. Using fallback.")
                self._fallback = True
                return
        else:
            logger.warning(
                f"Weights not found at {weight_file}. "
                "Falling back to classical denoising. "
                "Run `python scripts/train_unet.py` to train a model."
            )
            self._fallback = True
            return

        self.model.to(self.device)
        self.model.eval()

        # Apply dynamic quantization for CPU inference
        if self.quantized and self.device == torch.device("cpu"):
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Conv2d, torch.nn.Linear}, dtype=torch.qint8
            )
            logger.info("Applied dynamic INT8 quantization for CPU inference.")

    @property
    def is_available(self) -> bool:
        """Whether the CNN model is loaded and ready."""
        return not self._fallback

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Convert BGR uint8 image to normalized tensor.

        Args:
            image: (H, W, 3) BGR uint8 numpy array.

        Returns:
            (1, 3, H, W) float32 tensor normalized to [0, 1].
        """
        # BGR -> RGB, HWC -> CHW, uint8 -> float32 [0, 1]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        # Pad to nearest multiple of 16 for U-Net compatibility
        _, h, w = tensor.shape
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h > 0 or pad_w > 0:
            tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

        return tensor.unsqueeze(0)  # add batch dim

    def _postprocess(self, tensor: torch.Tensor, orig_h: int, orig_w: int) -> np.ndarray:
        """Convert model output tensor back to BGR uint8 image.

        Args:
            tensor: (1, 3, H, W) float32 tensor in [0, 1].
            orig_h: Original image height (before padding).
            orig_w: Original image width (before padding).

        Returns:
            (H, W, 3) BGR uint8 numpy array.
        """
        # Remove batch dim, crop padding, clamp, convert
        output = tensor.squeeze(0)[:, :orig_h, :orig_w]
        output = output.clamp(0.0, 1.0)
        rgb = (output.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def denoise(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Denoise an image using the CNN model.

        Falls back to bilateral filter if model weights aren't loaded.

        Args:
            image: BGR uint8 image (H, W, 3).

        Returns:
            Tuple of (denoised_image, latency_ms).
        """
        if self._fallback:
            t0 = time.perf_counter()
            result = bilateral_denoise(image)
            latency = (time.perf_counter() - t0) * 1000
            logger.info(f"CNN fallback -> bilateral denoise: {latency:.1f} ms")
            return result, latency

        h, w = image.shape[:2]
        tensor = self._preprocess(image).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            output = self.model(tensor)
        # Sync for accurate GPU timing
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency = (time.perf_counter() - t0) * 1000

        result = self._postprocess(output, h, w)
        logger.info(f"CNN denoise: {latency:.1f} ms on {self.device}")
        return result, latency
