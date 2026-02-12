"""Hybrid denoiser: adaptive backend selection based on latency budget.

Strategy:
    - Budget >= 30 ms  -> Full CNN path (best quality)
    - Budget < 15 ms   -> Classical bilateral filter (fastest)
    - 15-30 ms         -> Bilateral first pass + CNN refinement on residual
                          (balanced quality/speed)
"""

import logging
import time
from typing import Optional

import numpy as np

from .cnn_denoiser import CNNDenoiser
from .classical import bilateral_denoise

logger = logging.getLogger(__name__)


class HybridDenoiser:
    """Adaptive denoiser that selects backend based on latency constraints.

    Args:
        latency_budget_ms: Target latency budget in milliseconds.
        use_gpu: Whether to use GPU for CNN inference.
        weights_path: Path to pretrained U-Net weights.
    """

    def __init__(
        self,
        latency_budget_ms: float = 30.0,
        use_gpu: bool = True,
        weights_path: Optional[str] = None,
    ):
        self.latency_budget_ms = latency_budget_ms
        self._cnn = CNNDenoiser(
            weights_path=weights_path,
            use_gpu=use_gpu,
        )

    @property
    def selected_backend(self) -> str:
        """Return the backend that will be used given the current budget."""
        if not self._cnn.is_available:
            return "classical"
        if self.latency_budget_ms >= 30:
            return "cnn"
        elif self.latency_budget_ms < 15:
            return "classical"
        return "hybrid"

    def denoise(self, image: np.ndarray) -> tuple[np.ndarray, float, str]:
        """Denoise an image using the adaptively selected backend.

        Args:
            image: BGR uint8 image (H, W, 3).

        Returns:
            Tuple of (denoised_image, total_latency_ms, backend_used).
        """
        backend = self.selected_backend

        if backend == "cnn":
            result, latency = self._cnn.denoise(image)
            return result, latency, "cnn"

        elif backend == "classical":
            t0 = time.perf_counter()
            result = bilateral_denoise(image)
            latency = (time.perf_counter() - t0) * 1000
            return result, latency, "classical"

        else:  # hybrid
            return self._hybrid_denoise(image)

    def _hybrid_denoise(self, image: np.ndarray) -> tuple[np.ndarray, float, str]:
        """Two-pass hybrid: bilateral pre-filter + CNN refinement.

        Step 1: Apply bilateral filter for fast coarse denoising.
        Step 2: Compute residual (original - bilateral output).
        Step 3: Run CNN on the residual to recover fine details.
        Step 4: Combine: bilateral_output + refined_residual.
        """
        total_t0 = time.perf_counter()

        # Pass 1: fast bilateral
        bilateral_result = bilateral_denoise(image)

        # Pass 2: CNN refinement on residual
        if self._cnn.is_available:
            # Compute residual: what the bilateral filter missed
            residual = np.clip(
                image.astype(np.int16) - bilateral_result.astype(np.int16) + 128,
                0, 255,
            ).astype(np.uint8)

            refined_residual, _ = self._cnn.denoise(residual)

            # Combine: bilateral output + refined details
            combined = np.clip(
                bilateral_result.astype(np.int16)
                + refined_residual.astype(np.int16)
                - 128,
                0, 255,
            ).astype(np.uint8)
            result = combined
        else:
            result = bilateral_result

        total_latency = (time.perf_counter() - total_t0) * 1000
        logger.info(f"Hybrid denoise: {total_latency:.1f} ms")
        return result, total_latency, "hybrid"
