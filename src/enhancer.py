"""Contrast and tone enhancement module.

Stage 2 of the pipeline: applies CLAHE, adaptive sharpening, and
intensity normalization to improve document readability after denoising.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class EnhancementMetrics:
    """Metrics describing the enhancement applied."""

    brightness_before: float
    brightness_after: float
    contrast_before: float
    contrast_after: float
    brightness_gain_pct: float
    contrast_gain_pct: float

    def to_dict(self) -> dict:
        return {
            "brightness_before": round(self.brightness_before, 2),
            "brightness_after": round(self.brightness_after, 2),
            "contrast_before": round(self.contrast_before, 2),
            "contrast_after": round(self.contrast_after, 2),
            "brightness_gain_pct": round(self.brightness_gain_pct, 1),
            "contrast_gain_pct": round(self.contrast_gain_pct, 1),
        }


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Operates on the L channel in LAB color space to enhance contrast
    without introducing color artifacts.

    Args:
        image: BGR uint8 image (H, W, 3).
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for local histogram equalization.

    Returns:
        Contrast-enhanced BGR image (uint8).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def unsharp_mask(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
    alpha: float = 1.5,
    beta: float = -0.5,
) -> np.ndarray:
    """Apply unsharp masking for adaptive sharpening.

    Enhances edges by subtracting a blurred version from the original.
    sharpened = original * alpha + blurred * beta

    Args:
        image: BGR uint8 image (H, W, 3).
        kernel_size: Gaussian blur kernel size (must be odd).
        sigma: Gaussian blur sigma.
        alpha: Weight for the original image.
        beta: Weight for the blurred image (negative for sharpening).

    Returns:
        Sharpened BGR image (uint8).
    """
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    sharpened = cv2.addWeighted(image, alpha, blurred, beta, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def normalize_intensity(
    image: np.ndarray,
    target_min: int = 0,
    target_max: int = 255,
) -> np.ndarray:
    """Normalize pixel intensities to use the full dynamic range.

    Linearly scales pixel values so the darkest pixel maps to target_min
    and the brightest maps to target_max.

    Args:
        image: BGR uint8 image (H, W, 3).
        target_min: Desired minimum intensity.
        target_max: Desired maximum intensity.

    Returns:
        Intensity-normalized BGR image (uint8).
    """
    img_float = image.astype(np.float32)
    current_min = img_float.min()
    current_max = img_float.max()

    if current_max - current_min < 1e-6:
        # Avoid division by zero for uniform images
        return image

    normalized = (img_float - current_min) / (current_max - current_min)
    scaled = normalized * (target_max - target_min) + target_min
    return np.clip(scaled, 0, 255).astype(np.uint8)


def enhance(
    image: np.ndarray,
    clahe_clip: float = 2.0,
    clahe_grid: tuple[int, int] = (8, 8),
    sharpen_alpha: float = 1.5,
    normalize: bool = True,
) -> tuple[np.ndarray, EnhancementMetrics]:
    """Run the full enhancement pipeline: CLAHE -> Sharpen -> Normalize.

    Args:
        image: BGR uint8 image (H, W, 3).
        clahe_clip: CLAHE clip limit.
        clahe_grid: CLAHE tile grid size.
        sharpen_alpha: Sharpening strength (1.0 = no change, >1.0 = sharper).
        normalize: Whether to apply intensity normalization.

    Returns:
        Tuple of (enhanced_image, enhancement_metrics).
    """
    # Measure before
    gray_before = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness_before = float(np.mean(gray_before))
    contrast_before = float(np.std(gray_before))

    # Stage 1: CLAHE contrast enhancement
    result = apply_clahe(image, clip_limit=clahe_clip, tile_grid_size=clahe_grid)

    # Stage 2: Adaptive sharpening
    result = unsharp_mask(result, alpha=sharpen_alpha, beta=-(sharpen_alpha - 1.0))

    # Stage 3: Intensity normalization
    if normalize:
        result = normalize_intensity(result)

    # Measure after
    gray_after = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    brightness_after = float(np.mean(gray_after))
    contrast_after = float(np.std(gray_after))

    # Compute gains
    brightness_gain = (
        (brightness_after - brightness_before) / max(brightness_before, 1e-6) * 100
    )
    contrast_gain = (
        (contrast_after - contrast_before) / max(contrast_before, 1e-6) * 100
    )

    metrics = EnhancementMetrics(
        brightness_before=brightness_before,
        brightness_after=brightness_after,
        contrast_before=contrast_before,
        contrast_after=contrast_after,
        brightness_gain_pct=brightness_gain,
        contrast_gain_pct=contrast_gain,
    )

    return result, metrics
