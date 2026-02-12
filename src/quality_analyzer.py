"""Pre-processing quality analysis for input frames.

Computes blur, brightness, and contrast metrics to characterize
the quality of a captured document image before enhancement.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class QualityMetrics:
    """Image quality measurements with human-readable labels."""

    blur_score: float        # Laplacian variance; higher = sharper
    brightness: float        # Mean intensity [0, 255]
    contrast: float          # Std-dev of intensity [0, 127]
    blur_label: str          # "sharp", "slightly blurry", "blurry", "very blurry"
    brightness_label: str    # "very dark", "dark", "normal", "bright", "overexposed"
    contrast_label: str      # "very low", "low", "normal", "high"

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"Blur: {self.blur_score:.1f} ({self.blur_label}) | "
            f"Brightness: {self.brightness:.1f} ({self.brightness_label}) | "
            f"Contrast: {self.contrast:.1f} ({self.contrast_label})"
        )

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "blur_score": round(self.blur_score, 2),
            "brightness": round(self.brightness, 2),
            "contrast": round(self.contrast, 2),
            "blur_label": self.blur_label,
            "brightness_label": self.brightness_label,
            "contrast_label": self.contrast_label,
        }


def _classify_blur(score: float) -> str:
    """Classify blur score into a human-readable label.

    Laplacian variance thresholds (empirically determined):
      - < 50:   very blurry (significant motion blur or defocus)
      - < 200:  blurry
      - < 500:  slightly blurry
      - >= 500: sharp
    """
    if score < 50:
        return "very blurry"
    elif score < 200:
        return "blurry"
    elif score < 500:
        return "slightly blurry"
    return "sharp"


def _classify_brightness(value: float) -> str:
    """Classify mean brightness [0, 255]."""
    if value < 40:
        return "very dark"
    elif value < 80:
        return "dark"
    elif value < 180:
        return "normal"
    elif value < 230:
        return "bright"
    return "overexposed"


def _classify_contrast(value: float) -> str:
    """Classify contrast (std-dev of intensity)."""
    if value < 20:
        return "very low"
    elif value < 40:
        return "low"
    elif value < 80:
        return "normal"
    return "high"


def compute_blur_score(image: np.ndarray) -> float:
    """Compute sharpness via Laplacian variance.

    Args:
        image: BGR or grayscale image (uint8).

    Returns:
        Laplacian variance. Higher values indicate sharper images.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def compute_brightness(image: np.ndarray) -> float:
    """Compute mean pixel intensity.

    Args:
        image: BGR or grayscale image (uint8).

    Returns:
        Mean intensity in [0, 255].
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(np.mean(gray))


def compute_contrast(image: np.ndarray) -> float:
    """Compute contrast as standard deviation of pixel intensities.

    Args:
        image: BGR or grayscale image (uint8).

    Returns:
        Standard deviation of intensity values.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(np.std(gray))


def analyze_quality(image: np.ndarray) -> QualityMetrics:
    """Run full quality analysis on an input frame.

    Args:
        image: BGR image as numpy array (uint8, H x W x 3).

    Returns:
        QualityMetrics with scores and labels.
    """
    blur = compute_blur_score(image)
    brightness = compute_brightness(image)
    contrast = compute_contrast(image)

    return QualityMetrics(
        blur_score=blur,
        brightness=brightness,
        contrast=contrast,
        blur_label=_classify_blur(blur),
        brightness_label=_classify_brightness(brightness),
        contrast_label=_classify_contrast(contrast),
    )
