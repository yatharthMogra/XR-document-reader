"""Classical (non-learned) denoising filters.

CPU-only, fast, edge-preserving methods suitable for low-latency
scenarios where a GPU is unavailable or latency budget is tight.
"""

import cv2
import numpy as np


def bilateral_denoise(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply bilateral filter for edge-preserving denoising.

    The bilateral filter smooths flat regions while keeping edges sharp
    by weighting pixels based on both spatial distance and intensity
    similarity.

    Args:
        image: BGR uint8 image (H, W, 3).
        d: Diameter of each pixel neighborhood. Use -1 for automatic.
        sigma_color: Filter sigma in the color space. Larger values mean
            farther colors within the neighborhood will be mixed together.
        sigma_space: Filter sigma in the coordinate space. Larger values
            mean farther pixels will influence each other.

    Returns:
        Denoised BGR image (uint8).
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def nlm_denoise(
    image: np.ndarray,
    h: float = 10.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """Apply Non-Local Means denoising.

    NLM compares patches across the image and averages similar ones,
    achieving high quality denoising at the cost of higher latency.

    Args:
        image: BGR uint8 image (H, W, 3).
        h: Filter strength. Higher h removes more noise but also
            removes detail. 10 is a good starting value.
        template_window_size: Size of the template patch (should be odd).
        search_window_size: Size of the search area (should be odd).

    Returns:
        Denoised BGR image (uint8).
    """
    return cv2.fastNlMeansDenoisingColored(
        image, None, h, h, template_window_size, search_window_size
    )


def gaussian_denoise(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian blur for basic noise reduction.

    Fast but does not preserve edges. Useful as a pre-processing step
    or for very mild noise.

    Args:
        image: BGR uint8 image (H, W, 3).
        kernel_size: Size of the Gaussian kernel (must be odd).
        sigma: Standard deviation of the Gaussian kernel.

    Returns:
        Denoised BGR image (uint8).
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
