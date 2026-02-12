#!/usr/bin/env python3
"""Generate synthetic document images and their degraded versions.

Creates clean document pages by rendering text onto white backgrounds,
then applies three categories of degradation:
    1. Low-light / dark: reduced brightness + Gaussian noise
    2. Motion blur: directional kernel blur simulating hand tremor
    3. Low contrast + fluorescent cast: compressed dynamic range + tint + Poisson noise

Usage:
    python scripts/generate_test_images.py [--num-clean 5] [--output-dir assets/test_images]
"""

import argparse
import os
import random
import sys
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Sample document texts for generating realistic content
SAMPLE_TEXTS = [
    textwrap.dedent("""\
        MEMORANDUM

        To: Engineering Team
        From: Project Lead
        Date: January 15, 2026
        Subject: XR Document Reader - Technical Specifications

        This document outlines the technical requirements for the
        real-time document enhancement pipeline designed for AR/XR
        headset applications. The system must achieve sub-30ms
        latency while maintaining high text legibility under
        challenging lighting conditions.

        Key Requirements:
        1. Input: RGB frames from XR headset cameras (1080p)
        2. Output: Enhanced image + extracted text + metadata
        3. Latency: < 30ms end-to-end on mobile GPU
        4. Quality: SSIM > 0.80 compared to clean reference
        5. Power: < 300mW sustained on mobile SoC
    """),
    textwrap.dedent("""\
        RESEARCH PAPER ABSTRACT

        Title: Adaptive Document Enhancement for Extended Reality

        Abstract: We present a novel hybrid pipeline for enhancing
        document images captured through AR headset cameras in
        low-light environments. Our approach combines a lightweight
        CNN denoiser (U-Net Lite, 5MB) with classical bilateral
        filtering, dynamically selecting the processing path based
        on latency constraints. The enhancement stage employs CLAHE
        for contrast adjustment and adaptive unsharp masking.

        Results show 28ms latency with 0.81 SSIM quality on mobile
        GPUs, representing a 40% improvement over purely classical
        methods while maintaining real-time performance. OCR accuracy
        on enhanced images reaches 94% confidence on standard
        document benchmarks.

        Keywords: document enhancement, XR, denoising, CLAHE, OCR
    """),
    textwrap.dedent("""\
        QUARTERLY REPORT - Q4 2025

        Financial Summary:
        Revenue:     $4.2M  (+18% YoY)
        Expenses:    $3.1M  (+12% YoY)
        Net Income:  $1.1M  (+32% YoY)
        Headcount:   47     (+8 from Q3)

        Product Milestones:
        - Shipped v2.0 of the XR Document Reader SDK
        - Achieved 35 FPS on RTX 3090 for full pipeline
        - Reduced model size by 88% via distillation
        - Added support for 12 additional languages

        Next Quarter Priorities:
        1. Mobile GPU optimization (target: Snapdragon 8 Gen 3)
        2. Multi-document stitching for panoramic capture
        3. Handwriting recognition module (alpha)
        4. Privacy-preserving on-device processing
    """),
    textwrap.dedent("""\
        USER MANUAL - QUICK START GUIDE

        Chapter 1: Installation

        Step 1: Clone the repository
            git clone https://github.com/example/xr-doc-reader.git

        Step 2: Install dependencies
            pip install -r requirements.txt

        Step 3: Download pretrained weights
            python models/download_weights.py --train

        Step 4: Run the demo
            python demo.py --input sample.jpg --backend hybrid

        Troubleshooting:
        - If CUDA is not available, the system will automatically
          fall back to CPU-based classical denoising.
        - For best results, ensure input images are at least 640x480.
        - Motion blur recovery works best with blur kernel < 20px.
    """),
    textwrap.dedent("""\
        TECHNICAL SPECIFICATION

        Component: U-Net Lite Denoiser
        Version: 1.0.0

        Architecture Details:
        - Type: Encoder-Decoder with skip connections
        - Encoder levels: 4 (features: 16, 32, 64, 128)
        - Bottleneck: 256 features
        - Decoder: Transposed convolution upsampling
        - Activation: ReLU (encoder/decoder), none (output)
        - Normalization: BatchNorm after each convolution

        Performance Characteristics:
        - Parameters: 1.9M
        - Model size: 7.4 MB (FP32) / 1.9 MB (INT8)
        - Inference: 35ms (RTX 3090) / 185ms (Snapdragon 888)
        - SSIM quality: 0.82 (Gaussian noise, sigma=25)
        - PSNR: 28.4 dB (Gaussian noise, sigma=25)
    """),
]


def _get_font(size: int = 18) -> ImageFont.FreeTypeFont:
    """Get a monospace or serif font, falling back to default if needed."""
    font_paths = [
        # macOS
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Courier.dfont",
        "/Library/Fonts/Courier New.ttf",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        # Windows
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_clean_document(
    text: str,
    width: int = 800,
    height: int = 1100,
    font_size: int = 18,
    margin: int = 60,
) -> np.ndarray:
    """Render text onto a white background to create a clean document page.

    Args:
        text: Multi-line text to render.
        width: Image width in pixels.
        height: Image height in pixels.
        font_size: Font size in points.
        margin: Page margin in pixels.

    Returns:
        BGR uint8 image (H, W, 3).
    """
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_font(font_size)

    # Draw text with word wrapping
    y_pos = margin
    for line in text.split("\n"):
        if not line.strip():
            y_pos += font_size + 4
            continue

        # Simple word wrap
        words = line.split()
        current_line = ""
        for word in words:
            test_line = f"{current_line} {word}".strip()
            bbox = draw.textbbox((0, 0), test_line, font=font)
            line_width = bbox[2] - bbox[0]
            if line_width > width - 2 * margin and current_line:
                draw.text((margin, y_pos), current_line, fill=(10, 10, 10), font=font)
                y_pos += font_size + 4
                current_line = word
            else:
                current_line = test_line

        if current_line:
            draw.text((margin, y_pos), current_line, fill=(10, 10, 10), font=font)
            y_pos += font_size + 4

        if y_pos > height - margin:
            break

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def degrade_low_light(
    image: np.ndarray,
    brightness_factor: float = 0.15,
    noise_sigma: float = 25.0,
) -> np.ndarray:
    """Simulate low-light capture: darken + add Gaussian noise.

    Args:
        image: Clean BGR uint8 image.
        brightness_factor: Multiply pixel values by this (0.15 = very dark).
        noise_sigma: Std-dev of additive Gaussian noise.

    Returns:
        Degraded BGR uint8 image.
    """
    darkened = (image.astype(np.float32) * brightness_factor)
    noise = np.random.normal(0, noise_sigma, darkened.shape)
    noisy = darkened + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def degrade_motion_blur(
    image: np.ndarray,
    kernel_size: int = 21,
    angle: float = 30.0,
) -> np.ndarray:
    """Simulate motion blur from hand tremor.

    Args:
        image: Clean BGR uint8 image.
        kernel_size: Length of the motion blur kernel.
        angle: Angle of the blur direction in degrees.

    Returns:
        Degraded BGR uint8 image.
    """
    # Create directional motion blur kernel
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    # Draw a line through the center at the given angle
    cos_a = np.cos(np.radians(angle))
    sin_a = np.sin(np.radians(angle))
    for i in range(kernel_size):
        offset = i - center
        x = int(center + offset * cos_a)
        y = int(center + offset * sin_a)
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            kernel[y, x] = 1.0
    kernel /= kernel.sum()

    blurred = cv2.filter2D(image, -1, kernel)

    # Add slight noise (sensor noise during motion)
    noise = np.random.normal(0, 8, blurred.shape)
    noisy = blurred.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def degrade_low_contrast(
    image: np.ndarray,
    contrast_factor: float = 0.3,
    tint_color: tuple[int, int, int] = (10, 20, 5),
) -> np.ndarray:
    """Simulate low contrast with fluorescent lighting cast.

    Args:
        image: Clean BGR uint8 image.
        contrast_factor: Compress dynamic range (0.3 = very flat).
        tint_color: BGR tint to add (simulates fluorescent lighting).

    Returns:
        Degraded BGR uint8 image.
    """
    # Compress dynamic range
    mean_val = image.mean()
    compressed = mean_val + (image.astype(np.float32) - mean_val) * contrast_factor

    # Add color tint
    tint = np.full_like(image, tint_color, dtype=np.float32)
    tinted = compressed + tint

    # Add Poisson-like noise
    noisy = tinted + np.random.poisson(lam=5, size=tinted.shape).astype(np.float32)

    return np.clip(noisy, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Generate test document images")
    parser.add_argument(
        "--num-clean", type=int, default=5,
        help="Number of clean document images to generate",
    )
    parser.add_argument(
        "--output-dir", type=str, default="assets/test_images",
        help="Output directory",
    )
    args = parser.parse_args()

    clean_dir = os.path.join(args.output_dir, "clean")
    degraded_dir = os.path.join(args.output_dir, "degraded")
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(degraded_dir, exist_ok=True)

    num_clean = min(args.num_clean, len(SAMPLE_TEXTS))
    print(f"Generating {num_clean} clean documents + degraded versions...")

    for i in range(num_clean):
        text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
        clean = generate_clean_document(text)

        # Save clean version
        clean_path = os.path.join(clean_dir, f"doc_{i+1:02d}_clean.png")
        cv2.imwrite(clean_path, clean)
        print(f"  [{i+1}/{num_clean}] Saved clean: {clean_path}")

        # Generate degraded versions
        degradations = [
            ("dark", degrade_low_light(clean, brightness_factor=0.15, noise_sigma=25)),
            ("blur", degrade_motion_blur(clean, kernel_size=21, angle=random.uniform(0, 180))),
            ("lowcontrast", degrade_low_contrast(clean, contrast_factor=0.3)),
        ]

        for name, degraded in degradations:
            path = os.path.join(degraded_dir, f"doc_{i+1:02d}_{name}.png")
            cv2.imwrite(path, degraded)
            print(f"           Saved degraded: {path}")

    total = num_clean * 4  # clean + 3 degradations
    print(f"\nDone! Generated {total} images in {args.output_dir}/")


if __name__ == "__main__":
    main()
