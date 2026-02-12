#!/usr/bin/env python3
"""XR Document Reader - CLI Demo.

Run the full document enhancement pipeline on an input image:
quality analysis, denoising, contrast enhancement, and OCR.

Usage:
    python demo.py --input path/to/image.jpg
    python demo.py --input path/to/image.jpg --backend hybrid --latency-budget 30
    python demo.py --input path/to/image.jpg --output output/ --no-ocr

Examples:
    # Basic usage with default settings
    python demo.py --input assets/test_images/degraded/doc_01_dark.png

    # Use classical backend (CPU-only, fastest)
    python demo.py --input noisy_doc.jpg --backend classical

    # Full pipeline with OCR and custom output directory
    python demo.py --input scan.jpg --backend hybrid --output results/
"""

import argparse
import json
import logging
import os
import sys
import textwrap
import time

import cv2
import numpy as np

from src.pipeline import DocumentEnhancementPipeline


def setup_logging(verbose: bool = False) -> None:
    """Configure logging level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def print_banner() -> None:
    """Print the application banner."""
    banner = """
    ╔═══════════════════════════════════════════════════╗
    ║           XR Document Reader v0.1.0               ║
    ║     Document Enhancement Pipeline for AR/XR       ║
    ╚═══════════════════════════════════════════════════╝
    """
    print(banner)


def print_results(result) -> None:
    """Pretty-print pipeline results to console."""
    print("\n" + "=" * 60)
    print("  PIPELINE RESULTS")
    print("=" * 60)

    # Quality comparison
    qb = result.quality_before
    qa = result.quality_after
    print(f"\n  Quality Analysis:")
    print(f"  {'Metric':<15} {'Before':>10} {'After':>10} {'Change':>10}")
    print(f"  {'-'*45}")
    print(f"  {'Brightness':<15} {qb.brightness:>10.1f} {qa.brightness:>10.1f} {qa.brightness - qb.brightness:>+10.1f}")
    print(f"  {'Contrast':<15} {qb.contrast:>10.1f} {qa.contrast:>10.1f} {qa.contrast - qb.contrast:>+10.1f}")
    print(f"  {'Sharpness':<15} {qb.blur_score:>10.1f} {qa.blur_score:>10.1f} {qa.blur_score - qb.blur_score:>+10.1f}")

    # Enhancement metrics
    em = result.enhancement_metrics
    print(f"\n  Enhancement Gains:")
    print(f"    Brightness: {em.brightness_gain_pct:+.1f}%")
    print(f"    Contrast:   {em.contrast_gain_pct:+.1f}%")

    # Timing
    t = result.timing
    print(f"\n  Latency Breakdown:")
    print(f"    Analysis:    {t.get('analyze_ms', 0):6.1f} ms")
    print(f"    Denoise:     {t.get('denoise_ms', 0):6.1f} ms")
    print(f"    Enhance:     {t.get('enhance_ms', 0):6.1f} ms")
    print(f"    OCR:         {t.get('ocr_ms', 0):6.1f} ms")
    print(f"    ─────────────────────")
    print(f"    Total:       {t.get('total_ms', 0):6.1f} ms")
    print(f"    FPS:         {1000.0 / max(t.get('total_ms', 1), 0.1):6.1f}")

    # Backend info
    print(f"\n  Backend: {result.metadata.get('denoise_backend', 'unknown')}")

    # OCR results
    ocr = result.ocr_output
    if ocr.results:
        print(f"\n  OCR Results ({len(ocr.results)} detections, "
              f"mean confidence: {ocr.mean_confidence:.2f}):")
        # Show first few lines
        words = ocr.full_text.split()
        if len(words) > 30:
            preview = " ".join(words[:30]) + "..."
        else:
            preview = ocr.full_text
        print(f"    Text: {preview}")

        # Show top-confidence words
        sorted_results = sorted(ocr.results, key=lambda r: r.confidence, reverse=True)
        print(f"\n    Top confidence words:")
        for r in sorted_results[:5]:
            print(f"      [{r.confidence:.2f}] {r.text}")
    elif ocr.backend_used != "skipped":
        print(f"\n  OCR: No text detected (backend: {ocr.backend_used})")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="XR Document Reader - Document Enhancement Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python demo.py --input assets/test_images/degraded/doc_01_dark.png
              python demo.py --input scan.jpg --backend hybrid --output results/
              python demo.py --input photo.jpg --backend classical --no-ocr
        """),
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--output", "-o", default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--backend", "-b", default="hybrid",
        choices=["cnn", "classical", "hybrid"],
        help="Denoising backend (default: hybrid)",
    )
    parser.add_argument(
        "--latency-budget", type=float, default=30.0,
        help="Latency budget in ms for hybrid backend (default: 30)",
    )
    parser.add_argument(
        "--no-ocr", action="store_true",
        help="Skip OCR text extraction",
    )
    parser.add_argument(
        "--no-gpu", action="store_true",
        help="Force CPU-only processing",
    )
    parser.add_argument(
        "--ocr-backend", default="easyocr",
        choices=["easyocr", "tesseract"],
        help="OCR engine to use (default: easyocr)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--save-json", action="store_true",
        help="Save results metadata as JSON",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)
    print_banner()

    # Validate input
    if not os.path.exists(args.input):
        print(f"[ERROR] Input file not found: {args.input}")
        sys.exit(1)

    # Load image
    print(f"Loading: {args.input}")
    image = cv2.imread(args.input)
    if image is None:
        print(f"[ERROR] Failed to read image: {args.input}")
        sys.exit(1)
    print(f"Image size: {image.shape[1]}x{image.shape[0]} ({image.shape[2]} channels)")

    # Initialize pipeline
    print(f"\nInitializing pipeline (backend={args.backend}, "
          f"gpu={'off' if args.no_gpu else 'auto'})...")
    pipeline = DocumentEnhancementPipeline(
        backend=args.backend,
        latency_budget_ms=args.latency_budget,
        use_gpu=not args.no_gpu,
        ocr_backend=args.ocr_backend,
        skip_ocr=args.no_ocr,
    )

    # Process
    print("Processing...")
    result = pipeline.process(image)

    # Print results
    print_results(result)

    # Save outputs
    os.makedirs(args.output, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(args.input))[0]
    enhanced_path = os.path.join(args.output, f"{base_name}_enhanced.png")
    cv2.imwrite(enhanced_path, result.enhanced_image)
    print(f"\nEnhanced image saved: {enhanced_path}")

    # Save side-by-side comparison
    comparison = np.hstack([image, result.enhanced_image])
    comparison_path = os.path.join(args.output, f"{base_name}_comparison.png")
    cv2.imwrite(comparison_path, comparison)
    print(f"Comparison saved: {comparison_path}")

    # Save OCR text
    if result.ocr_output.full_text:
        text_path = os.path.join(args.output, f"{base_name}_text.txt")
        with open(text_path, "w") as f:
            f.write(result.ocr_output.full_text)
        print(f"OCR text saved: {text_path}")

    # Save JSON metadata
    if args.save_json:
        json_path = os.path.join(args.output, f"{base_name}_metadata.json")
        with open(json_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"Metadata saved: {json_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
