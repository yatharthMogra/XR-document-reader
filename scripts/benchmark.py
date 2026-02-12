#!/usr/bin/env python3
"""Benchmark the document enhancement pipeline.

Measures per-stage latency, quality metrics (SSIM, PSNR), and compares
different backends (CNN, classical, hybrid, NLM).

Outputs:
    - assets/benchmarks/results.csv
    - assets/figures/latency_comparison.png
    - assets/figures/quality_comparison.png
    - assets/figures/latency_vs_quality.png

Usage:
    python scripts/benchmark.py [--runs 50] [--input-dir assets/test_images]
"""

import argparse
import csv
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.quality_analyzer import analyze_quality
from src.denoiser.classical import bilateral_denoise, nlm_denoise
from src.denoiser.cnn_denoiser import CNNDenoiser
from src.denoiser.hybrid import HybridDenoiser
from src.enhancer import enhance


def time_function(func, *args, runs: int = 50) -> tuple[float, float, object]:
    """Time a function over multiple runs.

    Returns: (mean_ms, std_ms, last_result)
    """
    latencies = []
    result = None
    for _ in range(runs):
        t0 = time.perf_counter()
        result = func(*args)
        latencies.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(latencies)), float(np.std(latencies)), result


def compute_quality(clean: np.ndarray, enhanced: np.ndarray) -> tuple[float, float]:
    """Compute SSIM and PSNR between clean reference and enhanced output."""
    # Ensure same size
    if clean.shape != enhanced.shape:
        enhanced = cv2.resize(enhanced, (clean.shape[1], clean.shape[0]))

    ssim_val = ssim(clean, enhanced, channel_axis=2, data_range=255)
    psnr_val = psnr(clean, enhanced, data_range=255)
    return float(ssim_val), float(psnr_val)


def run_benchmarks(
    input_dir: str = "assets/test_images",
    output_dir: str = "assets",
    runs: int = 50,
) -> list[dict]:
    """Run full benchmark suite.

    Args:
        input_dir: Directory with clean/ and degraded/ subdirectories.
        output_dir: Where to save results and figures.
        runs: Number of timing runs per method.

    Returns:
        List of result dictionaries.
    """
    clean_dir = os.path.join(input_dir, "clean")
    degraded_dir = os.path.join(input_dir, "degraded")
    figures_dir = os.path.join(output_dir, "figures")
    benchmarks_dir = os.path.join(output_dir, "benchmarks")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(benchmarks_dir, exist_ok=True)

    # Load test images
    clean_images = {}
    degraded_images = {}

    if os.path.exists(clean_dir):
        for fname in sorted(os.listdir(clean_dir)):
            if fname.lower().endswith((".png", ".jpg")):
                key = fname.split("_clean")[0]
                clean_images[key] = cv2.imread(os.path.join(clean_dir, fname))

    if os.path.exists(degraded_dir):
        for fname in sorted(os.listdir(degraded_dir)):
            if fname.lower().endswith((".png", ".jpg")):
                degraded_images[fname] = cv2.imread(os.path.join(degraded_dir, fname))

    if not degraded_images:
        print("[!] No test images found. Run `python scripts/generate_test_images.py` first.")
        return []

    print(f"Loaded {len(clean_images)} clean + {len(degraded_images)} degraded images")
    print(f"Running {runs} timing iterations per method...\n")

    # Initialize denoisers
    cnn_denoiser = CNNDenoiser(use_gpu=True)
    hybrid_denoiser = HybridDenoiser(latency_budget_ms=30.0, use_gpu=True)

    # Define methods to benchmark
    methods = {
        "Bilateral": lambda img: bilateral_denoise(img),
        "NLM": lambda img: nlm_denoise(img),
        "CNN (U-Net)": lambda img: cnn_denoiser.denoise(img)[0],
        "Hybrid": lambda img: hybrid_denoiser.denoise(img)[0],
    }

    results = []

    for img_name, degraded in degraded_images.items():
        # Find matching clean image
        doc_key = "_".join(img_name.split("_")[:2])
        clean = clean_images.get(doc_key)

        print(f"Benchmarking: {img_name}")

        for method_name, method_func in methods.items():
            mean_ms, std_ms, output = time_function(method_func, degraded, runs=runs)

            # Apply enhancement after denoising for quality comparison
            if isinstance(output, tuple):
                output = output[0]  # Some methods return (image, latency)
            enhanced, _ = enhance(output)

            # Quality metrics
            ssim_val, psnr_val = 0.0, 0.0
            if clean is not None:
                ssim_val, psnr_val = compute_quality(clean, enhanced)

            # Quality analysis
            q_before = analyze_quality(degraded)
            q_after = analyze_quality(enhanced)

            result = {
                "image": img_name,
                "method": method_name,
                "latency_mean_ms": round(mean_ms, 2),
                "latency_std_ms": round(std_ms, 2),
                "ssim": round(ssim_val, 4),
                "psnr_db": round(psnr_val, 2),
                "brightness_before": round(q_before.brightness, 1),
                "brightness_after": round(q_after.brightness, 1),
                "contrast_before": round(q_before.contrast, 1),
                "contrast_after": round(q_after.contrast, 1),
            }
            results.append(result)
            print(
                f"  {method_name:15s} | "
                f"Latency: {mean_ms:6.1f} ± {std_ms:4.1f} ms | "
                f"SSIM: {ssim_val:.3f} | "
                f"PSNR: {psnr_val:.1f} dB"
            )

        print()

    # Save CSV
    csv_path = os.path.join(benchmarks_dir, "results.csv")
    if results:
        fieldnames = results[0].keys()
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"Results saved to: {csv_path}")

    # Generate plots
    _generate_plots(results, figures_dir)

    return results


def _generate_plots(results: list[dict], figures_dir: str) -> None:
    """Generate benchmark visualization plots."""
    if not results:
        return

    # Aggregate by method
    method_data = {}
    for r in results:
        m = r["method"]
        if m not in method_data:
            method_data[m] = {"latencies": [], "ssim": [], "psnr": []}
        method_data[m]["latencies"].append(r["latency_mean_ms"])
        method_data[m]["ssim"].append(r["ssim"])
        method_data[m]["psnr"].append(r["psnr_db"])

    methods = list(method_data.keys())
    mean_latencies = [np.mean(method_data[m]["latencies"]) for m in methods]
    mean_ssim = [np.mean(method_data[m]["ssim"]) for m in methods]
    mean_psnr = [np.mean(method_data[m]["psnr"]) for m in methods]

    # Color palette
    colors = ["#4ECDC4", "#FF6B6B", "#45B7D1", "#96CEB4"]

    # --- Plot 1: Latency comparison ---
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(methods, mean_latencies, color=colors[:len(methods)], edgecolor="white", linewidth=1.2)
    ax.set_ylabel("Latency (ms)", fontsize=12)
    ax.set_title("Denoising Latency Comparison", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add value labels on bars
    for bar, val in zip(bars, mean_latencies):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f} ms", ha="center", va="bottom", fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "latency_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 2: Quality comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.bar(methods, mean_ssim, color=colors[:len(methods)], edgecolor="white", linewidth=1.2)
    ax1.set_ylabel("SSIM", fontsize=12)
    ax1.set_title("Structural Similarity (Higher is Better)", fontsize=13, fontweight="bold")
    ax1.set_ylim(0, 1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for i, val in enumerate(mean_ssim):
        ax1.text(i, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontweight="bold")

    ax2.bar(methods, mean_psnr, color=colors[:len(methods)], edgecolor="white", linewidth=1.2)
    ax2.set_ylabel("PSNR (dB)", fontsize=12)
    ax2.set_title("Peak Signal-to-Noise Ratio (Higher is Better)", fontsize=13, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for i, val in enumerate(mean_psnr):
        ax2.text(i, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "quality_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 3: Latency vs Quality scatter ---
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, m in enumerate(methods):
        ax.scatter(
            mean_latencies[i], mean_ssim[i],
            s=200, c=colors[i % len(colors)], edgecolors="black",
            linewidths=1.5, zorder=5, label=m,
        )
        ax.annotate(
            m, (mean_latencies[i], mean_ssim[i]),
            textcoords="offset points", xytext=(10, 10),
            fontsize=11, fontweight="bold",
        )

    ax.set_xlabel("Latency (ms)", fontsize=12)
    ax.set_ylabel("SSIM Quality", fontsize=12)
    ax.set_title("Latency vs Quality Trade-off", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "latency_vs_quality.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {figures_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Benchmark document enhancement pipeline")
    parser.add_argument("--runs", type=int, default=50, help="Timing iterations per method")
    parser.add_argument("--input-dir", type=str, default="assets/test_images")
    parser.add_argument("--output-dir", type=str, default="assets")
    args = parser.parse_args()

    run_benchmarks(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        runs=args.runs,
    )


if __name__ == "__main__":
    main()
