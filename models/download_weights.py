#!/usr/bin/env python3
"""Download or generate pretrained U-Net Lite weights.

Usage:
    python models/download_weights.py [--train]

If --train is passed, trains a new model from scratch on synthetic data.
Otherwise, checks for existing weights and prints instructions.
"""

import argparse
import os
import sys

WEIGHTS_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "unet_lite.pth")
QUANTIZED_PATH = os.path.join(WEIGHTS_DIR, "unet_lite_int8.pth")


def main():
    parser = argparse.ArgumentParser(description="Manage U-Net Lite weights")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a new model from scratch using synthetic data",
    )
    args = parser.parse_args()

    if args.train:
        # Delegate to the training script
        sys.path.insert(0, os.path.join(os.path.dirname(WEIGHTS_DIR)))
        from scripts.train_unet import train

        train(
            output_path=WEIGHTS_PATH,
            quantized_path=QUANTIZED_PATH,
        )
    else:
        if os.path.exists(WEIGHTS_PATH):
            size_mb = os.path.getsize(WEIGHTS_PATH) / (1024 * 1024)
            print(f"[OK] Weights found: {WEIGHTS_PATH} ({size_mb:.1f} MB)")
        else:
            print("[!] No pretrained weights found.")
            print("    To train from scratch:")
            print("      python models/download_weights.py --train")
            print("    Or run the training script directly:")
            print("      python scripts/train_unet.py")
            print()
            print("    The pipeline will fall back to classical denoising without weights.")

        if os.path.exists(QUANTIZED_PATH):
            size_mb = os.path.getsize(QUANTIZED_PATH) / (1024 * 1024)
            print(f"[OK] Quantized weights found: {QUANTIZED_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
