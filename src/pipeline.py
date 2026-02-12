"""Document Enhancement Pipeline orchestrator.

Combines quality analysis, denoising, enhancement, and OCR into a
single end-to-end pipeline with per-stage timing and metadata.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .quality_analyzer import QualityMetrics, analyze_quality
from .denoiser.hybrid import HybridDenoiser
from .enhancer import EnhancementMetrics, enhance
from .ocr_engine import OCREngine, OCROutput

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete output from the document enhancement pipeline."""

    enhanced_image: np.ndarray
    quality_before: QualityMetrics
    quality_after: QualityMetrics
    enhancement_metrics: EnhancementMetrics
    ocr_output: OCROutput
    timing: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def total_latency_ms(self) -> float:
        return self.timing.get("total_ms", 0.0)

    def summary(self) -> str:
        """Human-readable summary of pipeline results."""
        lines = [
            "=== Pipeline Result ===",
            f"Quality Before: {self.quality_before.summary()}",
            f"Quality After:  {self.quality_after.summary()}",
            f"Enhancement:    brightness {self.enhancement_metrics.brightness_gain_pct:+.1f}%, "
            f"contrast {self.enhancement_metrics.contrast_gain_pct:+.1f}%",
            f"OCR:            {len(self.ocr_output.results)} words, "
            f"mean confidence {self.ocr_output.mean_confidence:.2f}",
            f"Timing:         total {self.timing.get('total_ms', 0):.1f} ms "
            f"(denoise {self.timing.get('denoise_ms', 0):.1f} | "
            f"enhance {self.timing.get('enhance_ms', 0):.1f} | "
            f"ocr {self.timing.get('ocr_ms', 0):.1f})",
            f"Backend:        {self.metadata.get('denoise_backend', 'unknown')}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize to dictionary (excluding image data)."""
        return {
            "quality_before": self.quality_before.to_dict(),
            "quality_after": self.quality_after.to_dict(),
            "enhancement": self.enhancement_metrics.to_dict(),
            "ocr": self.ocr_output.to_dict(),
            "timing": self.timing,
            "metadata": self.metadata,
        }


class DocumentEnhancementPipeline:
    """End-to-end pipeline for enhancing document images.

    Stages:
        1. Quality analysis (pre-processing metrics)
        2. Denoising (CNN / classical / hybrid)
        3. Enhancement (CLAHE + sharpening + normalization)
        4. OCR text extraction

    Args:
        backend: Denoising backend - "cnn", "classical", or "hybrid".
        latency_budget_ms: Target latency for the denoiser.
        use_gpu: Use GPU for CNN denoising and OCR.
        ocr_backend: "easyocr" or "tesseract".
        weights_path: Path to pretrained U-Net weights.
        skip_ocr: If True, skip the OCR stage (useful for benchmarks).
    """

    def __init__(
        self,
        backend: str = "hybrid",
        latency_budget_ms: float = 30.0,
        use_gpu: bool = True,
        ocr_backend: str = "easyocr",
        weights_path: Optional[str] = None,
        skip_ocr: bool = False,
    ):
        self.backend = backend
        self.skip_ocr = skip_ocr

        # Initialize denoiser
        if backend == "hybrid":
            self._denoiser = HybridDenoiser(
                latency_budget_ms=latency_budget_ms,
                use_gpu=use_gpu,
                weights_path=weights_path,
            )
        elif backend == "cnn":
            self._denoiser = HybridDenoiser(
                latency_budget_ms=100.0,  # Force CNN path
                use_gpu=use_gpu,
                weights_path=weights_path,
            )
        else:  # classical
            self._denoiser = HybridDenoiser(
                latency_budget_ms=0.0,  # Force classical path
                use_gpu=use_gpu,
                weights_path=weights_path,
            )

        # Initialize OCR
        if not skip_ocr:
            self._ocr = OCREngine(
                backend=ocr_backend,
                use_gpu=use_gpu,
            )
        else:
            self._ocr = None

        self.config = {
            "backend": backend,
            "latency_budget_ms": latency_budget_ms,
            "use_gpu": use_gpu,
            "ocr_backend": ocr_backend,
            "skip_ocr": skip_ocr,
        }

    def process(self, image: np.ndarray) -> PipelineResult:
        """Run the full enhancement pipeline on an input image.

        Args:
            image: BGR uint8 image (H, W, 3).

        Returns:
            PipelineResult with enhanced image, metrics, OCR, and timing.
        """
        total_t0 = time.perf_counter()
        timing = {}

        # Stage 0: Quality analysis (before)
        t0 = time.perf_counter()
        quality_before = analyze_quality(image)
        timing["analyze_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 1: Denoising
        t0 = time.perf_counter()
        denoised, denoise_latency, backend_used = self._denoiser.denoise(image)
        timing["denoise_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 2: Enhancement
        t0 = time.perf_counter()
        enhanced, enhancement_metrics = enhance(denoised)
        timing["enhance_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 3: OCR
        t0 = time.perf_counter()
        if self._ocr is not None and self._ocr.is_available:
            ocr_output = self._ocr.extract_text(enhanced)
        else:
            ocr_output = OCROutput(backend_used="skipped" if self.skip_ocr else "unavailable")
        timing["ocr_ms"] = (time.perf_counter() - t0) * 1000

        # Quality analysis (after)
        quality_after = analyze_quality(enhanced)

        timing["total_ms"] = (time.perf_counter() - total_t0) * 1000

        metadata = {
            **self.config,
            "denoise_backend": backend_used,
            "image_shape": list(image.shape),
        }

        result = PipelineResult(
            enhanced_image=enhanced,
            quality_before=quality_before,
            quality_after=quality_after,
            enhancement_metrics=enhancement_metrics,
            ocr_output=ocr_output,
            timing=timing,
            metadata=metadata,
        )

        logger.info(f"Pipeline complete: {timing['total_ms']:.1f} ms total")
        return result
