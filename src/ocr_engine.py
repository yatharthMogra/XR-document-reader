"""OCR engine wrapper supporting EasyOCR (primary) and Tesseract (fallback).

Stage 3 of the pipeline: extracts text from enhanced document images
with confidence scoring and bounding box extraction.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Single OCR detection result."""

    text: str
    confidence: float          # [0.0, 1.0]
    bbox: list[list[int]]      # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]


@dataclass
class OCROutput:
    """Aggregated OCR output for a full image."""

    results: list[OCRResult] = field(default_factory=list)
    full_text: str = ""
    mean_confidence: float = 0.0
    backend_used: str = "none"

    def to_dict(self) -> dict:
        return {
            "full_text": self.full_text,
            "mean_confidence": round(self.mean_confidence, 4),
            "num_detections": len(self.results),
            "backend": self.backend_used,
            "words": [
                {
                    "text": r.text,
                    "confidence": round(r.confidence, 4),
                    "bbox": r.bbox,
                }
                for r in self.results
            ],
        }


class OCREngine:
    """Unified OCR interface with EasyOCR (GPU) and Tesseract (CPU) backends.

    Args:
        backend: "easyocr" (default, GPU-accelerated) or "tesseract" (CPU).
        languages: List of language codes (default: ["en"]).
        use_gpu: Whether to use GPU for EasyOCR.
    """

    def __init__(
        self,
        backend: str = "easyocr",
        languages: Optional[list[str]] = None,
        use_gpu: bool = True,
    ):
        self.languages = languages or ["en"]
        self.use_gpu = use_gpu
        self.backend = backend
        self._reader = None

        self._init_backend()

    def _init_backend(self) -> None:
        """Initialize the selected OCR backend."""
        if self.backend == "easyocr":
            try:
                import easyocr
                self._reader = easyocr.Reader(
                    self.languages,
                    gpu=self.use_gpu,
                    verbose=False,
                )
                logger.info(
                    f"EasyOCR initialized (languages={self.languages}, "
                    f"gpu={self.use_gpu})"
                )
            except ImportError:
                logger.warning("EasyOCR not installed. Falling back to tesseract.")
                self.backend = "tesseract"
                self._init_tesseract()
            except Exception as e:
                logger.warning(f"EasyOCR init failed: {e}. Falling back to tesseract.")
                self.backend = "tesseract"
                self._init_tesseract()

        elif self.backend == "tesseract":
            self._init_tesseract()

    def _init_tesseract(self) -> None:
        """Initialize Tesseract OCR backend."""
        try:
            import pytesseract
            # Quick check that tesseract binary is available
            pytesseract.get_tesseract_version()
            self._reader = pytesseract
            logger.info("Tesseract OCR initialized.")
        except Exception as e:
            logger.warning(f"Tesseract not available: {e}")
            self._reader = None

    @property
    def is_available(self) -> bool:
        """Whether any OCR backend is initialized."""
        return self._reader is not None

    def extract_text(self, image: np.ndarray) -> OCROutput:
        """Extract text from an image.

        Args:
            image: BGR uint8 image (H, W, 3).

        Returns:
            OCROutput with results, full text, and confidence scores.
        """
        if not self.is_available:
            logger.error("No OCR backend available.")
            return OCROutput(backend_used="none")

        if self.backend == "easyocr":
            return self._extract_easyocr(image)
        else:
            return self._extract_tesseract(image)

    def _extract_easyocr(self, image: np.ndarray) -> OCROutput:
        """Run EasyOCR on the image."""
        import cv2

        # EasyOCR expects RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raw_results = self._reader.readtext(rgb)

        results = []
        for bbox, text, confidence in raw_results:
            # Convert bbox to list of int pairs
            bbox_int = [[int(pt[0]), int(pt[1])] for pt in bbox]
            results.append(OCRResult(
                text=text,
                confidence=float(confidence),
                bbox=bbox_int,
            ))

        full_text = " ".join(r.text for r in results)
        mean_conf = (
            sum(r.confidence for r in results) / len(results) if results else 0.0
        )

        return OCROutput(
            results=results,
            full_text=full_text,
            mean_confidence=mean_conf,
            backend_used="easyocr",
        )

    def _extract_tesseract(self, image: np.ndarray) -> OCROutput:
        """Run Tesseract OCR on the image."""
        import cv2
        import pytesseract

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

        results = []
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if not text:
                continue

            confidence = float(data["conf"][i]) / 100.0
            if confidence < 0:
                continue

            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            bbox = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

            results.append(OCRResult(
                text=text,
                confidence=confidence,
                bbox=bbox,
            ))

        full_text = " ".join(r.text for r in results)
        mean_conf = (
            sum(r.confidence for r in results) / len(results) if results else 0.0
        )

        return OCROutput(
            results=results,
            full_text=full_text,
            mean_confidence=mean_conf,
            backend_used="tesseract",
        )
