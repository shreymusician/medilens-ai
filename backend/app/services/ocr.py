"""Reusable local OCR service backed by PaddleOCR."""

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from app.schemas.scan import BoundingBox, OcrLine
from app.services.preprocessing import preprocess_for_ocr


class OcrServiceError(RuntimeError):
    """Raised when the local OCR runtime cannot process an image."""


@runtime_checkable
class OcrEngine(Protocol):
    def extract_lines(self, image: np.ndarray) -> list[OcrLine]: ...


class PaddleOcrEngine:
    """Thin adapter around PaddleOCR v3's local `predict` API.

    Model setup is lazy so a health check can run before OCR model files are
    downloaded. PaddleOCR downloads its standard model on the first scan.
    """

    def __init__(self) -> None:
        self._engine: object | None = None

    def _get_engine(self) -> object:
        if self._engine is not None:
            return self._engine
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OcrServiceError("PaddleOCR is not installed. Install backend requirements first.") from exc

        self._engine = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            engine="paddle",
        )
        return self._engine

    def extract_lines(self, image: np.ndarray) -> list[OcrLine]:
        engine = self._get_engine()
        try:
            predictions = engine.predict(image)  # type: ignore[attr-defined]
        except Exception as exc:  # PaddleOCR exposes several backend-specific exception types.
            raise OcrServiceError("PaddleOCR could not read this image.") from exc

        lines: list[OcrLine] = []
        for prediction in predictions:
            payload = _prediction_payload(prediction)
            texts = payload.get("rec_texts", [])
            scores = payload.get("rec_scores", [])
            boxes = payload.get("rec_boxes", [])
            for index, text in enumerate(texts):
                clean_text = str(text).strip()
                if not clean_text:
                    continue
                score = float(scores[index]) if index < len(scores) else 0.0
                box = _to_bounding_box(boxes[index]) if index < len(boxes) else None
                lines.append(OcrLine(text=clean_text, confidence=max(0.0, min(1.0, score)), bounding_box=box))
        return lines


class MedicineOcrService:
    """Coordinates preprocessing and OCR, with a dependency-injectable engine."""

    def __init__(self, engine: OcrEngine) -> None:
        self._engine = engine

    def extract(self, image_bytes: bytes) -> tuple[str, list[OcrLine]]:
        prepared_image = preprocess_for_ocr(image_bytes)
        lines = self._engine.extract_lines(prepared_image)
        return "\n".join(line.text for line in lines), lines


def _prediction_payload(prediction: object) -> Mapping[str, Sequence[object]]:
    """Normalise PaddleOCR's result object to its documented `res` payload."""
    if isinstance(prediction, Mapping):
        result = prediction.get("res", prediction)
    elif hasattr(prediction, "res"):
        result = getattr(prediction, "res")
    else:
        raise OcrServiceError("PaddleOCR returned an unsupported result format.")
    if not isinstance(result, Mapping):
        raise OcrServiceError("PaddleOCR returned an invalid result payload.")
    return result


def _to_bounding_box(raw_box: object) -> BoundingBox | None:
    """Convert PaddleOCR [left, top, right, bottom] boxes into API JSON."""
    if not isinstance(raw_box, (Sequence, np.ndarray)) or len(raw_box) != 4:
        return None
    return BoundingBox(left=int(raw_box[0]), top=int(raw_box[1]), right=int(raw_box[2]), bottom=int(raw_box[3]))
