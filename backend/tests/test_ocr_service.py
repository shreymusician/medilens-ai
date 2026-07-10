from io import BytesIO

import numpy as np
from PIL import Image

from app.schemas.scan import OcrLine
from app.services.ocr import MedicineOcrService, PaddleOcrEngine
from app.services.preprocessing import preprocess_for_ocr


def _png_bytes(width: int = 40, height: int = 20) -> bytes:
    image = Image.new("RGB", (width, height), color="white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_preprocessing_returns_an_enhanced_bgr_image() -> None:
    image = preprocess_for_ocr(_png_bytes())

    assert image.ndim == 3
    assert image.shape[2] == 3
    assert max(image.shape[:2]) == 1600


class CapturingEngine:
    def __init__(self) -> None:
        self.image: np.ndarray | None = None

    def extract_lines(self, image: np.ndarray) -> list[OcrLine]:
        self.image = image
        return [OcrLine(text="BATCH AB123", confidence=0.9)]


def test_ocr_service_preprocesses_before_delegating_to_engine() -> None:
    engine = CapturingEngine()
    service = MedicineOcrService(engine)

    text, lines = service.extract(_png_bytes())

    assert engine.image is not None
    assert text == "BATCH AB123"
    assert lines[0].confidence == 0.9


class FakePaddleRuntime:
    def predict(self, image: np.ndarray) -> list[dict[str, dict[str, object]]]:
        return [
            {
                "res": {
                    "rec_texts": ["CETIRIZINE 10 MG"],
                    "rec_scores": [0.99],
                    "rec_boxes": [[4, 8, 120, 28]],
                }
            }
        ]


def test_paddle_adapter_normalises_documented_v3_response() -> None:
    engine = PaddleOcrEngine()
    engine._engine = FakePaddleRuntime()

    lines = engine.extract_lines(np.zeros((10, 10, 3), dtype=np.uint8))

    assert lines == [
        OcrLine(
            text="CETIRIZINE 10 MG",
            confidence=0.99,
            bounding_box={"left": 4, "top": 8, "right": 120, "bottom": 28},
        )
    ]
