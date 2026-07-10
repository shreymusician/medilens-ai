from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.api.routes import get_ocr_service
from app.main import app
from app.schemas.scan import OcrLine
from app.services.ocr import MedicineOcrService

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_scan_accepts_jpeg_upload() -> None:
    response = client.post(
        "/api/v1/scans",
        files={"image": ("medicine.jpg", b"fake-image-bytes", "image/jpeg")},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "accepted"
    assert body["filename"] == "medicine.jpg"
    assert body["size_bytes"] == len(b"fake-image-bytes")


def test_scan_rejects_non_image_upload() -> None:
    response = client.post(
        "/api/v1/scans",
        files={"image": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415


class FakeOcrEngine:
    def extract_lines(self, image: object) -> list[OcrLine]:
        return [
            OcrLine(text="PARACETAMOL 500 MG", confidence=0.98),
            OcrLine(text="EXP 10/2027", confidence=0.96),
        ]


def _valid_png() -> bytes:
    image = Image.new("RGB", (24, 12), color="white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_ocr_endpoint_returns_extracted_text() -> None:
    app.dependency_overrides[get_ocr_service] = lambda: MedicineOcrService(FakeOcrEngine())
    try:
        response = client.post(
            "/api/v1/scans/ocr",
            files={"image": ("strip.png", _valid_png(), "image/png")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "extracted_text": "PARACETAMOL 500 MG\nEXP 10/2027",
        "lines": [
            {"text": "PARACETAMOL 500 MG", "confidence": 0.98, "bounding_box": None},
            {"text": "EXP 10/2027", "confidence": 0.96, "bounding_box": None},
        ],
        "line_count": 2,
    }


def test_ocr_endpoint_rejects_invalid_image_bytes() -> None:
    app.dependency_overrides[get_ocr_service] = lambda: MedicineOcrService(FakeOcrEngine())
    try:
        response = client.post(
            "/api/v1/scans/ocr",
            files={"image": ("broken.png", b"not-a-png", "image/png")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
