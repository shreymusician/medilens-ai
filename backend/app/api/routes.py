from functools import lru_cache

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.scan import HealthResponse, OcrScanResponse, UploadAcceptedResponse
from app.services.ocr import MedicineOcrService, OcrServiceError, PaddleOcrEngine
from app.services.preprocessing import InvalidImageError
from app.services.uploads import read_and_validate_image

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    return HealthResponse()


@router.post("/api/v1/scans", response_model=UploadAcceptedResponse, status_code=202, tags=["scans"])
async def upload_medicine_image(
    image: UploadFile = File(..., description="A clear photo of a medicine strip, box, or bottle."),
    settings: Settings = Depends(get_settings),
) -> UploadAcceptedResponse:
    """Accept a medicine image; OCR processing is available at `/scans/ocr`."""
    uploaded = await read_and_validate_image(image, settings)
    return UploadAcceptedResponse(
        filename=uploaded.filename,
        content_type=uploaded.content_type,
        size_bytes=len(uploaded.data),
    )


@lru_cache
def get_ocr_service() -> MedicineOcrService:
    """Dependency boundary that lets endpoint tests use a deterministic OCR fake."""
    return MedicineOcrService(PaddleOcrEngine())


@router.post("/api/v1/scans/ocr", response_model=OcrScanResponse, tags=["scans"])
async def extract_medicine_text(
    image: UploadFile = File(..., description="A clear photo of a medicine strip, box, or bottle."),
    settings: Settings = Depends(get_settings),
    ocr_service: MedicineOcrService = Depends(get_ocr_service),
) -> OcrScanResponse:
    """Validate, preprocess, and OCR a medicine package without interpreting it."""
    uploaded = await read_and_validate_image(image, settings)
    try:
        extracted_text, lines = await run_in_threadpool(ocr_service.extract, uploaded.data)
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except OcrServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return OcrScanResponse(extracted_text=extracted_text, lines=lines, line_count=len(lines))
