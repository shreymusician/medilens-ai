from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class UploadAcceptedResponse(BaseModel):
    """Temporary response contract until the OCR pipeline is connected."""

    status: str = "accepted"
    filename: str = Field(description="Original client-supplied filename")
    content_type: str
    size_bytes: int
    message: str = "Image received. OCR processing will be connected in the next module."


class BoundingBox(BaseModel):
    left: int
    top: int
    right: int
    bottom: int


class OcrLine(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)
    bounding_box: BoundingBox | None = None


class OcrScanResponse(BaseModel):
    """Raw OCR output. Medicine interpretation belongs to the later AI module."""

    extracted_text: str
    lines: list[OcrLine]
    line_count: int
