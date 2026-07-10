from dataclasses import dataclass

from fastapi import HTTPException, UploadFile, status

from app.core.config import Settings

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


@dataclass(frozen=True)
class UploadedImage:
    filename: str
    content_type: str
    data: bytes


async def read_and_validate_image(upload: UploadFile, settings: Settings) -> UploadedImage:
    """Read one browser upload and enforce the MVP's file boundary.

    Images are kept in memory for now; the OCR module consumes the returned
    bytes directly, so this MVP does not persist health-related images.
    """
    if upload.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a JPEG, PNG, or WebP image.",
        )

    data = await upload.read(settings.max_upload_size_bytes + 1)
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded image is empty.")
    if len(data) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image must be {settings.max_upload_size_mb} MB or smaller.",
        )

    return UploadedImage(
        filename=upload.filename or "medicine-image",
        content_type=upload.content_type,
        data=data,
    )
