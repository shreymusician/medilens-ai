"""Image decoding and conservative enhancement for medicine-package OCR."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class InvalidImageError(ValueError):
    """Raised when bytes labelled as an image cannot actually be decoded."""


def preprocess_for_ocr(image_bytes: bytes) -> np.ndarray:
    """Return an enhanced BGR image suitable for OCR.

    The same processing works for the reflective text on strips and the printed
    text found on bottles or boxes. It intentionally preserves colour rather
    than thresholding hard, because aggressive binarisation often loses text on
    printed medicine packaging.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
            rgb = np.asarray(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("The upload could not be decoded as an image.") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]
    if not height or not width:
        raise InvalidImageError("The upload contains no image pixels.")

    # Small phone images benefit from enlargement; avoid enlarging every photo.
    longest_side = max(height, width)
    if longest_side < 1600:
        scale = 1600 / longest_side
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # CLAHE improves faded embossing and low-contrast expiry text without
    # turning coloured package artwork into high-contrast noise.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
