# MediLens AI backend

The backend is intentionally built in modules. It validates a medicine image,
preprocesses it with Pillow and OpenCV, then uses PaddleOCR to return raw text.
It does not persist images or interpret text with an AI model.

## Run locally

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

For the local CPU OCR runtime, PaddleOCR's official installation instructions
require PaddlePaddle's CPU package index. Use this instead if `pip install -r`
cannot find the PaddlePaddle wheel for your platform:

```powershell
pip install -r requirements.txt --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

The interactive API documentation is available at `http://localhost:8000/docs`.

## Test

```powershell
cd backend
pytest
```

## Current endpoints

- `GET /health`
- `POST /api/v1/scans` — validates an uploaded image; useful for upload-contract testing.
- `POST /api/v1/scans/ocr` — validates, preprocesses, and returns OCR text as JSON.

## OCR runtime

PaddleOCR is configured for local CPU inference and downloads its standard OCR
model on the first real scan. This is not done by the automated tests: they
inject a deterministic OCR engine so tests remain fast and network-independent.
