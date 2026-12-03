# MediLens AI

Reads the text printed on medicine strips, boxes and bottles from a photo.

## Pipeline

1. **Validate** the uploaded image
2. **Preprocess** it with Pillow and OpenCV
3. **Extract** raw text with PaddleOCR on the CPU

Images are not stored, and the text is not medically interpreted.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service check |
| POST | `/api/v1/scans` | Validate an uploaded image |
| POST | `/api/v1/scans/ocr` | Validate, preprocess and return OCR text |

## Run it

```bash
cd backend
python -m venv .venv
# activate the environment, then:
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Interactive docs: `http://localhost:8000/docs`. Run tests with `pytest`. See [backend/README.md](backend/README.md) for platform notes.

**Stack:** Python, FastAPI, OpenCV, Pillow, PaddleOCR, pytest
