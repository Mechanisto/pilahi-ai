from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.model_loader import PilahiModelService

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("pilahi.api")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MODEL_PATH = os.getenv("MODEL_PATH", "models/best_dcbp.pkl")
ONNX_PATH = os.getenv("ONNX_PATH", "models/feature_extractor.onnx")
SCALER_PATH = os.getenv("SCALER_PATH", "models/scaler_convnext_base_224_aug4x.joblib")
USE_TTA = os.getenv("USE_TTA", "true").strip().lower() in {"1", "true", "yes"}
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
service = PilahiModelService(
    model_path=MODEL_PATH,
    onnx_path=ONNX_PATH,
    scaler_path=SCALER_PATH,
    use_tta=USE_TTA,
    load_backbone=True,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Pilahi.ai server and loading models...")
    try:
        service.load()
        logger.info("Pilahi.ai model ready!")
    except Exception as exc:
        logger.exception("Failed to load model at startup: %s", exc)
        raise
    yield
    logger.info("Shutting down Pilahi.ai server.")


app = FastAPI(
    title="Pilahi.ai API",
    description="API klasifikasi dan pemilahan sampah pintar berbasis ConvNeXt-Base + DCBP.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
async def health():
    return {
        "status": "ok" if service.is_ready else "loading",
        "model": "ConvNeXt-Base + DCBP",
        "layer_dims": list(service.layer_dims),
        "classes": service.classes,
        "accuracy": service.accuracy,
        "scaler_loaded": service.scaler is not None,
        "tta_enabled": service.use_tta,
        "device": service.device,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Model sedang dimuat, silakan coba beberapa saat lagi.")

    ext = os.path.splitext(file.filename or "")[1].lower()
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_MIME_TYPES and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Format file tidak didukung. Gunakan gambar JPG, PNG, atau WEBP.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Ukuran file melebihi batas maksimal 5 MB. Kompres atau pilih gambar lain.",
        )

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.verify()
        image = Image.open(io.BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="File bukan gambar yang valid atau rusak.",
        )

    try:
        result = service.predict_image(image)
        return JSONResponse(content=result)
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat menganalisis gambar. Silakan coba lagi.",
        )
