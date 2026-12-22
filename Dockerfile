FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    MODEL_PATH=models/best_dcbp.pkl \
    SCALER_PATH=models/scaler_convnext_base_224_aug4x.joblib \
    USE_TTA=true \
    ALLOWED_ORIGINS=* \
    TORCH_HOME=/app/.cache/torch

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY app ./app
COPY models ./models

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
