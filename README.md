# Pilahi.ai — Pemilah Sampah Pintar

Website full-stack siap deploy online untuk mengklasifikasikan 9 jenis sampah (**RealWaste**) dari foto kamera HP/laptop atau upload file menggunakan **ConvNeXt-Base (frozen, 1.024-dim)** + **Divide-and-Conquer Backpropagation (`best_dcbp.pkl`, akurasi 91,69%)**.

## 1. File Model yang Wajib Dimasukkan
Salin file berikut ke dalam folder `models/`:
- `models/best_dcbp.pkl` (wajib)
- `models/scaler_convnext_base_224_aug4x.joblib` (sangat disarankan agar distribusi fitur 100% cocok dengan saat training)

## 2. Struktur Proyek
```text
pilahi-ai/
├── Dockerfile
├── .dockerignore
├── .env.example
├── requirements.txt
├── models/
│   ├── best_dcbp.pkl
│   └── scaler_convnext_base_224_aug4x.joblib
└── app/
    ├── __init__.py
    ├── main.py
    ├── model_loader.py
    ├── waste_info.py
    └── static/
        └── index.html
```

## 3. Jalankan Lokal
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Buka `http://localhost:8000`. Endpoint:
- `GET /` — antarmuka web Pilahi.ai
- `GET /health` — status server, daftar kelas, akurasi model
- `POST /api/predict` — `multipart/form-data` (`file`, maks 5 MB, JPG/PNG/WEBP)

## 4. Deploy Online Gratis / Murah

### A. Hugging Face Spaces (Docker — Direkomendasikan, Gratis & Mudah)
1. Buat Space baru → pilih SDK **Docker** (blank).
2. Push seluruh isi folder `pilahi-ai` ke repo Space (gunakan Git LFS untuk `best_dcbp.pkl` bila besar).
3. Hugging Face otomatis membaca `Dockerfile` dan mengekspos port **`7860`**.

### B. Render
1. Push folder `pilahi-ai` ke GitHub.
2. Buat **Web Service** baru → pilih repo → Environment **Docker**.
3. Atur environment variable opsional (`USE_TTA=true`, `ALLOWED_ORIGINS=*`). Render otomatis menyuntikkan `PORT`.

### C. Railway
1. Push folder `pilahi-ai` ke GitHub.
2. Klik **New Project → Deploy from GitHub repo** — Railway otomatis mendeteksi `Dockerfile` dan menyuntikkan `PORT`.
