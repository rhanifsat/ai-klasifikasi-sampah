# Klasifikasi Jenis Sampah AI (CNN vs MobileNetV2)

Aplikasi web interaktif berbasis **Streamlit** untuk proyek akhir *Artificial Intelligence for Education*: membandingkan performa **CNN (From Scratch)** dan **Transfer Learning (MobileNetV2)** dalam mengklasifikasikan gambar sampah ke 3 kategori (`anorganik`, `b3`, `organik`).

## Struktur Folder
- `app.py` — Aplikasi utama Streamlit (uji prediksi, kamera langsung, contoh test set, dan evaluasi model).
- `requirements.txt` — Dependensi Python untuk Streamlit Community Cloud (`tensorflow-cpu==2.21.0`).
- `models/` — Bobot model terlatih (`model_cnn_v3.keras`, `model_transfer_mobilenetv2_v3.keras`) dan metrik evaluasi (`evaluation_results_v3.json`).
- `sample_images/` — Contoh gambar *test set* untuk pengujian cepat.
- `.streamlit/config.toml` — Konfigurasi tema dan batas ukuran unggahan.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub baru dan unggah seluruh isi folder `streamlit_app/` ini ke root repository (atau unggah folder proyek lalu arahkan *Main file path* ke `klasifikasi_sampah/streamlit_app/app.py`).
2. Buka https://share.streamlit.io (https://streamlit.io/cloud) dan login dengan GitHub.
3. Klik **Create app** → pilih repository & branch.
4. Set **Main file path** ke `app.py` (jika isi `streamlit_app/` di root repo).
5. Klik **Advanced settings** → pilih **Python version `3.11` atau `3.12`** (wajib kompatibel dengan `tensorflow-cpu==2.21.0`).
6. Klik **Deploy**.
