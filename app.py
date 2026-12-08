"""Aplikasi Streamlit: Klasifikasi Jenis Sampah (CNN From Scratch vs Transfer Learning).

Mendukung upload gambar, kamera langsung, contoh test set, perbandingan dua model,
serta dashboard metrik evaluasi untuk Proyek Akhir AI for Education.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ==============================================================================
# 1. KONFIGURASI HALAMAN & DIREKTORI ASET
# ==============================================================================
st.set_page_config(
    page_title="Klasifikasi Sampah AI — CNN vs MobileNetV2",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "sample_images"
METADATA_PATH = MODELS_DIR / "evaluation_results_v3.json"
CNN_MODEL_PATH = MODELS_DIR / "model_cnn_v3.keras"
TL_MODEL_PATH = MODELS_DIR / "model_transfer_mobilenetv2_v3.keras"

# Informasi edukatif pemilahan sampah untuk konteks Artificial Intelligence for Education
WASTE_EDUCATION: Dict[str, Dict[str, str]] = {
    "organik": {
        "judul": "Sampah Organik (Hijau)",
        "keterangan": "Sampah yang mudah terurai secara alami oleh mikroorganisme.",
        "contoh": "Sisa makanan, kulit buah, sayuran, daun kering/segar, cangkang telur.",
        "penanganan": "Dapat diolah menjadi kompos, pupuk cair (eco-enzyme), atau pakan maggot.",
        "badge_color": "#2e7d32",
    },
    "anorganik": {
        "judul": "Sampah Anorganik (Kuning)",
        "keterangan": "Sampah yang sulit terurai secara alami namun banyak yang dapat didaur ulang.",
        "contoh": "Botol plastik, kemasan sachet/snack, kardus, kertas, kaleng, botol kaca.",
        "penanganan": "Bersihkan dan pilah berdasarkan material untuk disalurkan ke bank sampah/daur ulang.",
        "badge_color": "#f9a825",
    },
    "b3": {
        "judul": "Sampah B3 — Bahan Berbahaya & Beracun (Merah)",
        "keterangan": "Limbah yang mengandung zat berbahaya/beracun atau berisiko mencemari lingkungan.",
        "contoh": "Baterai bekas, lampu rusak, kaleng aerosol, botol bahan kimia/pembersih, obat kedaluwarsa, e-waste.",
        "penanganan": "Jangan dicampur ke tempat sampah biasa; simpan terpisah dan serahkan ke fasilitas pengelolaan limbah B3/e-waste.",
        "badge_color": "#c62828",
    },
}


# ==============================================================================
# 2. FUNGSI PEMUATAN METADATA, MODEL, DAN PREPROCESSING GAMBAR
# ==============================================================================
@st.cache_data
def load_metadata() -> Dict[str, object]:
    """Membaca metrik evaluasi dan konfigurasi kelas dari file JSON."""
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Memuat model CNN dan MobileNetV2...")
def load_models():
    """Memuat kedua model .keras sekali saja menggunakan cache agar hemat memori."""
    import tensorflow as tf

    # compile=False mempercepat pemuatan model dan mengurangi penggunaan RAM di Streamlit Cloud
    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)
    tl_model = tf.keras.models.load_model(TL_MODEL_PATH, compile=False)
    return cnn_model, tl_model


def preprocess_image(image: Image.Image, target_size: Tuple[int, int]) -> Tuple[Image.Image, np.ndarray]:
    """Memperbaiki orientasi EXIF, mengubah ke RGB, dan menyiapkan tensor [1, H, W, 3]."""
    # Perbaiki orientasi kamera HP agar gambar tidak terputar saat inferensi
    fixed_img = ImageOps.exif_transpose(image).convert("RGB")
    resized_img = fixed_img.resize(target_size, Image.Resampling.BILINEAR)
    # Kedua model sudah memiliki layer Rescaling internal, sehingga input berupa float32 rentang 0..255
    arr = np.asarray(resized_img, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)
    return fixed_img, batch


def predict_single(
    model, input_batch: np.ndarray, class_names: List[str]
) -> Tuple[str, float, Dict[str, float], float]:
    """Menjalankan inferensi satu gambar dan mengukur waktu prediksi (milidetik)."""
    t0 = time.perf_counter()
    probs = model.predict(input_batch, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0
    prob_map = {cls_name: float(probs[i]) * 100.0 for i, cls_name in enumerate(class_names)}
    return pred_label, confidence, prob_map, elapsed_ms


# ==============================================================================
# 3. KOMPONEN TAMPILAN HASIL PREDIKSI & EDUKASI
# ==============================================================================
def render_model_result(
    title: str,
    pred_label: str,
    confidence: float,
    prob_map: Dict[str, float],
    elapsed_ms: float,
) -> None:
    """Menampilkan kartu prediksi, confidence score, dan grafik probabilitas tiap kelas."""
    info = WASTE_EDUCATION[pred_label]
    st.markdown(f"#### {title}")
    st.markdown(
        f"""
        <div style="padding:14px 16px; border-radius:10px; border-left:6px solid {info['badge_color']}; background-color:rgba(128,128,128,0.08); margin-bottom:12px;">
            <div style="font-size:0.85rem; opacity:0.8;">Hasil Prediksi</div>
            <div style="font-size:1.45rem; font-weight:700; text-transform:uppercase;">{pred_label}</div>
            <div style="font-size:0.95rem;">Tingkat Keyakinan: <b>{confidence:.2f}%</b> &bull; Waktu: <b>{elapsed_ms:.1f} ms</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob_df = pd.DataFrame(
        {
            "Kategori": [k.upper() for k in prob_map],
            "Probabilitas (%)": [round(v, 2) for v in prob_map.values()],
        }
    )
    st.bar_chart(prob_df.set_index("Kategori"), height=210, use_container_width=True)


def render_education_panel(pred_label: str) -> None:
    """Menampilkan panduan edukatif pemilahan sampah sesuai kategori hasil prediksi."""
    info = WASTE_EDUCATION[pred_label]
    st.info(
        f"**{info['judul']}**\n\n"
        f"- **Deskripsi:** {info['keterangan']}\n"
        f"- **Contoh:** {info['contoh']}\n"
        f"- **Saran Penanganan:** {info['penanganan']}"
    )


# ==============================================================================
# 4. ANTARMUKA UTAMA APLIKASI STREAMLIT
# ==============================================================================
def main() -> None:
    metadata = load_metadata()
    class_names: List[str] = list(metadata["class_names"])
    img_size = tuple(metadata["img_size"])

    st.title("♻️ Klasifikasi Jenis Sampah Berbasis AI")
    st.caption(
        "Proyek Akhir Artificial Intelligence for Education — "
        "Perbandingan CNN (*From Scratch*) dan Transfer Learning (`MobileNetV2`)"
    )

    # Sidebar untuk memilih mode perbandingan model & informasi ringkas dataset
    with st.sidebar:
        st.header("⚙️ Pengaturan Inferensi")
        model_mode = st.radio(
            "Pilih Model Prediksi:",
            options=[
                "Bandingkan Kedua Model",
                "Transfer Learning (MobileNetV2)",
                "CNN (From Scratch)",
            ],
            index=0,
        )
        st.divider()
        st.subheader("📦 Ringkasan Dataset")
        counts = metadata["dataset_counts"]
        st.write(f"- **Train:** {counts['train']} gambar")
        st.write(f"- **Validation:** {counts['val']} gambar")
        st.write(f"- **Test:** {counts['test']} gambar")
        st.write(f"- **Kelas:** {', '.join([c.upper() for c in class_names])}")
        st.caption(f"Dilatih dengan TensorFlow `{metadata.get('tensorflow_version', '-')}`")

    tab_predict, tab_eval, tab_about = st.tabs(
        ["🔍 Uji Prediksi Gambar", "📊 Perbandingan & Evaluasi Model", "ℹ️ Tentang Proyek"]
    )

    # --------------------------------------------------------------------------
    # TAB 1: UJI PREDIKSI GAMBAR
    # --------------------------------------------------------------------------
    with tab_predict:
        st.write(
            "Unggah foto sampah, ambil langsung dari kamera, atau pilih salah satu contoh dari *test set* "
            "untuk melihat hasil klasifikasi ke dalam kategori **Organik**, **Anorganik**, atau **B3**."
        )

        input_source = st.radio(
            "Sumber Gambar:",
            options=["Upload Gambar", "Kamera Langsung", "Contoh Test Set"],
            horizontal=True,
        )

        selected_image: Image.Image | None = None
        selected_caption = ""

        if input_source == "Upload Gambar":
            uploaded_file = st.file_uploader(
                "Pilih file foto sampah (.jpg, .jpeg, .png, .webp)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded_file is not None:
                selected_image = Image.open(uploaded_file)
                selected_caption = f"File diunggah: {uploaded_file.name}"

        elif input_source == "Kamera Langsung":
            camera_photo = st.camera_input("Ambil foto objek sampah")
            if camera_photo is not None:
                selected_image = Image.open(camera_photo)
                selected_caption = "Foto dari kamera"

        else:
            sample_options = {
                "Anorganik — Botol Plastik": SAMPLES_DIR / "anorganik_botol.jpg",
                "B3 — Kaleng Aerosol": SAMPLES_DIR / "b3_aerosol.jpg",
                "Organik — Daun Segar": SAMPLES_DIR / "organik_daun.jpg",
            }
            chosen_sample = st.selectbox("Pilih contoh gambar test:", list(sample_options.keys()))
            sample_path = sample_options[chosen_sample]
            if sample_path.exists():
                selected_image = Image.open(sample_path)
                selected_caption = f"Contoh Test Set: {chosen_sample}"

        if selected_image is not None:
            fixed_img, input_batch = preprocess_image(selected_image, img_size)
            cnn_model, tl_model = load_models()

            col_img, col_res = st.columns([1, 2], gap="large")
            with col_img:
                st.image(fixed_img, caption=selected_caption, use_container_width=True)

            with col_res:
                if model_mode == "Bandingkan Kedua Model":
                    c1, c2 = st.columns(2)
                    cnn_pred, cnn_conf, cnn_probs, cnn_ms = predict_single(
                        cnn_model, input_batch, class_names
                    )
                    tl_pred, tl_conf, tl_probs, tl_ms = predict_single(
                        tl_model, input_batch, class_names
                    )
                    with c1:
                        render_model_result(
                            "🧠 CNN (From Scratch)", cnn_pred, cnn_conf, cnn_probs, cnn_ms
                        )
                    with c2:
                        render_model_result(
                            "🚀 Transfer Learning (MobileNetV2)", tl_pred, tl_conf, tl_probs, tl_ms
                        )

                    st.markdown("##### 💡 Rekomendasi Edukasi Pemilahan (Acuan Model Terbaik: MobileNetV2)")
                    render_education_panel(tl_pred)

                elif model_mode == "Transfer Learning (MobileNetV2)":
                    tl_pred, tl_conf, tl_probs, tl_ms = predict_single(
                        tl_model, input_batch, class_names
                    )
                    render_model_result(
                        "🚀 Transfer Learning (MobileNetV2)", tl_pred, tl_conf, tl_probs, tl_ms
                    )
                    render_education_panel(tl_pred)

                else:
                    cnn_pred, cnn_conf, cnn_probs, cnn_ms = predict_single(
                        cnn_model, input_batch, class_names
                    )
                    render_model_result(
                        "🧠 CNN (From Scratch)", cnn_pred, cnn_conf, cnn_probs, cnn_ms
                    )
                    render_education_panel(cnn_pred)
        else:
            st.info("Silakan pilih atau unggah gambar terlebih dahulu untuk memulai prediksi.")

    # --------------------------------------------------------------------------
    # TAB 2: PERBANDINGAN & EVALUASI MODEL
    # --------------------------------------------------------------------------
    with tab_eval:
        st.subheader("Tabel Perbandingan Performa pada Test Set (15 Gambar)")
        metrics_data = metadata["metrics"]
        cnn_m = metrics_data["CNN"]
        tl_m = metrics_data["Transfer Learning"]

        comp_df = pd.DataFrame(
            {
                "Metrik": [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-Score",
                    "Waktu Training (detik)",
                ],
                "CNN (From Scratch)": [
                    cnn_m["Accuracy"],
                    cnn_m["Precision"],
                    cnn_m["Recall"],
                    cnn_m["F1-Score"],
                    cnn_m["Waktu Training (detik)"],
                ],
                "Transfer Learning (MobileNetV2)": [
                    tl_m["Accuracy"],
                    tl_m["Precision"],
                    tl_m["Recall"],
                    tl_m["F1-Score"],
                    tl_m["Waktu Training (detik)"],
                ],
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.subheader("Visualisasi Perbandingan Metrik Klasifikasi")
        chart_df = pd.DataFrame(
            {
                "CNN (From Scratch)": [
                    cnn_m["Accuracy"],
                    cnn_m["Precision"],
                    cnn_m["Recall"],
                    cnn_m["F1-Score"],
                ],
                "Transfer Learning (MobileNetV2)": [
                    tl_m["Accuracy"],
                    tl_m["Precision"],
                    tl_m["Recall"],
                    tl_m["F1-Score"],
                ],
            },
            index=["Accuracy", "Precision", "Recall", "F1-Score"],
        )
        st.bar_chart(chart_df, height=320, use_container_width=True)

        st.subheader("Confusion Matrix pada Test Set")
        cm_col1, cm_col2 = st.columns(2)
        labels_upper = [c.upper() for c in class_names]

        with cm_col1:
            st.markdown("**CNN (From Scratch)**")
            cm_cnn_df = pd.DataFrame(
                metadata["confusion_matrices"]["CNN"],
                index=[f"Asli: {l}" for l in labels_upper],
                columns=[f"Pred: {l}" for l in labels_upper],
            )
            st.dataframe(cm_cnn_df, use_container_width=True)

        with cm_col2:
            st.markdown("**Transfer Learning (MobileNetV2)**")
            cm_tl_df = pd.DataFrame(
                metadata["confusion_matrices"]["Transfer Learning"],
                index=[f"Asli: {l}" for l in labels_upper],
                columns=[f"Pred: {l}" for l in labels_upper],
            )
            st.dataframe(cm_tl_df, use_container_width=True)

        st.subheader("Ringkasan Analisis")
        st.markdown(
            """
            - **Model Terbaik:** **Transfer Learning (`MobileNetV2`)** unggul dengan Accuracy **86,67%** dan F1-Score **86,11%**, dibanding CNN (*from scratch*) dengan Accuracy **66,67%** dan F1-Score **64,53%**.
            - **Faktor Penentu:** Pada dataset foto langsung berskala kecil (`140` gambar latih), representasi fitur *pretrained* ImageNet membantu `MobileNetV2` mengenali tekstur dan bentuk objek lintas latar belakang yang beragam.
            - **Trade-off Waktu & Ukuran:** CNN *from scratch* lebih ringan (`5,97 MB`) dan lebih cepat dilatih (`106,55` detik), sedangkan `MobileNetV2` berukuran `22,60 MB` dan butuh `130,68` detik tetapi memberikan akurasi jauh lebih tinggi.
            """
        )

    # --------------------------------------------------------------------------
    # TAB 3: TENTANG PROYEK
    # --------------------------------------------------------------------------
    with tab_about:
        st.subheader("Tentang Proyek Akhir")
        st.markdown(
            """
            Aplikasi ini dikembangkan untuk mata kuliah **Artificial Intelligence for Education** dengan tujuan
            membantu edukasi pemilahan sampah (**Organik**, **Anorganik**, dan **B3**) secara visual.

            - **Sumber Dataset:** 184 foto objek sampah yang diambil langsung menggunakan kamera ponsel (tanpa gambar internet atau dataset publik), terbagi menjadi `140` train, `29` validation, dan `15` test.
            - **Model 1 — CNN (*From Scratch*):** 5 blok `Conv2D + MaxPooling2D` + `Flatten` + `Dense(64)` yang dilatih dari nol pada resolusi `224×224`.
            - **Model 2 — Transfer Learning:** `MobileNetV2` *pretrained* ImageNet dengan skema 2 tahap (*Feature Extraction* + *Fine-Tuning* 30 layer teratas).
            """
        )


if __name__ == "__main__":
    main()
