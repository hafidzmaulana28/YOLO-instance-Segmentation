from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "runs" / "kopi_yolo11n_seg" / "weights" / "best.pt"


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


st.set_page_config(page_title="Deteksi Biji Kopi Hijau", page_icon="☕", layout="wide")
st.title("Segmentasi dan Klasifikasi Biji Kopi Hijau")
st.write("Unggah gambar untuk melihat mask dan prediksi kelas setiap biji.")

weights_text = st.text_input("Lokasi model best.pt", value=str(DEFAULT_WEIGHTS))
weights_path = Path(weights_text)
if not weights_path.exists():
    st.info("Model belum ditemukan. Jalankan train.py terlebih dahulu, lalu pilih file best.pt dari folder runs.")
    st.stop()

confidence = st.slider("Batas confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
uploaded = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    model = load_model(str(weights_path.resolve()))
    image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    result = model.predict(image_bgr, conf=confidence, verbose=False)[0]
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    left, right = st.columns(2)
    with left:
        st.subheader("Gambar asli")
        st.image(image, use_container_width=True)
    with right:
        st.subheader("Hasil prediksi")
        st.image(annotated_rgb, use_container_width=True)

    counts = {"biji_normal": 0, "biji_berkulit_tanduk": 0}
    rows = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            name = result.names.get(class_id, str(class_id))
            confidence_value = float(box.conf.item())
            counts[name] = counts.get(name, 0) + 1
            rows.append({"Kelas": name, "Confidence": f"{confidence_value:.1%}"})
    st.subheader("Ringkasan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Biji normal", counts.get("biji_normal", 0))
    c2.metric("Biji berkulit tanduk", counts.get("biji_berkulit_tanduk", 0))
    c3.metric("Total objek", sum(counts.values()))
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.warning("Tidak ada objek yang terdeteksi pada batas confidence ini. Coba turunkan nilainya atau periksa gambar.")
