
# 1. Import library
import streamlit as st
import numpy as np
import tensorflow as tf

# 2. Konfigurasi halaman
st.set_page_config(
    page_title="Apple Quality Prediction",
    page_icon="🍎",
    layout="wide"
)

# 3. CSS tampilan
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stMarkdown {
    color: #1e293b;
}

.main-title {
    background: linear-gradient(120deg, #102a43, #2563eb);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}

.main-title h1 {
    color: white !important;
}

.main-title p {
    color: #dbeafe !important;
}

.stNumberInput label {
    color: #1e293b !important;
    font-weight: 600;
}

.stNumberInput input {
    color: #1e293b !important;
    background-color: white !important;
}

div.stButton > button {
    background: #2563eb;
    color: white !important;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

.result-card {
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    color: white !important;
    font-size: 24px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# 4. Memuat model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_apel.keras")

model = load_model()
# Header aplikasi
st.markdown("""
<div class="main-title">
    <h1>🍎 Apple Quality Prediction</h1>
    <p>Sistem Klasifikasi Kualitas Buah Apel Berbasis ANN</p>
    <b>Model: ANN Architecture 64-32</b>
</div>
""", unsafe_allow_html=True)
