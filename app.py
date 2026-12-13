
import streamlit as st
import numpy as np
import tensorflow as tf

# Konfigurasi halaman
st.set_page_config(
    page_title="Apple Quality Prediction",
    page_icon="🍎",
    layout="wide"
)

# CSS tampilan

.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

/* Warna seluruh teks */
.stApp, 
.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stMarkdown,
[data-testid="stWidgetLabel"] {
    color: #1e293b !important;
}

/* Header utama */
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

/* Input */
.stNumberInput label {
    color: #1e293b !important;
    font-weight: 600;
}

.stNumberInput input {
    color: #1e293b !important;
    background-color: white !important;
}

/* Tombol prediksi */
div.stButton > button {
    background: #2563eb;
    color: white !important;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #1d4ed8;
    color: white !important;
}

/* Kartu hasil */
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

# Memuat model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_apel.keras")

model = load_model()

# Header
st.markdown("""
<div class="main-title">
    <h1>🍎 Apple Quality Prediction</h1>
    <p>Sistem Klasifikasi Kualitas Buah Apel Berbasis Artificial Neural Network</p>
    <b>Model: ANN Architecture 64-32</b>
</div>
""", unsafe_allow_html=True)

st.subheader("📋 Input Karakteristik Apel")
st.write("Masukkan tujuh karakteristik apel untuk melakukan prediksi.")

# Input dua kolom
col1, col2 = st.columns(2)

with col1:
    size = st.number_input("Size", value=0.0, format="%.4f")
    weight = st.number_input("Weight", value=0.0, format="%.4f")
    sweetness = st.number_input("Sweetness", value=0.0, format="%.4f")
    crunchiness = st.number_input("Crunchiness", value=0.0, format="%.4f")

with col2:
    juiciness = st.number_input("Juiciness", value=0.0, format="%.4f")
    ripeness = st.number_input("Ripeness", value=0.0, format="%.4f")
    acidity = st.number_input("Acidity", value=0.0, format="%.4f")

st.divider()

# Prediksi
if st.button("🔍 PREDIKSI KUALITAS APEL"):

    data = np.array([[
        size, weight, sweetness,
        crunchiness, juiciness,
        ripeness, acidity
    ]], dtype=np.float32)

    hasil = model.predict(data, verbose=0)[0]

    prediksi = np.argmax(hasil)
    probabilitas = hasil[prediksi] * 100

    st.subheader("📊 Hasil Prediksi")

    if prediksi == 1:
        st.markdown("""
        <div class="result-card" style="background:#16a34a;">
            ✓ KUALITAS APEL: GOOD
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-card" style="background:#dc2626;">
            ✕ KUALITAS APEL: BAD
        </div>
        """, unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    with col3:
        st.metric("Probabilitas Prediksi", f"{probabilitas:.2f}%")

    with col4:
        st.metric("Kelas Prediksi", "GOOD" if prediksi == 1 else "BAD")

    st.write("### Probabilitas Setiap Kelas")
    st.progress(float(hasil[0]))
    st.caption(f"BAD: {hasil[0]*100:.2f}%")

    st.progress(float(hasil[1]))
    st.caption(f"GOOD: {hasil[1]*100:.2f}%")

st.divider()

st.caption("Sistem klasifikasi kualitas apel menggunakan Artificial Neural Network.")
