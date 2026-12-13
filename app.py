
import streamlit as st
import numpy as np
import tensorflow as tf

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Apple Quality Prediction",
    page_icon="🍎",
    layout="wide"
)

# ==========================================
# 2. CSS DARK MODERN DASHBOARD
# ==========================================
st.markdown("""
<style>
.stApp {
    background: #080d18;
    color: #ffffff;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp .stMarkdown,
.stApp [data-testid="stWidgetLabel"] p {
    color: #f1f5f9 !important;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #ffffff !important;
    font-weight: 700;
}

.main-title {
    background: linear-gradient(120deg, #102a43, #1d4ed8, #2563eb);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 30px;
    box-shadow: 0 8px 30px rgba(37,99,235,0.20);
}

.main-title h1 {
    color: #ffffff !important;
    font-size: 38px;
    margin-bottom: 12px;
}

.main-title p {
    color: #dbeafe !important;
    font-size: 17px;
}

.main-title b {
    color: #ffffff !important;
}

/* Input angka */
.stNumberInput input {
    background-color: #172033 !important;
    color: #ffffff !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}

/* Tombol prediksi */
div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white !important;
    border: none;
    border-radius: 12px;
    height: 52px;
    width: 100%;
    font-size: 16px;
    font-weight: 700;
    transition: 0.3s;
    box-shadow: 0 5px 18px rgba(37,99,235,0.25);
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #2563eb);
    transform: translateY(-2px);
}

/* Kartu hasil */
.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    color: white !important;
    font-size: 24px;
    font-weight: bold;
    box-shadow: 0 8px 20px rgba(0,0,0,0.25);
}

/* Kartu metric */
[data-testid="stMetric"] {
    background: #172033;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #2563eb;
}

hr {
    border-color: #334155 !important;
}

.stCaption {
    color: #94a3b8 !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MEMUAT MODEL ANN
# ==========================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_apel.keras")

model = load_model()


# ==========================================
# 4. HEADER DASHBOARD
# ==========================================
st.markdown("""
<div class="main-title">
    <h1>🍎 Apple Quality Prediction</h1>
    <p>
        Sistem Klasifikasi Kualitas Buah Apel
        Berbasis Artificial Neural Network
    </p>
    <b>Model: ANN Architecture 64-32</b>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. INPUT KARAKTERISTIK APEL
# ==========================================
st.subheader("📋 Input Karakteristik Apel")

st.write(
    "Masukkan tujuh karakteristik apel "
    "untuk melakukan proses klasifikasi."
)

col1, col2 = st.columns(2)

with col1:
    size = st.number_input(
        "Size", value=0.0, format="%.2f"
    )
    weight = st.number_input(
        "Weight", value=0.0, format="%.2f"
    )
    sweetness = st.number_input(
        "Sweetness", value=0.0, format="%.2f"
    )
    crunchiness = st.number_input(
        "Crunchiness", value=0.0, format="%.2f"
    )

with col2:
    juiciness = st.number_input(
        "Juiciness", value=0.0, format="%.2f"
    )
    ripeness = st.number_input(
        "Ripeness", value=0.0, format="%.2f"
    )
    acidity = st.number_input(
        "Acidity", value=0.0, format="%.2f"
    )

st.divider()


# ==========================================
# 6. PROSES PREDIKSI
# ==========================================
if st.button("🔍 PREDIKSI KUALITAS APEL"):

    data = np.array([[
        size,
        weight,
        sweetness,
        crunchiness,
        juiciness,
        ripeness,
        acidity
    ]], dtype=np.float32)

    # Validasi input
    if np.all(data == 0):
        st.warning("Silakan masukkan karakteristik apel terlebih dahulu.")

    else:
        hasil = model.predict(data, verbose=0)[0]

        prediksi = np.argmax(hasil)
        probabilitas = hasil[prediksi] * 100

        st.subheader("📊 Hasil Prediksi")

        # Menampilkan hasil
        if prediksi == 1:
            st.markdown("""
            <div class="result-card"
            style="background:linear-gradient(90deg,#15803d,#22c55e);">
                ✓ KUALITAS APEL: GOOD
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-card"
            style="background:linear-gradient(90deg,#b91c1c,#ef4444);">
                ✕ KUALITAS APEL: BAD
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        # Informasi hasil
        col3, col4 = st.columns(2)

        with col3:
            st.metric(
                "Probabilitas Prediksi",
                f"{probabilitas:.2f}%"
            )

        with col4:
            st.metric(
                "Kelas Prediksi",
                "GOOD" if prediksi == 1 else "BAD"
            )

        # Probabilitas setiap kelas
        st.write("### Probabilitas Setiap Kelas")

        st.write(f"BAD: {hasil[0]*100:.2f}%")
        st.progress(float(hasil[0]))

        st.write(f"GOOD: {hasil[1]*100:.2f}%")
        st.progress(float(hasil[1]))


# ==========================================
# 7. FOOTER
# ==========================================
st.divider()

st.caption(
    "Apple Quality Prediction | "
    "Artificial Neural Network Classification System"
)
