
import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import plotly.express as px
from datetime import datetime

# ==========================================
# 1. KONFIGURASI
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
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label {
    color: #ffffff !important;
}

.main-header {
    background: linear-gradient(
        120deg, #102a43, #1d4ed8, #2563eb
    );
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px rgba(37,99,235,.2);
}

.main-header h1 {
    color: white !important;
    font-size: 38px;
    font-weight: 800;
}

.main-header p {
    color: #dbeafe !important;
    font-size: 17px;
}

[data-testid="stMetric"] {
    background: #172033;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
}

.stNumberInput input {
    background: #172033 !important;
    color: white !important;
    border: 1px solid #334155 !important;
    border-radius: 9px !important;
}

div.stButton > button {
    background: linear-gradient(90deg,#2563eb,#3b82f6);
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #1d4ed8;
    color: white !important;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 25px;
    font-weight: bold;
    color: white !important;
    margin: 15px 0;
}

.info-card {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 13px;
    padding: 20px;
}

hr {
    border-color: #334155 !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_apel.keras")

try:
    model = load_model()
except Exception as e:
    st.error("Model tidak berhasil dimuat.")
    st.code(str(e))
    st.stop()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div class="main-header">
    <h1>🍎 Apple Quality Prediction</h1>
    <p>
        Sistem Klasifikasi Kualitas Buah Apel
        Berbasis Artificial Neural Network
    </p>
    <b>Model: ANN Architecture 64-32-2</b>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. NAVIGASI
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard",
    "🍎 Prediksi",
    "📋 Riwayat",
    "ℹ️ Tentang Model"
])


# ==========================================
# 7. DASHBOARD
# ==========================================

with tab1:

    st.subheader("📊 Dashboard Overview")

    st.write(
        "Ringkasan performa model klasifikasi "
        "kualitas buah apel."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Validation Accuracy",
            "93.33%"
        )

    with col2:
        st.metric(
            "Test Accuracy",
            "92.67%"
        )

    with col3:
        st.metric(
            "Test Loss",
            "0.2685"
        )

    with col4:
        st.metric(
            "Total Prediksi",
            len(st.session_state.history)
        )

    st.divider()

    st.subheader("📈 Distribusi Hasil Prediksi")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        distribusi = (
            df["Hasil"]
            .value_counts()
            .reindex(["BAD", "GOOD"], fill_value=0)
            .reset_index()
        )

        distribusi.columns = ["Kelas", "Jumlah"]

        fig = px.pie(
            distribusi,
            names="Kelas",
            values="Jumlah",
            color="Kelas",
            color_discrete_map={
                "BAD": "#ef4444",
                "GOOD": "#22c55e"
            },
            hole=0.55
        )

        fig.update_layout(
            paper_bgcolor="#080d18",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info(
            "Belum ada data prediksi. "
            "Silakan lakukan prediksi terlebih dahulu."
        )

    st.subheader("🧠 Informasi Arsitektur ANN")

    col1, col2, col3 = st.columns(3)

    col1.metric("Input Layer", "7 Neuron")
    col2.metric("Hidden Layer", "64 - 32")
    col3.metric("Output Layer", "2 Neuron")

    st.caption(
        "Performa model ditampilkan berdasarkan "
        "hasil evaluasi model yang telah dilakukan."
    )


# ==========================================
# 8. HALAMAN PREDIKSI
# ==========================================

with tab2:

    st.subheader("🍎 Input Karakteristik Apel")

    st.write(
        "Masukkan tujuh karakteristik apel "
        "untuk mendapatkan hasil klasifikasi."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            size = st.number_input(
                "Size",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

            weight = st.number_input(
                "Weight",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

            sweetness = st.number_input(
                "Sweetness",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

            crunchiness = st.number_input(
                "Crunchiness",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

        with col2:

            juiciness = st.number_input(
                "Juiciness",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

            ripeness = st.number_input(
                "Ripeness",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

            acidity = st.number_input(
                "Acidity",
                value=0.0,
                step=0.01,
                format="%.4f"
            )

        submit = st.form_submit_button(
            "🔍 PREDIKSI KUALITAS APEL"
        )

    if submit:

        data = np.array([[
            size,
            weight,
            sweetness,
            crunchiness,
            juiciness,
            ripeness,
            acidity
        ]], dtype=np.float32)

        if np.all(data == 0):
            st.warning(
                "Semua input masih bernilai nol. "
                "Pastikan data yang dimasukkan benar."
            )

        else:

            hasil = model.predict(data, verbose=0)[0]

            prediksi = int(np.argmax(hasil))

            probabilitas = float(hasil[prediksi]) * 100

            kelas = "GOOD" if prediksi == 1 else "BAD"

            st.session_state.last_prediction = {
                "Hasil": kelas,
                "Probabilitas": probabilitas,
                "BAD": float(hasil[0]) * 100,
                "GOOD": float(hasil[1]) * 100
            }

            st.session_state.history.append({
                "Waktu": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Size": size,
                "Weight": weight,
                "Sweetness": sweetness,
                "Crunchiness": crunchiness,
                "Juiciness": juiciness,
                "Ripeness": ripeness,
                "Acidity": acidity,
                "Hasil": kelas,
                "Probabilitas": probabilitas
            })

    # Menampilkan hasil terakhir

    if st.session_state.last_prediction is not None:

        hasil_akhir = st.session_state.last_prediction

        st.divider()

        st.subheader("📊 Hasil Prediksi")

        if hasil_akhir["Hasil"] == "GOOD":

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

        col1, col2 = st.columns(2)

        col1.metric(
            "Probabilitas Prediksi",
            f"{hasil_akhir['Probabilitas']:.2f}%"
        )

        col2.metric(
            "Kelas Prediksi",
            hasil_akhir["Hasil"]
        )

        st.subheader("Probabilitas Setiap Kelas")

        st.write(
            f"BAD: {hasil_akhir['BAD']:.2f}%"
        )

        st.progress(
            min(1.0, max(0.0, hasil_akhir["BAD"] / 100))
        )

        st.write(
            f"GOOD: {hasil_akhir['GOOD']:.2f}%"
        )

        st.progress(
            min(1.0, max(0.0, hasil_akhir["GOOD"] / 100))
        )


# ==========================================
# 9. HALAMAN RIWAYAT
# ==========================================

with tab3:

    st.subheader("📋 Riwayat Prediksi")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.write(
            f"Total prediksi: {len(df)}"
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Riwayat CSV",
            data=csv,
            file_name="riwayat_prediksi_apel.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Hapus Semua Riwayat"):

            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()

    else:

        st.info(
            "Belum terdapat riwayat prediksi."
        )


# ==========================================
# 10. TENTANG MODEL
# ==========================================

with tab4:

    st.subheader("ℹ️ Tentang Sistem")

    st.markdown("""
    ### Apple Quality Prediction

    Aplikasi ini merupakan sistem klasifikasi
    kualitas buah apel menggunakan metode
    Artificial Neural Network (ANN).

    ### Karakteristik Input

    1. Size
    2. Weight
    3. Sweetness
    4. Crunchiness
    5. Juiciness
    6. Ripeness
    7. Acidity

    ### Arsitektur Model

    - Input: 7 fitur
    - Hidden Layer 1: 64 neuron
    - Hidden Layer 2: 32 neuron
    - Output: 2 kelas (BAD dan GOOD)

    ### Evaluasi Model

    - Validation Accuracy: 93.33%
    - Test Accuracy: 92.67%
    - Test Loss: 0.2685

    ### Keterangan Kelas

    - BAD: Kualitas apel diklasifikasikan buruk.
    - GOOD: Kualitas apel diklasifikasikan baik.
    """)

    st.info(
        "Prediksi menggunakan model ANN yang telah dilatih "
        "sebelumnya dan disimpan dalam format Keras."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown("""
<center>
    <p style="color:#94a3b8;">
        🍎 Apple Quality Prediction |
        Artificial Neural Network Classification System
    </p>
</center>
""", unsafe_allow_html=True)
