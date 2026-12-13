
import streamlit as st
import numpy as np
import tensorflow as tf

# Memuat model ANN
model = tf.keras.models.load_model("model_apel.keras")

st.title("Klasifikasi Kualitas Buah Apel")
st.write("Prediksi kualitas apel menggunakan ANN")

st.subheader("Masukkan Karakteristik Apel")

size = st.number_input("Size", value=0.0)
weight = st.number_input("Weight", value=0.0)
sweetness = st.number_input("Sweetness", value=0.0)
crunchiness = st.number_input("Crunchiness", value=0.0)
juiciness = st.number_input("Juiciness", value=0.0)
ripeness = st.number_input("Ripeness", value=0.0)
acidity = st.number_input("Acidity", value=0.0)

if st.button("Prediksi Kualitas"):
    data = np.array([[
        size, weight, sweetness,
        crunchiness, juiciness, ripeness, acidity
    ]])

    hasil = model.predict(data, verbose=0)
    prediksi = np.argmax(hasil, axis=1)[0]

    if prediksi == 1:
        st.success("Kualitas Apel: GOOD")
    else:
        st.error("Kualitas Apel: BAD")
