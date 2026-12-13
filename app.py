
# CSS tampilan aplikasi
st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

/* Warna teks */
.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stMarkdown,
[data-testid="stWidgetLabel"] {
    color: #1e293b;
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

/* Tombol */
div.stButton > button {
    background: #2563eb;
    color: white !important;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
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
