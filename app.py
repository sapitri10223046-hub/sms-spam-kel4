import re
import pandas as pd
import streamlit as st
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# Konfigurasi halaman web
st.set_page_config(
    page_title="Deteksi SMS Spam",
    page_icon="📩",
    layout="centered"
)

# Cache model supaya tidak melatih ulang setiap kali tombol diklik
@st.cache_resource
def load_model_and_tools():
    # 1. Load dataset bersih hasil Anggota 1
    df = pd.read_csv("data_sms_clean.csv")
    df = df.dropna(subset=["teks_clean", "label_biner"]).reset_index(drop=True)
    df["teks_clean"] = df["teks_clean"].astype(str)
    df["label_biner"] = df["label_biner"].astype(int)

    X = df["teks_clean"]
    y = df["label_biner"]

    # 2. Split data & latih TF-IDF + SVM (LinearSVC)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    X_train_tfidf = tfidf.fit_transform(X_train)

    model = LinearSVC(C=1.0, random_state=42)
    model.fit(X_train_tfidf, y_train)

    # 3. Siapkan preprocessing Sastrawi
    stopword = StopWordRemoverFactory().create_stop_word_remover()
    stemmer = StemmerFactory().create_stemmer()

    return tfidf, model, stopword, stemmer

tfidf, model, stopword, stemmer = load_model_and_tools()

def clean_text_inference(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # hapus link
    text = re.sub(r'[^a-z\s]', ' ', text)       # ambil huruf saja
    text = re.sub(r'\s+', ' ', text).strip()
    text = stopword.remove(text)
    text = stemmer.stem(text)
    return text

# Tampilan Antarmuka Web
st.title("📩 Deteksi Pesan Spam pada Layanan SMS Berbahasa Indonesia")
st.write(
    "Demo klasifikasi SMS (**Normal** vs **Spam**) menggunakan pembobotan "
    "**TF-IDF** dan model Machine Learning (**SVM LinearSVC**)."
)

# Contoh cepat (bisa langsung diklik atau di-copy)
with st.expander("Lihat contoh SMS untuk dicoba"):
    st.code("[PROMO] Paket internet 5GB hanya Rp 25.000 berlaku 30 hari. Aktifkan sekarang!", language=None)
    st.code("Assalamualaikum, tugas kelompoknya sudah dikumpulkan ya?", language=None)
    st.code("Selamat nomor Anda terpilih mendapatkan hadiah undian, hubungi nomor ini.", language=None)

# Input pengguna
pesan_sms = st.text_area(
    "Masukkan Pesan SMS:",
    height=130,
    placeholder="Ketik atau tempel isi pesan SMS berbahasa Indonesia di sini..."
)

if st.button("Cek SMS", type="primary"):
    if not pesan_sms or not pesan_sms.strip():
        st.warning("Silakan masukkan teks SMS terlebih dahulu.")
    else:
        teks_bersih = clean_text_inference(pesan_sms)
        if not teks_bersih:
            st.info("Hasil Klasifikasi: **NORMAL (0)**")
            st.write("Keterangan: Teks setelah dibersihkan kosong/tidak memuat kata fitur.")
        else:
            vektor = tfidf.transform([teks_bersih])
            pred = int(model.predict(vektor)[0])

            st.subheader("Hasil Klasifikasi")
            if pred == 1:
                st.error("🚨 **SPAM (1)**")
            else:
                st.success("✅ **NORMAL (0)**")

            st.write(f"**Keterangan:** Prediksi label numerik: `{pred}`")
            st.write(f"**Hasil Preprocessing (`teks_clean`):** `{teks_bersih}`")