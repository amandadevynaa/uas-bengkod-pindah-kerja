import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cek Peluang Pindah Kerja", layout="wide")


# ---------- load model dan data ----------
@st.cache_resource
def load_model():
    return joblib.load("model/best_model.pkl")


@st.cache_data
def load_metadata():
    with open("model/metadata.json") as f:
        return json.load(f)


@st.cache_data
def load_indeks_kota():
    # indeks pembangunan tiap kota diambil dari median di dataset
    df = pd.read_csv("UAS_DS_BENGKOD.csv")
    return df.groupby("kode_kota")["indeks_pembangunan_kota"].median().to_dict()


model = load_model()
meta = load_metadata()
indeks_kota = load_indeks_kota()

semua_kolom = meta["num_features"] + meta["cat_features"]

daftar_kota = sorted(meta["cat_options"]["kode_kota"], key=lambda kota: int(kota[1:]))
daftar_jurusan = meta["cat_options"]["jurusan"]
daftar_ukuran = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
daftar_jeda = ["Belum pernah", "1 th", "2 th", "3 th", "4 th", "> 4 th"]
daftar_linkedin = ["Tidak Pernah", "Kadang", "Sering"]


def hitung_peluang(data):
    # kolom yang tidak diinput dibiarkan kosong, nanti diisi imputer di pipeline
    df = pd.DataFrame([data])
    for kolom in semua_kolom:
        if kolom not in df.columns:
            df[kolom] = np.nan
    return model.predict_proba(df[semua_kolom])[0][1]


# ---------- judul ----------
st.markdown("## Cek Peluang Pindah Kerja")
st.caption(f"UAS Bengkel Koding Data Science | Model: {meta['nama_model']} ({meta['skenario']}) | "
           f"F1-Score: {meta['metrik_test']['F1-Score']:.3f}")

tab1, tab2 = st.tabs(["Cek Peserta", "Evaluasi Model"])

# ---------- tab 1: input dan hasil prediksi ----------
with tab1:
    kiri, kanan = st.columns([3, 2], gap="large")

    # semua input dikosongkan dulu, prediksi baru jalan setelah tombol ditekan
    with kiri:
        with st.form("form_peserta", border=False):
            with st.container(border=True):
                st.markdown("**1. Lokasi dan pendidikan**")
                kode_kota = st.selectbox("Kode kota", daftar_kota, index=None, placeholder="Pilih kode kota")
                jurusan = st.radio("Jurusan", daftar_jurusan, index=None, horizontal=True)

            with st.container(border=True):
                st.markdown("**2. Tempat kerja**")
                ukuran = st.selectbox("Ukuran perusahaan (jumlah karyawan)", daftar_ukuran,
                                      index=None, placeholder="Pilih ukuran perusahaan")
                jeda = st.selectbox("Jeda pindah kerja", daftar_jeda, index=None, placeholder="Pilih jeda")

            with st.container(border=True):
                st.markdown("**3. Perasaan terhadap pekerjaan**")
                kepuasan = st.number_input("Skor kepuasan kerja (30 - 90)", 30.0, 90.0, value=None,
                                           step=0.1, placeholder="Contoh: 70")
                kenaikan = st.number_input("Kenaikan gaji terakhir (%)", 0.0, 20.0, value=None,
                                           step=0.5, placeholder="Contoh: 10")
                linkedin = st.radio("Akses lamaran LinkedIn", daftar_linkedin, index=None, horizontal=True)

            tombol = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

    isian = [kode_kota, jurusan, ukuran, jeda, kepuasan, kenaikan, linkedin]
    if not tombol:
        with kanan:
            st.info("Isi semua data peserta di sebelah kiri, lalu tekan tombol **Prediksi**.")
    elif None in isian:
        with kanan:
            st.warning("Masih ada input yang kosong. Lengkapi dulu semua isian ya.")
    else:
        data_peserta = {
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": indeks_kota[kode_kota],
            "jurusan": jurusan,
            "ukuran_perusahaan": ukuran,
            "jeda_pindah_kerja_thn": daftar_jeda.index(jeda),  # Belum pernah = 0, > 4 th = 5
            "skor_kepuasan_kerja": kepuasan,
            "persentase_kenaikan_gaji": kenaikan,
            "akses_lamaran_linkedin": linkedin,
        }
        peluang = hitung_peluang(data_peserta)

        # pengaruh tiap input: input dikosongkan satu per satu,
        # lalu dilihat peluangnya berubah berapa
        input_dicek = {
            "Kode kota": ["kode_kota", "indeks_pembangunan_kota"],
            "Jurusan": ["jurusan"],
            "Ukuran perusahaan": ["ukuran_perusahaan"],
            "Jeda pindah kerja": ["jeda_pindah_kerja_thn"],
            "Kepuasan kerja": ["skor_kepuasan_kerja"],
            "Kenaikan gaji": ["persentase_kenaikan_gaji"],
            "LinkedIn": ["akses_lamaran_linkedin"],
        }
        pengaruh = {}
        for nama, kolom_list in input_dicek.items():
            data_coba = data_peserta.copy()
            for kolom in kolom_list:
                data_coba[kolom] = np.nan
            pengaruh[nama] = (peluang - hitung_peluang(data_coba)) * 100
        pengaruh = pd.Series(pengaruh).sort_values()

        with kanan:
            with st.container(border=True):
                st.markdown("**Hasil prediksi**")
                st.metric("Peluang ingin pindah kerja", f"{peluang:.0%}")
                st.caption(f"Indeks pembangunan kota {kode_kota}: {indeks_kota[kode_kota]:.3f}")
                if peluang >= 0.5:
                    st.write("Kategori: **Berisiko pindah**")
                else:
                    st.write("Kategori: **Cenderung bertahan**")
                st.progress(float(peluang))

            # ringkasan input supaya kelihatan data apa yang diprediksi
            with st.container(border=True):
                st.markdown("**Data yang diinput**")
                ringkasan = pd.DataFrame({
                    "Isian": ["Kode kota", "Indeks pembangunan kota", "Jurusan", "Ukuran perusahaan",
                              "Jeda pindah kerja", "Skor kepuasan kerja", "Kenaikan gaji terakhir",
                              "Akses lamaran LinkedIn"],
                    "Nilai": [kode_kota, f"{indeks_kota[kode_kota]:.3f}", jurusan, ukuran, jeda,
                              f"{kepuasan:.1f}", f"{kenaikan:.1f}%", linkedin],
                })
                st.dataframe(ringkasan, hide_index=True, use_container_width=True)

            with st.container(border=True):
                st.markdown("**Input mana yang paling berpengaruh?**")
                st.caption("Dalam poin persen. Positif = mendorong pindah, negatif = membuat bertahan.")
                st.bar_chart(pengaruh, horizontal=True, color="#ff4fa3", height=260)

# ---------- tab 2: evaluasi model ----------
with tab2:
    metrik = meta["metrik_test"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{metrik['Accuracy']:.3f}")
    k2.metric("Precision", f"{metrik['Precision']:.3f}")
    k3.metric("Recall", f"{metrik['Recall']:.3f}")
    k4.metric("F1-Score", f"{metrik['F1-Score']:.3f}")

    hasil = pd.DataFrame(meta["perbandingan_model"])
    st.markdown("**F1-Score 9 model (3 algoritma x 3 skenario)**")
    st.bar_chart(hasil.pivot(index="Skenario", columns="Model", values="F1-Score"), stack=False)
    st.dataframe(hasil, hide_index=True)
    st.caption("Skenario Direct masih memakai kolom leakage (sudah_ajukan_resign) dan data duplikat, "
               "jadi model terbaik dipilih dari skenario Preprocessing/Tuning.")

    st.markdown("**Feature importance**")
    importance = pd.DataFrame(meta["feature_importance"]).set_index("fitur")
    st.bar_chart(importance, horizontal=True, color="#ff4fa3")

    st.markdown("**Parameter terbaik hasil tuning**")
    st.json(meta["best_params"])
