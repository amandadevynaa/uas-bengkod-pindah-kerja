import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cek Peluang Pindah Kerja", layout="wide")

# load model dan metadata
@st.cache_resource
def load_model():
    return joblib.load("model/best_model.pkl")

@st.cache_data
def load_metadata():
    with open("model/metadata.json") as f:
        return json.load(f)

@st.cache_data
def load_indeks_kota():
    df = pd.read_csv("UAS_DS_BENGKOD.csv")
    return df.groupby("kode_kota")["indeks_pembangunan_kota"].median().to_dict()

model = load_model()
meta = load_metadata()
indeks_kota = load_indeks_kota()

semua_kolom = meta["num_features"] + meta["cat_features"]

daftar_kota = sorted(meta["cat_options"]["kode_kota"], key=lambda k: int(k[1:]))
daftar_jurusan = meta["cat_options"]["jurusan"]
daftar_ukuran = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
daftar_jeda = ["Belum pernah", "1 th", "2 th", "3 th", "4 th", "> 4 th"]
daftar_linkedin = ["Tidak Pernah", "Kadang", "Sering"]

def hitung_peluang(data):
    df = pd.DataFrame([data])
    for kol in semua_kolom:
        if kol not in df.columns:
            df[kol] = np.nan
    return model.predict_proba(df[semua_kolom])[0][1]

# judul
st.markdown("## Cek Peluang Pindah Kerja")
st.caption(f"UAS Bengkel Koding Data Science | Model: {meta['nama_model']} ({meta['skenario']}) | "
           f"F1-Score: {meta['metrik_test']['F1-Score']:.3f}")

tab1, tab2 = st.tabs(["Cek Peserta", "Evaluasi Model"])

# tab 1 - input dan prediksi
with tab1:
    kiri, kanan = st.columns([3, 2], gap="large")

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
                kepuasan = st.slider("Skor kepuasan kerja", 30.0, 90.0, 70.0, step=0.1)
                kenaikan = st.number_input("Kenaikan gaji terakhir (%)", 0.0, 20.0, 10.0, step=0.5)
                linkedin = st.radio("Akses lamaran LinkedIn", daftar_linkedin, index=None, horizontal=True)

            tombol = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

    isian = [kode_kota, jurusan, ukuran, jeda, kepuasan, kenaikan, linkedin]
    if not tombol:
        with kanan:
            st.info("Isi semua data di sebelah kiri, lalu tekan **Prediksi**.")
    elif None in isian:
        with kanan:
            st.warning("Masih ada yang kosong, lengkapi dulu ya.")
    else:
        data_peserta = {
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": indeks_kota[kode_kota],
            "jurusan": jurusan,
            "ukuran_perusahaan": ukuran,
            "jeda_pindah_kerja_thn": daftar_jeda.index(jeda),
            "skor_kepuasan_kerja": kepuasan,
            "persentase_kenaikan_gaji": kenaikan,
            "akses_lamaran_linkedin": linkedin,
        }
        peluang = hitung_peluang(data_peserta)

        # cek pengaruh tiap input (dikosongkan satu-satu, lihat peluangnya berubah berapa)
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
        for nama, kol_list in input_dicek.items():
            data_coba = data_peserta.copy()
            for kol in kol_list:
                data_coba[kol] = np.nan
            pengaruh[nama] = (peluang - hitung_peluang(data_coba)) * 100
        pengaruh = pd.Series(pengaruh).sort_values()

        with kanan:
            with st.container(border=True):
                st.markdown("**Hasil prediksi**")
                st.metric("Peluang ingin pindah kerja", f"{peluang:.0%}")
                st.caption(f"Indeks kota {kode_kota}: {indeks_kota[kode_kota]:.3f}")
                if peluang >= 0.5:
                    st.write("Kategori: **Berisiko pindah**")
                else:
                    st.write("Kategori: **Cenderung bertahan**")
                st.progress(float(peluang))

            with st.container(border=True):
                st.markdown("**Data yang diinput**")
                ringkasan = pd.DataFrame({
                    "Isian": ["Kode kota", "Indeks kota", "Jurusan", "Ukuran perusahaan",
                              "Jeda pindah kerja", "Kepuasan kerja", "Kenaikan gaji", "LinkedIn"],
                    "Nilai": [kode_kota, f"{indeks_kota[kode_kota]:.3f}", jurusan, ukuran, jeda,
                              f"{kepuasan:.1f}", f"{kenaikan:.1f}%", linkedin],
                })
                st.dataframe(ringkasan, hide_index=True, use_container_width=True)

            with st.container(border=True):
                st.markdown("**Pengaruh tiap input**")
                st.caption("Positif = dorong pindah, negatif = bikin bertahan (dalam poin persen)")
                st.bar_chart(pengaruh, horizontal=True, height=260)

# tab 2 - evaluasi model
with tab2:
    metrik = meta["metrik_test"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{metrik['Accuracy']:.3f}")
    k2.metric("Precision", f"{metrik['Precision']:.3f}")
    k3.metric("Recall", f"{metrik['Recall']:.3f}")
    k4.metric("F1-Score", f"{metrik['F1-Score']:.3f}")

    hasil = pd.DataFrame(meta["perbandingan_model"])
    st.markdown("**F1-Score semua model**")
    st.bar_chart(hasil.pivot(index="Skenario", columns="Model", values="F1-Score"), stack=False)
    st.dataframe(hasil, hide_index=True)
    st.caption("Direct masih pakai kolom leakage dan data duplikat, "
               "jadi model terbaik dipilih dari Preprocessing/Tuning.")

    st.markdown("**Feature importance**")
    imp = pd.DataFrame(meta["feature_importance"]).set_index("fitur")
    st.bar_chart(imp, horizontal=True)

    st.markdown("**Parameter terbaik**")
    st.json(meta["best_params"])
