import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pindah Kerja", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model/best_model.pkl")


@st.cache_data
def load_metadata():
    with open("model/metadata.json") as f:
        return json.load(f)


model = load_model()
meta = load_metadata()
opsi = meta["cat_options"]
stat = meta["num_stats"]


def angka(label, col, step=1.0):
    s = stat[col]
    return st.number_input(label, float(s["min"]), float(s["max"]), float(s["median"]), step=step)


def pilih(label, col, boleh_kosong=False):
    pilihan = opsi[col] + (["Tidak diketahui"] if boleh_kosong else [])
    return st.selectbox(label, pilihan)


# ---------------- sidebar
st.sidebar.header("Info Model")
st.sidebar.write(f"Model: **{meta['nama_model']}** ({meta['skenario']})")
for k, v in meta["metrik_test"].items():
    st.sidebar.write(f"{k}: **{v:.3f}**")
st.sidebar.caption("UAS Bengkel Koding Data Science - UDINUS")

st.title("Prediksi Keinginan Pindah Kerja")
st.write("Isi data peserta pelatihan, lalu klik **Prediksi** untuk melihat apakah peserta "
         "kemungkinan ingin pindah kerja atau tidak.")

tab1, tab2, tab3 = st.tabs(["Prediksi", "Performa Model", "Penjelasan Fitur"])

# ---------------- tab prediksi
with tab1:
    with st.form("form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Profil")
            kode_kota = pilih("Kode kota", "kode_kota")
            indeks = angka("Indeks pembangunan kota (0-1)", "indeks_pembangunan_kota", 0.01)
            jenis_kelamin = pilih("Jenis kelamin", "jenis_kelamin", True)
            pendidikan = pilih("Pendidikan", "pendidikan", True)
            jurusan = pilih("Jurusan", "jurusan", True)
            status_kuliah = pilih("Status kuliah", "status_kuliah", True)
        with c2:
            st.subheader("Pekerjaan")
            pengalaman_relevan = pilih("Pengalaman relevan", "pengalaman_relevan")
            lama_pengalaman = angka("Lama pengalaman (tahun, 21 = >20)", "lama_pengalaman_thn")
            jeda_pindah = angka("Jeda pindah kerja (tahun, 0 = belum pernah, 5 = >4)", "jeda_pindah_kerja_thn")
            ukuran = pilih("Ukuran perusahaan", "ukuran_perusahaan", True)
            tipe = pilih("Tipe perusahaan", "tipe_perusahaan", True)
        with c3:
            st.subheader("Kepuasan & Pelatihan")
            kepuasan = angka("Skor kepuasan kerja", "skor_kepuasan_kerja")
            kenaikan = angka("Kenaikan gaji (%)", "persentase_kenaikan_gaji", 0.5)
            gaji = angka("Estimasi gaji bulanan (juta)", "estimasi_gaji_bulanan_juta", 0.5)
            jam = angka("Jam pelatihan", "jam_pelatihan")
            modul = angka("Jumlah modul selesai", "jumlah_modul_selesai")
            sertifikasi = pilih("Sertifikasi IT", "sertifikasi_it")
            linkedin = pilih("Akses lamaran kerja di LinkedIn", "akses_lamaran_linkedin")

        submit = st.form_submit_button("Prediksi")

    if submit:
        input_data = {
            "indeks_pembangunan_kota": indeks, "lama_pengalaman_thn": lama_pengalaman,
            "jeda_pindah_kerja_thn": jeda_pindah, "jam_pelatihan": jam, "jumlah_modul_selesai": modul,
            "skor_kepuasan_kerja": kepuasan, "persentase_kenaikan_gaji": kenaikan,
            "estimasi_gaji_bulanan_juta": gaji, "kode_kota": kode_kota, "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan, "status_kuliah": status_kuliah, "pendidikan": pendidikan,
            "jurusan": jurusan, "ukuran_perusahaan": ukuran, "tipe_perusahaan": tipe, "sertifikasi_it": sertifikasi,
            "akses_lamaran_linkedin": linkedin,
        }
        input_data = {k: (np.nan if v == "Tidak diketahui" else v) for k, v in input_data.items()}
        df_input = pd.DataFrame([input_data])
        df_input = df_input[meta["num_features"] + meta["cat_features"]]

        pred = model.predict(df_input)[0]
        proba = model.predict_proba(df_input)[0][1]

        if pred == 1:
            st.error(f"Peserta diprediksi **INGIN PINDAH KERJA** (probabilitas {proba:.1%})")
        else:
            st.success(f"Peserta diprediksi **TIDAK INGIN PINDAH KERJA** (probabilitas pindah {proba:.1%})")
        st.progress(float(proba))

        with st.expander("Data yang diinput"):
            st.dataframe(df_input.T.astype(str))

# ---------------- tab performa model
with tab2:
    st.subheader("Perbandingan 9 Model")
    hasil = pd.DataFrame(meta["perbandingan_model"])
    st.dataframe(hasil, hide_index=True)
    st.bar_chart(hasil.pivot(index="Model", columns="Skenario", values="F1-Score"), stack=False)
    st.caption("Skenario Direct masih memakai kolom leakage (sudah_ajukan_resign) dan data duplikat, "
               "jadi model terbaik dipilih dari skenario Preprocessing/Tuning.")

    if meta["best_params"]:
        st.subheader("Parameter Terbaik")
        st.json(meta["best_params"])

    st.subheader("Feature Importance")
    imp = pd.DataFrame(meta["feature_importance"]).set_index("fitur")
    st.bar_chart(imp, horizontal=True)

# ---------------- tab penjelasan fitur
with tab3:
    st.table(pd.DataFrame({
        "Fitur": ["Indeks pembangunan kota", "Lama pengalaman", "Jeda pindah kerja", "Ukuran perusahaan",
                  "Tipe perusahaan", "Skor kepuasan kerja", "Kenaikan gaji", "Estimasi gaji",
                  "Jam pelatihan", "Modul selesai", "Sertifikasi IT", "Akses lamaran LinkedIn"],
        "Keterangan": ["Tingkat kemajuan kota tempat tinggal (0-1)",
                       "Total pengalaman kerja dalam tahun",
                       "Jarak tahun antara pekerjaan sebelumnya dan sekarang",
                       "Jumlah karyawan di perusahaan saat ini",
                       "Jenis perusahaan tempat bekerja sekarang",
                       "Seberapa puas peserta dengan pekerjaannya",
                       "Persentase kenaikan gaji terakhir",
                       "Perkiraan gaji per bulan (juta rupiah)",
                       "Jumlah jam pelatihan yang sudah diikuti",
                       "Jumlah modul pelatihan yang sudah selesai",
                       "Sertifikasi IT yang dimiliki",
                       "Seberapa sering peserta melihat lowongan kerja di LinkedIn"],
    }))
    st.info("Pilih 'Tidak diketahui' kalau datanya tidak ada. Model sudah dilatih untuk menangani data kosong.")
