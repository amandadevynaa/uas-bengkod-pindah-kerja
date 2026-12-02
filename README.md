# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

UAS Bengkel Koding Data Science, Universitas Dian Nuswantoro.

Model ini memprediksi apakah seorang peserta pelatihan data science **ingin pindah kerja**
(`ingin_pindah_kerja`: 1 = ya, 0 = tidak). Ada 9 model yang dibandingkan: 3 kategori model
(Logistic Regression, Random Forest, dan Voting Classifier) dikali 3 skenario (Direct,
Preprocessing, dan Hyperparameter Tuning). Model terbaik di-deploy ke Streamlit.

## Isi Repository

| File | Keterangan |
|---|---|
| `UAS_Bengkod_Pindah_Kerja.ipynb` | Notebook lengkap: EDA, 9 model, perbandingan, dan penyimpanan model |
| `app.py` | Aplikasi Streamlit |
| `requirements.txt` | Dependensi aplikasi |
| `model/best_model.pkl` | Pipeline preprocessing dan model terbaik |
| `model/metadata.json` | Pilihan input, metrik, dan feature importance untuk aplikasi |
| `UAS_DS_BENGKOD.csv` | Dataset ([Kaggle](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja)) |

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Link

- Aplikasi Streamlit: *(isi setelah deploy)*
