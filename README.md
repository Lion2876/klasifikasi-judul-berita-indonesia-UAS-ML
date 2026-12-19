# Klasifikasi Otomatis Kategori Judul Berita Berbahasa Indonesia dengan Asisten Keputusan Redaksi

Proyek Akhir Machine Learning (**Informatika, Fakultas Teknik, Universitas Bengkulu**) yang membangun sistem klasifikasi otomatis **9 kategori judul berita berbahasa Indonesia** (`news`, `hot`, `finance`, `travel`, `inet`, `health`, `oto`, `food`, `sport`) dengan antarmuka web **Streamlit ("Asisten Redaksi")** di mana keputusan akhir tetap berada di tangan pengguna.

- **Sumber Dataset:** [ibamibrahim/dataset-judul-berita-indonesia](https://github.com/ibamibrahim/dataset-judul-berita-indonesia) (`detik_news_title.csv`, periode 1 Januari – 13 Juni 2020)
- **Split Data Anti-Leakage:** `train_5000.csv` (5.000 data latih + 5-Fold Stratified CV) dan `test_10000.csv` (10.000 data uji *hold-out*, 0 duplikasi judul antar-split). Hanya kolom `title` yang digunakan sebagai fitur (`url` dan `date` dikeluarkan untuk mencegah *target leakage*).

---

## Anggota Kelompok & Pembagian Tanggung Jawab

| Anggota | Nama / NPM | Peran Utama | Status & Berkas Kontribusi |
| :--- | :--- | :--- | :--- |
| **Anggota 1** | Muhammad Abel Cakrawangsa (`G1A024077`) | Data & Masalah | `Latar_Belakang_Gambaran_dan_Tujuan_Sistem_ML.docx`, `Exploratory data analysis.pdf`, `train_5000.csv`, `test_10000.csv` *(catatan: kode/notebook EDA belum diunggah)* |
| **Anggota 2** | Gusti Revalion Putrada (`G1A024081`) | Model & Evaluasi | `Eksperimen_Model_dan_Evaluasi_Anggota2.ipynb`, `best_model_news_classifier.joblib`, `model_metadata.json`, `panduan_integrasi_streamlit.py`, `contoh_data_uji_prototipe.csv`, `Catatan_Serah_Terima_Anggota2_ke_Anggota3.pdf`, `visualisasi_evaluasi/*.png` |
| **Anggota 3** | Nayla Viona Azahra (`G1A024045`) | Produk & Pengguna | `Proposal_Kelompok_ML.docx`, `app_v1.py`, `app.py`, `hasil_uji/*.csv`, `Laporan_Kelompok_ML.docx`, `Logbook_dan_Refleksi_Kelompok_ML.docx` |

---

## Ringkasan Performa Model pada `test_10000.csv` ($N = 10.000$)

Pemilihan model dilakukan secara adil melalui **5-Fold Stratified Cross-Validation** pada `train_5000.csv`, lalu diuji satu kali pada `test_10000.csv`. Karena ketimpangan kelas sebesar **13,27 : 1** (`news` 35,56% vs `sport` 2,68%), **Macro F1-Score** dijadikan acuan utama bersama *Accuracy*.

| Tahap / Model | CV Accuracy (5-Fold) | CV Macro F1 | Test Accuracy | Test Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`DummyClassifier` Mayoritas `news`) | 35,56% | 0,0583 | 35,57% | 0,0583 | 0,1867 |
| Desain Awal: Multinomial NB (Word TF-IDF) | 72,08% | 0,6392 | 73,67% | 0,6612 | 0,7264 |
| Desain Awal: Logistic Regression (Word TF-IDF) | 73,32% | 0,6767 | 74,97% | 0,7013 | 0,7494 |
| Iterasi Hybrid: Logistic Regression (Word+Char) | 75,08% | 0,6993 | 76,61% | 0,7124 | 0,7639 |
| Iterasi Hybrid: Multinomial NB (Word+Char) | 75,28% | 0,6900 | 77,20% | 0,7143 | 0,7700 |
| Iterasi Hybrid: Calibrated LinearSVC (Word+Char) | 76,02% | 0,7095 | 77,27% | 0,7214 | 0,7686 |
| **Model Terbaik: Soft-Voting Ensemble (Hybrid Word+Char)** | **76,80%** | **0,7146** | **78,47%** | **0,7318** | **0,7823** |

- **Top-2 Accuracy:** **89,81%** | **Top-3 Accuracy:** **94,04%**
- Pada `confidence >= 50%` (85,96% data uji), akurasi mencapai **84,45%**; di bawah `50%` akurasinya **41,88%**; dan pada judul sangat pendek ($\le 4$ kata) akurasinya **48,72%**.

![Perbandingan Metrik Model](visualisasi_evaluasi/01_perbandingan_metrik_model.png)

![Confusion Matrix Model Terbaik](visualisasi_evaluasi/04_confusion_matrix_model_terbaik.png)

---

## Prototipe "Asisten Redaksi" & Hasil Uji Pengguna

Aplikasi Streamlit dibangun di `app.py` (memuat model melalui `panduan_integrasi_streamlit.py`) dengan fitur utama:
- **Lampu Status Keyakinan Berjenjang:** 🔴 Wajib ditinjau (`confidence < 50%` atau judul $\le 4$ kata), 🟡 Periksa pilihan lain (`50–74%`, pilihan desain antarmuka), 🟢 Model cukup yakin ($\ge 75\%$).
- **Rekomendasi Top-3 Kategori & Kata Penentu:** Menampilkan 3 kandidat kategori beserta bobot kata/sub-kata pendorong prediksi.
- **Pencatatan Keputusan Akhir:** Pengguna tetap memilih kategori akhir yang disimpan ke `hasil_uji/log_keputusan.csv`.
- **Uji 5 Peserta Simulasi (`app_v1.py`):** Dikerjakan 10 judul per peserta (5 manual vs 5 bantuan model; data di `hasil_uji/uji_pengguna.csv` dan `hasil_uji/umpan_balik.csv`). Rata-rata ketepatan meningkat dari **64% (manual)** menjadi **80% (dengan bantuan)**, skor kemudahan rata-rata **4,4 / 5**, namun waktu per judul meningkat dari **5,6 detik** menjadi **6,4 detik**.
- **Revisi 1 (`app.py`):** Menambahkan panduan batas tiap kategori di menu *Asisten Redaksi* dan *Uji Pengguna* berdasarkan umpan balik peserta. *(Dampak revisi antarmuka ini belum diuji ulang).*

---

## Cara Instalasi & Menjalankan Aplikasi

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Struktur Berkas Repositori

```text
├── README.md
├── requirements.txt
├── .gitignore
├── Proposal_Kelompok_ML.docx
├── Laporan_Kelompok_ML.docx
├── Logbook_dan_Refleksi_Kelompok_ML.docx
├── Presentasi_Kelompok_ML.pptx
├── Latar_Belakang_Gambaran_dan_Tujuan_Sistem_ML.docx
├── Exploratory data analysis.pdf
├── Eksperimen_Model_dan_Evaluasi_Anggota2.ipynb
├── Catatan_Serah_Terima_Anggota2_ke_Anggota3.pdf
├── train_5000.csv
├── test_10000.csv
├── contoh_data_uji_prototipe.csv
├── best_model_news_classifier.joblib
├── model_metadata.json
├── panduan_integrasi_streamlit.py
├── app.py
├── app_v1.py
├── hasil_uji/
│   ├── log_keputusan.csv
│   ├── uji_pengguna.csv
│   └── umpan_balik.csv
└── visualisasi_evaluasi/
    ├── 01_perbandingan_metrik_model.png
    ├── 02_tuning_hyperparameter_cv.png
    ├── 03_performa_per_kategori.png
    ├── 04_confusion_matrix_model_terbaik.png
    └── 05_error_analysis_confidence_dan_pasangan_salah.png
```

---

## Penggunaan AI Generatif & Verifikasi

AI generatif (**Gemini** dan **Claude**) digunakan sebagai alat bantu penyusunan kode eksperimen, pembuatan prototipe Streamlit, serta penyuntingan draf dokumentasi. Seluruh kode pelatihan, evaluasi pada 10.000 data uji, pemuatan model `.joblib`, aplikasi Streamlit, serta uji pengguna pada 5 peserta simulasi dijalankan dan diverifikasi secara langsung oleh anggota kelompok tanpa rekayasa data maupun hasil.
