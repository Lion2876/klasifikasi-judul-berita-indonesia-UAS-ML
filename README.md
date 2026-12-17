# Klasifikasi Otomatis Kategori Judul Berita Berbahasa Indonesia (Machine Learning)

Prototipe sistem klasifikasi otomatis **9 kategori judul berita berbahasa Indonesia** (`news`, `hot`, `finance`, `travel`, `inet`, `health`, `oto`, `food`, `sport`) menggunakan pendekatan **Hybrid Word + Character Subword TF-IDF (`FeatureUnion`)** dan **Soft-Voting Ensemble** (*Multinomial Naive Bayes*, *Logistic Regression*, dan *Calibrated LinearSVC*).

- **Sumber Dataset:** [ibamibrahim/dataset-judul-berita-indonesia](https://github.com/ibamibrahim/dataset-judul-berita-indonesia) (`detik_news_title.csv`)
- **Split Data Anti-Leakage:** `train_5000.csv` (5.000 data latih + 5-Fold Stratified CV) dan `test_10000.csv` (10.000 data uji *hold-out*; 0 duplikasi judul antar-split). Hanya kolom `title` yang digunakan sebagai fitur (`url` dan `date` dikeluarkan untuk mencegah *target leakage*).

---

## Pembagian Peran Anggota Kelompok

| Anggota | Peran Utama | Tanggung Jawab Sesuai Panduan | Status di Repositori |
| :--- | :--- | :--- | :--- |
| **Anggota 1** | Data & Masalah | Analisis kebutuhan, dataset, **EDA (min. 3 visualisasi)**, dan preprocessing | Dokumen latar belakang tersedia (`Latar_Belakang_Gambaran_dan_Tujuan_Sistem_ML.docx`); menunggu penambahan Notebook EDA |
| **Anggota 2** | Model & Evaluasi | 2 alternatif desain model, baseline vs ML, validasi CV, evaluasi multi-metrik, *error analysis*, dan ekspor `.joblib` | **Selesai** (Notebook, `.joblib`, 5 visualisasi, modul integrasi, catatan PDF, & laporan) |
| **Anggota 3** | Produk & Pengguna | Desain prototipe Streamlit (`app.py`), integrasi model, uji ke 2 calon pengguna + min. 1 revisi, dan dokumentasi | Prototipe `app.py` tersedia; uji 5 peserta simulasi dan revisi 1 selesai |

---

## Ringkasan Performa Model pada `test_10000.csv` ($N = 10.000$)

| Tahap / Model | CV Accuracy (5-Fold) | Test Accuracy | Test Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`DummyClassifier` Mayoritas `news`) | 35,56% | 35,57% | 0,0583 | 0,1867 |
| Desain Awal: Multinomial NB (Word TF-IDF) | 72,08% | 73,67% | 0,6612 | 0,7264 |
| Desain Awal: Logistic Regression (Word TF-IDF) | 73,32% | 74,97% | 0,7013 | 0,7494 |
| Jalur B: Logistic Regression (Hybrid Word+Char) | 75,08% | 76,61% | 0,7124 | 0,7639 |
| Jalur B: Multinomial NB (Hybrid Word+Char) | 75,28% | 77,20% | 0,7143 | 0,7700 |
| Jalur B: Calibrated LinearSVC (Hybrid Word+Char) | 76,02% | 77,27% | 0,7214 | 0,7686 |
| **Model Terbaik: Soft-Voting Ensemble (Hybrid Word+Char)** | **76,80%** | **78,47%** | **0,7318** | **0,7823** |

- **Top-2 Accuracy:** **89,81%** | **Top-3 Accuracy:** **94,04%**
- Pada `confidence >= 50%` (85,96% data uji), akurasi mencapai **84,45%**; sedangkan di bawah `50%` akurasinya **41,88%** (menjadi dasar fitur peringatan judul ambigu di prototipe).

![Perbandingan Metrik Model](visualisasi_evaluasi/01_perbandingan_metrik_model.png)

![Confusion Matrix Model Terbaik](visualisasi_evaluasi/04_confusion_matrix_model_terbaik.png)

---

## Struktur Berkas Repositori

- `train_5000.csv` & `test_10000.csv` — Dataset latih (5.000 baris) dan uji *hold-out* (10.000 baris).
- `contoh_data_uji_prototipe.csv` — 36 judul uji terkurasi (kasus jelas 9 kategori, kasus ambigu pandemi, judul pendek $\le 4$ kata, dan kasus *typo*/MotoGP) untuk uji prototipe & uji calon pengguna.
- `Eksperimen_Model_dan_Evaluasi_Anggota2.ipynb` — Notebook eksperimen lengkap (sudah dieksekusi beserta seluruh output dan grafik).
- `best_model_news_classifier.joblib` — Pipeline model terbaik siap pakai (15,2 MB, terkompresi tanpa fungsi kustom).
- `model_metadata.json` — Metadata model, daftar kelas, metrik CV/Test, dan `confidence_threshold = 0.5`.
- `panduan_integrasi_streamlit.py` — Modul pembantu (`muat_model()`, `prediksi_judul_berita()`) yang menghasilkan kategori utama, Top-3 rekomendasi, indikator ambiguitas, dan kata kunci penentu.
- `uji_coba_model_live.py` — Aplikasi uji coba lokal cepat (mode web lokal `http://127.0.0.1:8501` dan mode terminal `--cli`).
- `Catatan_Serah_Terima_Anggota2_ke_Anggota3.pdf` — Ringkasan 3 halaman untuk Anggota 3 (akurasi, alasan keputusan desain, rumus-rumus inti, keterbatasan sistem, dan cuplikan kode Streamlit).
- `visualisasi_evaluasi/` — 5 grafik evaluasi 300 DPI.
- `Latar_Belakang_Gambaran_dan_Tujuan_Sistem_ML.docx` — Dokumen latar belakang & gambaran sistem (Anggota 1).
- `Desain_Model_Evaluasi_dan_Analisis_Kesalahan_Anggota2.docx` & `Logbook_dan_Refleksi_Individu_Anggota2.docx` — Laporan teknis, logbook Hari 1–14, dan refleksi individu (Anggota 2).
- `Panduan_Project_Akhir_Machine_Learning.pdf` — Panduan resmi proyek akhir mata kuliah.
- `requirements.txt` — Daftar dependensi Python (`scikit-learn==1.7.2`, `joblib==1.5.2`, `streamlit`, dll.).

---

## Cara Menjalankan & Melanjutkan Proyek

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Uji Coba Model Secara Cepat (Anggota 2 / Verifikasi)
- **Mode Web Lokal:**
  ```bash
  python uji_coba_model_live.py
  # Buka http://127.0.0.1:8501 di browser
  ```
- **Mode Terminal (CLI):**
  ```bash
  python uji_coba_model_live.py --cli
  ```

### 3. Panduan Lanjutan untuk Anggota 3 (Streamlit)
1. Baca **`Catatan_Serah_Terima_Anggota2_ke_Anggota3.pdf`**.
2. Buat file `app.py` menggunakan fungsi `muat_model()` dan `prediksi_judul_berita()` dari `panduan_integrasi_streamlit.py` (gunakan `@st.cache_resource`).
3. Tampilkan **Rekomendasi Top-3 Kategori**, **Peringatan Judul Ambigu (`confidence < 50%`)**, dan **Kata Kunci Penentu** sebagai kontribusi kontekstual (C6).
4. Uji prototipe kepada **2 calon pengguna** menggunakan `contoh_data_uji_prototipe.csv`, catat hasil & keterbatasan, lalu lakukan minimal **1 revisi nyata**.

### 4. Panduan Lanjutan untuk Anggota 1 (EDA)
- Tambahkan notebook EDA (minimal **3 visualisasi bermakna** pada data latih) ke repositori ini agar seluruh bukti Hari 3–4 lengkap.

---

## Prototipe "Asisten Redaksi" (Anggota 3)

```bash
pip install -r requirements.txt
streamlit run app.py
```

- **Asisten Redaksi:** ketik judul, baca lampu status (🔴 <50% atau ≤4 kata; 🟡 50–74%; 🟢 ≥75%), Top-3, dan kata penentu, lalu tetapkan keputusan akhir. Log: `hasil_uji/log_keputusan.csv`.
- **Uji Pengguna:** 10 judul, 5 manual dan 5 dengan bantuan; ketepatan dan waktu tercatat di `hasil_uji/uji_pengguna.csv`, komentar di `hasil_uji/umpan_balik.csv`.
- Batas 75% adalah pilihan desain antarmuka, belum divalidasi secara statistik.
- Penggunaan AI generatif: kode prototipe dan draf dokumentasi dibantu Claude, lalu diverifikasi anggota.

### Revisi 1 (setelah uji pengguna)
Menambahkan panduan batas kategori di menu uji dan menu asisten. `app_v1.py` adalah versi saat diuji. Efek revisi belum diuji ulang.
