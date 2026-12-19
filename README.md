# Klasifikasi Otomatis Kategori Judul Berita Berbahasa Indonesia dengan Asisten Keputusan Redaksi

Proyek Akhir Machine Learning (**Informatika, Fakultas Teknik, Universitas Bengkulu**) yang membangun sistem klasifikasi otomatis **9 kategori judul berita berbahasa Indonesia** (`news`, `hot`, `finance`, `travel`, `inet`, `health`, `oto`, `food`, `sport`) dengan antarmuka web **Streamlit ("Asisten Redaksi")** di mana keputusan akhir tetap berada di tangan pengguna.

- **Sumber Dataset:** [ibamibrahim/dataset-judul-berita-indonesia](https://github.com/ibamibrahim/dataset-judul-berita-indonesia) (`detik_news_title.csv`, periode 1 Januari – 13 Juni 2020)
- **Split Data Anti-Leakage:** `train_5000.csv` (5.000 data latih + 5-Fold Stratified CV) dan `test_10000.csv` (10.000 data uji *hold-out*, 0 duplikasi judul antar-split, 0 nilai kosong). Hanya kolom `title` yang digunakan sebagai fitur; `url` (memuat nama kanal dan 310/619 artefak `#`) dan `date` dikeluarkan untuk mencegah *target leakage*.
- **Target Desain:** Prototipe pembelajaran lokal berbasis *human-in-the-loop*, bukan pengganti proses editorial portal berita.

---

## Anggota Kelompok & Pembagian Tanggung Jawab

| Anggota | Nama / NPM | Peran Utama | Berkas Kontribusi Utama |
| :--- | :--- | :--- | :--- |
| **Anggota 1** | Muhammad Abel Cakrawangsa (`G1A024077`) | Data & Masalah | `EDA_Dataset_Berita_Indonesia.ipynb`, `Exploratory data analysis.pdf`, `train_5000.csv`, `test_10000.csv` |
| **Anggota 2** | Gusti Revalion Putrada (`G1A024081`) | Model & Evaluasi | `Eksperimen_Model_dan_Evaluasi.ipynb`, `best_model_news_classifier.joblib` (15,2 MB), `model_metadata.json`, `panduan_integrasi_streamlit.py`, `contoh_data_uji_prototipe.csv`, `visualisasi_evaluasi/*.png`, `PPT_ML_Kelompok_2.pptx` |
| **Anggota 3** | Nayla Viona Azahra (`G1A024045`) | Produk & Pengguna | `Proposal_ML_Kelompok_2.docx`, `app_v1.py`, `app.py`, `hasil_uji/*.csv`, `Laporan_ML_Kelompok_2.docx`, `Logbook_dan_Refleksi_ML_Kelompok_2.docx` *(dokumen laporan & logbook direvisi bersama)* |

---

## Dokumen Pengumpulan Utama

| Berkas | Isi |
| :--- | :--- |
| `Proposal_ML_Kelompok_2.docx` | Proposal 1 halaman (masalah, asumsi awal, data, dua alternatif desain, inovasi, ukuran efektivitas) |
| `Laporan_ML_Kelompok_2.docx` | Laporan kelompok lengkap (masalah, asumsi awal, alternatif desain, data, eksperimen, prototipe, efektivitas, revisi, keterbatasan, referensi) |
| `Logbook_dan_Refleksi_ML_Kelompok_2.docx` | Lampiran A (ringkasan proposal & logbook kontribusi) dan Lampiran B (refleksi individu 200–300 kata & *peer assessment*) |
| `PPT_ML_Kelompok_2.pptx` | Slide presentasi kelompok (8 slide) |
| `EDA_Dataset_Berita_Indonesia.ipynb` | Notebook EDA lengkap (validasi kualitas data, anti-*leakage*, dan 4 visualisasi EDA tereksekusi) |
| `Exploratory data analysis.pdf` | Ringkasan visual EDA dataset berita Indonesia (distribusi tanggal, kategori, kata tersering per kategori, panjang judul) |
| `Eksperimen_Model_dan_Evaluasi.ipynb` | Notebook eksperimen, *tuning* 5-Fold Stratified CV, evaluasi multi-metrik, *error analysis*, dan ekspor model |

---

## Uji Asumsi Awal

| Asumsi Awal | Bukti Empiris | Kesimpulan |
| :--- | :--- | :--- |
| Word TF-IDF dengan NB atau Logistic Regression sudah memadai | Fitur *hybrid* kata+karakter dengan *Soft-Voting Ensemble* menaikkan akurasi uji dari **74,97%** menjadi **78,47%** (+350 perbaikan bersih) | **Perlu diperbaiki** |
| Judul saja cukup untuk menentukan kategori | Akurasi total **78,47%**, namun turun menjadi **48,72%** pada judul sangat pendek ($\le 4$ kata, $n = 78$) | **Sebagian terbukti** |
| Saran model mempercepat kategorisasi | Pada uji 5 peserta, ketepatan naik (**64% → 80%**), tetapi waktu rata-rata per judul meningkat (**5,6 → 6,4 detik**) | **Tidak terbukti pada uji ini** |

---

## Ringkasan Performa Model pada `test_10000.csv` ($N = 10.000$)

Pemilihan model dilakukan melalui **5-Fold Stratified Cross-Validation** pada `train_5000.csv`, lalu dievaluasi satu kali pada `test_10000.csv`. Karena ketimpangan kelas **13,27 : 1** (`news` 35,56% vs `sport` 2,68%), **Macro F1-Score** dijadikan metrik utama di samping *Accuracy*. Seluruh vektorisasi TF-IDF dan pembobotan dijalankan di dalam `Pipeline` scikit-learn agar bebas *data leakage*.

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
- **Analisis Error:** 7.847 benar dan 2.153 salah (701 diperbaiki, 351 regresi dibanding `Logistic Regression (Word TF-IDF)`). Pasangan salah terbanyak: `finance → news` (204), `news → finance` (169), `health → news` (98), `news → hot` (96), `hot → news` (93).
- **Hubungan Keyakinan & Panjang Judul:** Pada `confidence >= 50%` (85,96% data uji), akurasi mencapai **84,45%**; di bawah `50%` turun ke **41,88%**. Judul $\le 4$ kata ($n = 78$) hanya mencapai **48,72%** dibanding **78,70%** pada judul $> 4$ kata.

![Perbandingan Metrik Model](visualisasi_evaluasi/01_perbandingan_metrik_model.png)

![Confusion Matrix Model Terbaik](visualisasi_evaluasi/04_confusion_matrix_model_terbaik.png)

![Analisis Kesalahan Berdasarkan Confidence dan Pasangan Salah](visualisasi_evaluasi/05_error_analysis_confidence_dan_pasangan_salah.png)

---

## Prototipe "Asisten Redaksi" & Hasil Uji Pengguna

Aplikasi Streamlit dibangun di `app.py` (memuat model melalui `panduan_integrasi_streamlit.py`) dengan fitur utama:
- **Lampu Status Keyakinan Berjenjang:** 🔴 Wajib ditinjau (`confidence < 50%` atau judul $\le 4$ kata), 🟡 Periksa pilihan lain (`50–74%`, pilihan desain antarmuka), 🟢 Model cukup yakin ($\ge 75\%$).
- **Rekomendasi Top-3 Kategori & Kata Penentu:** Menampilkan 3 kandidat kategori beserta bobot kata/sub-kata pendorong prediksi.
- **Pencatatan Keputusan Akhir:** Pengguna tetap memilih kategori akhir yang disimpan secara lokal saat aplikasi dijalankan.
- **Fitur Demo Presentasi:** Tersedia 4 tombol contoh judul cepat (*Jelas 🟢*, *Ambigu 🟡*, *Pendek 🔴*, *Uji Typo*) serta *checkbox* **Mode demo (jangan simpan)** di *sidebar* agar data asli di `hasil_uji/` tidak tercampur saat demo.
- **Uji 5 Peserta Simulasi (`app_v1.py`):** Dikerjakan 10 judul per peserta (5 manual vs 5 bantuan model; data di `hasil_uji/uji_pengguna.csv` dan `hasil_uji/umpan_balik.csv`). Rata-rata ketepatan meningkat dari **64% (16/25, manual)** menjadi **80% (20/25, dengan bantuan)**, skor kemudahan rata-rata **4,4 / 5**, namun waktu per judul naik dari **5,6 detik** menjadi **6,4 detik**. Dari 5 saran model yang keliru, peserta mengoreksi **4 kasus**.
- **Revisi 1 (`app.py`):** Menambahkan panduan singkat batas tiap kategori di menu *Asisten Redaksi* dan *Uji Pengguna*, serta catatan untuk memilih topik dominan pada judul ambigu *(dampak revisi antarmuka ini belum diuji ulang)*.

---

## Keterbatasan Utama

- Sampel uji pengguna hanya **5 peserta simulasi** dan **10 judul**, serta urutan/kesulitan set judul belum sepenuhnya seimbang; hasil **tidak dapat digeneralisasi**.
- Ketepatan dengan bantuan (80%) masih setara dengan ketepatan model sendiri pada kasus uji yang sama, sehingga belum membuktikan kolaborasi manusia+model melampaui model saja.
- Dataset hanya mencakup periode **Januari–Juni 2020** (didominasi topik pandemi COVID-19) dan dipisah dengan *random stratified split*, bukan pembagian kronologis.
- Model berbasis frekuensi kata/sub-kata dari judul saja (tidak membaca isi artikel lengkap) dan memaksa prediksi *single-label*.

---

## Cara Instalasi & Menjalankan

### 1. Menjalankan Aplikasi Streamlit (`app.py`)

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Menguji Modul Prediksi Langsung (CLI)

```bash
python panduan_integrasi_streamlit.py
```

### 3. Menjalankan Ulang Notebook EDA & Eksperimen (Opsional)

`requirements.txt` berisi dependensi minimum untuk aplikasi Streamlit. Jika ingin menjalankan ulang `EDA_Dataset_Berita_Indonesia.ipynb` atau `Eksperimen_Model_dan_Evaluasi.ipynb`, pasang paket visualisasi/notebook tambahan:

```bash
pip install matplotlib seaborn jupyter
```

---

## Struktur Berkas Repositori

```text
├── README.md
├── requirements.txt
├── .gitignore
├── Proposal_ML_Kelompok_2.docx
├── Laporan_ML_Kelompok_2.docx
├── Logbook_dan_Refleksi_ML_Kelompok_2.docx
├── PPT_ML_Kelompok_2.pptx
├── EDA_Dataset_Berita_Indonesia.ipynb
├── Exploratory data analysis.pdf
├── Eksperimen_Model_dan_Evaluasi.ipynb
├── train_5000.csv
├── test_10000.csv
├── contoh_data_uji_prototipe.csv
├── best_model_news_classifier.joblib
├── model_metadata.json
├── panduan_integrasi_streamlit.py
├── app.py
├── app_v1.py
├── hasil_uji/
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

AI generatif (Gemini dan Claude) digunakan sebagai alat bantu penyusunan kode eksperimen, pembuatan prototipe Streamlit, serta penyuntingan draf dokumentasi. Seluruh kode pelatihan, evaluasi pada 10.000 data uji, pemuatan model `.joblib`, aplikasi Streamlit, serta uji pengguna pada 5 peserta simulasi dijalankan dan diverifikasi secara langsung oleh anggota kelompok tanpa rekayasa data maupun hasil.