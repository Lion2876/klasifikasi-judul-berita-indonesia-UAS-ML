"""Asisten Redaksi: klasifikasi judul berita dengan keputusan akhir di tangan manusia."""
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from panduan_integrasi_streamlit import LABEL_KATEGORI_ID as LABEL, muat_model, prediksi_judul_berita

BASE = Path(__file__).resolve().parent
HASIL = BASE / "hasil_uji"
SET = {"A": [5, 14, 24, 28, 34], "B": [3, 15, 26, 30, 35]}  # nomor di contoh_data_uji
# Revisi 1: panduan batas kategori (umpan balik: kategori sulit dibedakan)
PANDUAN = {
    "news": "Peristiwa umum, politik, hukum, bencana",
    "hot": "Selebritas dan hiburan",
    "finance": "Ekonomi, bisnis, uang, BUMN",
    "travel": "Wisata, destinasi, penerbangan",
    "inet": "Teknologi, gawai, internet, sains",
    "health": "Penyakit, gizi, kebugaran (termasuk makanan untuk kesehatan)",
    "oto": "Kendaraan, termasuk balap motor/mobil",
    "food": "Kuliner, resep, tempat makan",
    "sport": "Olahraga selain balap bermotor; nama sponsor tidak menentukan",
}

st.set_page_config(page_title="Asisten Redaksi", page_icon="📰")


@st.cache_resource
def aset():
    return muat_model(BASE / "best_model_news_classifier.joblib", BASE / "model_metadata.json")


def nama(kode):
    return f"{LABEL[kode]} ({kode})"


def prediksi(judul):
    model, meta = aset()
    return prediksi_judul_berita(judul, model=model, metadata=meta)


def simpan(berkas, baris):
    HASIL.mkdir(exist_ok=True)
    path = HASIL / berkas
    pd.DataFrame([baris]).to_csv(path, mode="a", header=not path.exists(), index=False)


def panel_bantuan(h):
    """Lampu status, Top-3, dan kata penentu."""
    pendek = len(h["judul_input"].split()) <= 4
    skor = h["confidence_persen"]
    if pendek or h["is_ambiguous"]:
        alasan = "judul sangat pendek" if pendek else "model kurang yakin"
        st.error(f"🔴 Wajib ditinjau: {alasan} ({skor:.0f}%).")
    elif skor < 75:
        st.warning(f"🟡 Periksa dulu pilihan lain ({skor:.0f}%).")
    else:
        st.success(f"🟢 Model cukup yakin ({skor:.0f}%), tetap baca judulnya.")
    for t in h["top_k_kategori"]:
        st.progress(t["probabilitas"], text=f"{nama(t['kategori'])}: {t['persentase']:.1f}%")
    kata = [k["fitur"] for k in h["kata_kunci_penentu"]]
    st.caption("Kata penentu: " + (", ".join(kata) if kata else "tidak ada yang dikenali"))


def halaman_asisten():
    st.title("📰 Asisten Redaksi")
    judul = st.text_input("Judul berita berbahasa Indonesia")
    if not judul.strip():
        st.info("Ketik judul lalu tekan Enter.")
        return
    h = prediksi(judul)
    st.subheader(f"Saran: {nama(h['kategori_utama'])}")
    panel_bantuan(h)
    with st.expander("Panduan kategori"):
        for k, isi in PANDUAN.items():
            st.markdown(f"**{nama(k)}**: {isi}")
    saran = [t["kategori"] for t in h["top_k_kategori"]]
    opsi = saran + [k for k in LABEL if k not in saran]
    pilihan = st.selectbox("Keputusan akhir Anda", opsi, index=None, format_func=nama,
                           placeholder="Pilih kategori", key=f"akhir-{judul}")
    if st.button("Simpan keputusan", disabled=pilihan is None):
        simpan("log_keputusan.csv", {
            "waktu": datetime.now().isoformat(timespec="seconds"), "judul": h["judul_input"],
            "saran": h["kategori_utama"], "confidence": h["confidence_persen"], "keputusan": pilihan})
        st.success("Tersimpan di hasil_uji/log_keputusan.csv")


def halaman_uji():
    st.title("🧪 Uji Pengguna")
    s = st.session_state
    if "tugas" not in s:
        kode = st.text_input("Kode peserta (mis. P1, P2). Jangan pakai nama asli.")
        urutan = st.radio("Urutan", ["Manual A lalu Bantuan B (peserta ganjil)",
                                     "Bantuan A lalu Manual B (peserta genap)"])
        st.write("Ada 10 judul. Pilih kategori yang paling tepat; waktu dihitung otomatis.")
        if st.button("Mulai", disabled=not kode.strip()):
            mode = ("manual", "bantuan") if urutan.startswith("Manual") else ("bantuan", "manual")
            s.tugas = [(m, st_, n) for m, st_ in zip(mode, "AB") for n in SET[st_]]
            s.i, s.kode, s.t0 = 0, kode.strip(), None
            st.rerun()
        return

    if s.i >= len(s.tugas):
        umpan_balik()
        return

    mode, set_, no = s.tugas[s.i]
    data = pd.read_csv(BASE / "contoh_data_uji_prototipe.csv", encoding="utf-8-sig")
    baris = data.set_index("no").loc[no]
    st.progress(s.i / len(s.tugas), text=f"Judul {s.i + 1} dari {len(s.tugas)} · mode {mode}")
    st.subheader(baris["judul_berita"])
    h = prediksi(baris["judul_berita"])
    if mode == "bantuan":
        panel_bantuan(h)
    s.t0 = s.t0 or time.time()
    pilihan = st.radio("Kategori", list(LABEL), index=None, format_func=nama,
                       captions=[PANDUAN[k] for k in LABEL], key=f"q{s.i}")
    st.caption("Judul asli dari portal berita. Bila terasa masuk dua kategori, pilih topik yang paling dominan.")
    if st.button("Jawab", disabled=pilihan is None):
        simpan("uji_pengguna.csv", {
            "peserta": s.kode, "mode": mode, "set": set_, "no": no,
            "jawaban": pilihan, "label_asli": baris["kategori_asli"], "saran_model": h["kategori_utama"],
            "benar": int(pilihan == baris["kategori_asli"]), "detik": round(time.time() - s.t0, 1)})
        s.i, s.t0 = s.i + 1, None
        st.rerun()


def umpan_balik():
    s = st.session_state
    st.success("Semua judul selesai. Tinggal umpan balik.")
    mudah = st.slider("Seberapa mudah dipahami? (1 sulit, 5 sangat mudah)", 1, 5, 3)
    bantu = st.text_area("Bagian mana yang membantu?")
    bingung = st.text_area("Bagian mana yang membingungkan?")
    saran = st.text_area("Apa yang sebaiknya diubah?")
    if st.button("Kirim dan selesai"):
        simpan("umpan_balik.csv", {"peserta": s.kode, "kemudahan": mudah, "membantu": bantu,
                                   "membingungkan": bingung, "saran": saran})
        del s["tugas"]
        st.rerun()
    df = pd.read_csv(HASIL / "uji_pengguna.csv")
    st.write("Ringkasan semua peserta (tunjukkan setelah peserta selesai):")
    st.dataframe(df.groupby(["peserta", "mode"]).agg(
        ketepatan_persen=("benar", lambda x: 100 * x.mean()), rata_detik=("detik", "mean")).round(1))


if st.sidebar.radio("Menu", ["Asisten Redaksi", "Uji Pengguna"]) == "Asisten Redaksi":
    halaman_asisten()
else:
    halaman_uji()
