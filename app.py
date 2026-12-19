"""Asisten Redaksi: klasifikasi judul berita dengan keputusan akhir di tangan manusia."""
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from panduan_integrasi_streamlit import (
    LABEL_KATEGORI_ID as LABEL,
    muat_model,
    prediksi_judul_berita,
)

BASE = Path(__file__).resolve().parent
HASIL = BASE / "hasil_uji"
SET = {"A": [5, 14, 24, 28, 34], "B": [3, 15, 26, 30, 35]}  # nomor di contoh_data_uji_prototipe.csv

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

# UX Demo: 4 contoh asli dari contoh_data_uji_prototipe.csv (jelas, ambigu, pendek/sub-kata, typo)
CONTOH_DEMO = [
    ("Jelas (🟢)", "5 Polisi Papua Ditahan karena Lalai Jaga Sopir yang Tewas Diamuk Massa"),
    ("Ambigu (🟡)", "WHO Pakai TikTok Untuk Perangi Hoax Virus Corona COVID-19"),
    ("Pendek (🔴)", "Penemuan Astronomi"),
    ("Uji Typo", "Jadwal Latihan Olaharaga Timnas Indonesia Jelang Laga Uji Coba"),
]

st.set_page_config(page_title="Asisten Redaksi", page_icon="📰", layout="wide")


@st.cache_resource
def aset():
    return muat_model(BASE / "best_model_news_classifier.joblib", BASE / "model_metadata.json")


def nama(kode):
    return f"{LABEL[kode]} ({kode})"


def prediksi(judul):
    model, meta = aset()
    return prediksi_judul_berita(judul, model=model, metadata=meta)


def simpan(berkas, baris, mode_demo=False):
    if mode_demo:
        return
    HASIL.mkdir(exist_ok=True)
    path = HASIL / berkas
    pd.DataFrame([baris]).to_csv(path, mode="a", header=not path.exists(), index=False)


def isi_contoh(teks):
    st.session_state["judul_input"] = teks


def status_keyakinan(h):
    """Menampilkan lampu status dengan alasan lengkap (pendek dan/atau kurang yakin)."""
    pendek = len(h["judul_input"].split()) <= 4
    skor = h["confidence_persen"]
    alasan = []
    if pendek:
        alasan.append("judul sangat pendek (≤ 4 kata)")
    if h["is_ambiguous"]:
        alasan.append("model kurang yakin (< 50%)")

    if alasan:
        st.error(f"🔴 Wajib ditinjau: {' dan '.join(alasan)} ({skor:.0f}%).")
    elif skor < 75:
        st.warning(f"🟡 Periksa dulu pilihan lain ({skor:.0f}%).")
    else:
        st.success(f"🟢 Model cukup yakin ({skor:.0f}%), tetap baca judulnya.")


def detail_bantuan(h):
    """Top-3 kategori dan kata/sub-kata penentu beserta bobot kontribusinya."""
    st.markdown("**Top-3 Kandidat Kategori**")
    for t in h["top_k_kategori"]:
        st.progress(t["probabilitas"], text=f"{nama(t['kategori'])}: {t['persentase']:.1f}%")

    st.markdown("**Kata Penentu Prediksi**")
    fitur_list = h["kata_kunci_penentu"]
    if not fitur_list:
        st.caption("Tidak ada kata atau sub-kata yang dikenali dari data latih.")
        return

    ada_subkata = any(k.get("tipe") == "subkata" for k in fitur_list)
    label_item = []
    for k in fitur_list:
        tag = " [sub-kata]" if k.get("tipe") == "subkata" else ""
        label_item.append(f"`{k['fitur']}`{tag} (+{k['skor_kontribusi']:.4f})")
    st.markdown(" · ".join(label_item))
    if ada_subkata:
        st.caption(
            "Menampilkan potongan huruf (sub-kata) karena kata utuh belum dikenal "
            "pada data latih (misalnya kata langka atau salah ketik)."
        )


def halaman_asisten(mode_demo=False):
    st.title("📰 Asisten Redaksi")
    if mode_demo:
        st.info("Mode demo aktif: keputusan akhir tidak akan disimpan ke `hasil_uji/log_keputusan.csv`.")

    st.caption("Contoh judul cepat (klik untuk mengisi otomatis):")
    cols_btn = st.columns(len(CONTOH_DEMO))
    for col, (label_btn, teks_contoh) in zip(cols_btn, CONTOH_DEMO):
        col.button(
            label_btn,
            on_click=isi_contoh,
            args=(teks_contoh,),
            use_container_width=True,
        )

    judul = st.text_input(
        "Judul berita berbahasa Indonesia",
        key="judul_input",
        placeholder="Ketik judul berita lalu tekan Enter, atau klik salah satu contoh di atas",
    )
    if not judul.strip():
        st.info("Ketik judul lalu tekan Enter untuk melihat saran kategori.")
        return

    h = prediksi(judul)
    kol_kiri, kol_kanan = st.columns([1.05, 1], gap="large")

    with kol_kiri:
        st.subheader(f"Saran: {nama(h['kategori_utama'])}")
        status_keyakinan(h)

        saran = [t["kategori"] for t in h["top_k_kategori"]]
        opsi = saran + [k for k in LABEL if k not in saran]
        pilihan = st.selectbox(
            "Keputusan akhir Anda",
            opsi,
            index=None,
            format_func=nama,
            placeholder="Pilih kategori",
            key=f"akhir-{judul}",
        )
        if st.button("Simpan keputusan", disabled=pilihan is None, type="primary"):
            baris = {
                "waktu": datetime.now().isoformat(timespec="seconds"),
                "judul": h["judul_input"],
                "saran": h["kategori_utama"],
                "confidence": h["confidence_persen"],
                "keputusan": pilihan,
            }
            if mode_demo:
                st.success(f"Mode demo: keputusan **{nama(pilihan)}** dicoba (tidak disimpan ke CSV).")
            else:
                simpan("log_keputusan.csv", baris, mode_demo=False)
                st.success("Tersimpan di `hasil_uji/log_keputusan.csv`.")

        with st.expander("Panduan batas kategori"):
            for k, isi in PANDUAN.items():
                st.markdown(f"**{nama(k)}**: {isi}")

    with kol_kanan:
        with st.container(border=True):
            detail_bantuan(h)


def halaman_uji(mode_demo=False):
    st.title("🧪 Uji Pengguna")
    if mode_demo:
        st.info(
            "Mode demo aktif: hasil uji & umpan balik tidak akan ditambahkan ke "
            "`hasil_uji/uji_pengguna.csv` maupun `hasil_uji/umpan_balik.csv`."
        )

    s = st.session_state
    if "tugas" not in s:
        kode = st.text_input("Kode peserta (mis. P1, P2). Jangan pakai nama asli.")
        urutan = st.radio(
            "Urutan",
            [
                "Manual A lalu Bantuan B (peserta ganjil)",
                "Bantuan A lalu Manual B (peserta genap)",
            ],
        )
        st.write("Ada 10 judul. Pilih kategori yang paling tepat; waktu dihitung otomatis.")
        if st.button("Mulai", disabled=not kode.strip(), type="primary"):
            mode = ("manual", "bantuan") if urutan.startswith("Manual") else ("bantuan", "manual")
            s.tugas = [(m, st_, n) for m, st_ in zip(mode, "AB") for n in SET[st_]]
            s.i, s.kode, s.t0, s.demo_hasil = 0, kode.strip(), None, []
            st.rerun()
        return

    if s.i >= len(s.tugas):
        umpan_balik(mode_demo=mode_demo)
        return

    mode, set_, no = s.tugas[s.i]
    data = pd.read_csv(BASE / "contoh_data_uji_prototipe.csv", encoding="utf-8-sig")
    baris = data.set_index("no").loc[no]
    st.progress(s.i / len(s.tugas), text=f"Judul {s.i + 1} dari {len(s.tugas)} · mode {mode}")
    st.subheader(baris["judul_berita"])
    h = prediksi(baris["judul_berita"])
    s.t0 = s.t0 or time.time()

    def blok_pilihan():
        pilihan_lokal = st.radio(
            "Kategori",
            list(LABEL),
            index=None,
            format_func=nama,
            captions=[PANDUAN[k] for k in LABEL],
            key=f"q{s.i}",
        )
        st.caption(
            "Judul asli dari portal berita. Bila terasa masuk dua kategori, "
            "pilih topik yang paling dominan."
        )
        return pilihan_lokal

    if mode == "bantuan":
        kol_kiri, kol_kanan = st.columns([1.05, 1], gap="large")
        with kol_kiri:
            pilihan = blok_pilihan()
        with kol_kanan:
            with st.container(border=True):
                status_keyakinan(h)
                detail_bantuan(h)
    else:
        pilihan = blok_pilihan()

    if st.button("Jawab", disabled=pilihan is None, type="primary"):
        entri = {
            "peserta": s.kode,
            "mode": mode,
            "set": set_,
            "no": no,
            "jawaban": pilihan,
            "label_asli": baris["kategori_asli"],
            "saran_model": h["kategori_utama"],
            "benar": int(pilihan == baris["kategori_asli"]),
            "detik": round(time.time() - s.t0, 1),
        }
        if mode_demo:
            s.demo_hasil.append(entri)
        else:
            simpan("uji_pengguna.csv", entri, mode_demo=False)
        s.i, s.t0 = s.i + 1, None
        st.rerun()


def umpan_balik(mode_demo=False):
    s = st.session_state
    st.success("Semua judul selesai. Tinggal umpan balik.")
    mudah = st.slider("Seberapa mudah dipahami? (1 sulit, 5 sangat mudah)", 1, 5, 3)
    bantu = st.text_area("Bagian mana yang membantu?")
    bingung = st.text_area("Bagian mana yang membingungkan?")
    saran = st.text_area("Apa yang sebaiknya diubah?")
    if st.button("Kirim dan selesai", type="primary"):
        if not mode_demo:
            simpan(
                "umpan_balik.csv",
                {
                    "peserta": s.kode,
                    "kemudahan": mudah,
                    "membantu": bantu,
                    "membingungkan": bingung,
                    "saran": saran,
                },
                mode_demo=False,
            )
        del s["tugas"]
        s.pop("demo_hasil", None)
        st.rerun()

    if mode_demo and s.get("demo_hasil"):
        st.write("Ringkasan sesi demo ini (tidak disimpan ke CSV):")
        df = pd.DataFrame(s["demo_hasil"])
        st.dataframe(
            df.groupby(["peserta", "mode"]).agg(
                ketepatan_persen=("benar", lambda x: 100 * x.mean()),
                rata_detik=("detik", "mean"),
            ).round(1)
        )
    else:
        path_uji = HASIL / "uji_pengguna.csv"
        if path_uji.exists():
            df = pd.read_csv(path_uji)
            st.write("Ringkasan semua peserta (tunjukkan setelah peserta selesai):")
            st.dataframe(
                df.groupby(["peserta", "mode"]).agg(
                    ketepatan_persen=("benar", lambda x: 100 * x.mean()),
                    rata_detik=("detik", "mean"),
                ).round(1)
            )
        else:
            st.caption("Belum ada data tersimpan di `hasil_uji/uji_pengguna.csv`.")


menu = st.sidebar.radio("Menu", ["Asisten Redaksi", "Uji Pengguna"])
st.sidebar.divider()
mode_demo = st.sidebar.checkbox(
    "Mode demo (jangan simpan)",
    value=False,
    help="Aktifkan saat demo presentasi agar data asli di folder hasil_uji/ tidak tercampur.",
)

if menu == "Asisten Redaksi":
    halaman_asisten(mode_demo=mode_demo)
else:
    halaman_uji(mode_demo=mode_demo)