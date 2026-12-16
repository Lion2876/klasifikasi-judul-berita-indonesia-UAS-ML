"""
Modul Integrasi Model Klasifikasi Judul Berita untuk Aplikasi Streamlit (Anggota 3)
Disediakan oleh Anggota 2 (Model & Evaluasi).

Mendukung:
- Pipeline Word TF-IDF maupun Hybrid Word + Character Subword TF-IDF (FeatureUnion)
- Classifier LogisticRegression, MultinomialNB, CalibratedClassifierCV(LinearSVC), maupun VotingClassifier
- Rekomendasi Top-K kategori, deteksi judul ambigu (confidence < threshold), dan penjelasan kata kunci penentu

Cara pemakaian cepat di app.py:
    from panduan_integrasi_streamlit import muat_model, prediksi_judul_berita

    model, metadata = muat_model()
    hasil = prediksi_judul_berita("Bank Indonesia Tahan Suku Bunga Acuan", model=model, metadata=metadata)
    print(hasil["kategori_utama"], hasil["confidence"], hasil["kata_kunci_penentu"])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "best_model_news_classifier.joblib"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parent / "model_metadata.json"

LABEL_KATEGORI_ID = {
    "news": "Berita Umum / Nasional",
    "hot": "Hiburan & Selebritas",
    "finance": "Ekonomi & Keuangan",
    "travel": "Wisata & Perjalanan",
    "inet": "Teknologi & Internet",
    "health": "Kesehatan",
    "oto": "Otomotif",
    "food": "Kuliner & Makanan",
    "sport": "Olahraga",
}


def muat_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Memuat Pipeline model terbaik (.joblib) dan metadata JSON-nya."""
    model = joblib.load(model_path)
    metadata: dict[str, Any] = {}
    meta_file = Path(metadata_path)
    if meta_file.exists():
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    return model, metadata


def _ambil_vektor_bobot_kelas(estimator: Any, class_idx: int) -> np.ndarray | None:
    """Mengambil vektor bobot fitur untuk kelas tertentu dari berbagai jenis classifier scikit-learn."""
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        if coef.ndim == 2 and class_idx < coef.shape[0]:
            return coef[class_idx]
        return None

    if hasattr(estimator, "calibrated_classifiers_"):
        sub_vecs = []
        for cc in estimator.calibrated_classifiers_:
            base_est = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
            if base_est is not None:
                v = _ambil_vektor_bobot_kelas(base_est, class_idx)
                if v is not None:
                    sub_vecs.append(v)
        if sub_vecs:
            return np.mean(sub_vecs, axis=0)
        return None

    if hasattr(estimator, "feature_log_prob_"):
        log_probs = np.asarray(estimator.feature_log_prob_, dtype=float)
        return log_probs[class_idx] - log_probs.mean(axis=0)

    if hasattr(estimator, "estimators_"):
        norm_vecs = []
        weights_vote = getattr(estimator, "weights", None)
        for i, sub_est in enumerate(estimator.estimators_):
            v = _ambil_vektor_bobot_kelas(sub_est, class_idx)
            if v is not None:
                norm = float(np.linalg.norm(v))
                if norm > 0:
                    v = v / norm
                w_vote = float(weights_vote[i]) if weights_vote is not None else 1.0
                norm_vecs.append(w_vote * v)
        if norm_vecs:
            return np.mean(norm_vecs, axis=0)
        return None

    return None


def _ekstrak_kata_kunci_penentu(
    model: Any,
    judul_bersih: str,
    class_idx: int,
    top_n_keywords: int = 5,
) -> list[dict[str, float | str]]:
    """
    Menghitung kontribusi fitur positif terbesar terhadap kategori terprediksi.
    Pada FeatureUnion ('feats'), memprioritaskan kata/frasa ('word'), serta
    menggunakan sub-kata karakter ('char') sebagai cadangan bila judul berisi kata typo/OOV.
    """
    steps = getattr(model, "named_steps", {})
    clf = steps.get("clf")
    if clf is None:
        return []

    weights = _ambil_vektor_bobot_kelas(clf, class_idx)
    if weights is None:
        return []

    kontribusi_kata: list[dict[str, float | str]] = []
    kontribusi_char: list[dict[str, float | str]] = []

    if "feats" in steps:
        feats = steps["feats"]
        x_full = feats.transform([judul_bersih])
        transformers = dict(feats.transformer_list)

        offset = 0
        for name, trans in feats.transformer_list:
            feat_names = trans.get_feature_names_out()
            dim = len(feat_names)
            sub_slice = x_full[:, offset : offset + dim]
            sub_weights = weights[offset : offset + dim]
            nz_cols = sub_slice.nonzero()[1]

            for col in nz_cols:
                tfidf_val = float(sub_slice[0, col])
                score = float(tfidf_val * sub_weights[col])
                if score > 0:
                    item = {
                        "fitur": str(feat_names[col]).strip(),
                        "skor_kontribusi": round(score, 4),
                        "tipe": "kata" if name == "word" else "subkata",
                    }
                    if name == "word":
                        kontribusi_kata.append(item)
                    else:
                        kontribusi_char.append(item)
            offset += dim

        kontribusi_kata.sort(key=lambda item: float(item["skor_kontribusi"]), reverse=True)
        if kontribusi_kata:
            return kontribusi_kata[:top_n_keywords]

        # Cadangan sub-kata unik jika semua kata penuh belum dikenal (mis. typo)
        kontribusi_char.sort(key=lambda item: float(item["skor_kontribusi"]), reverse=True)
        seen = set()
        unik_char = []
        for item in kontribusi_char:
            if item["fitur"] not in seen:
                seen.add(item["fitur"])
                unik_char.append(item)
            if len(unik_char) >= top_n_keywords:
                break
        return unik_char

    if "tfidf" in steps:
        tfidf = steps["tfidf"]
        x_vec = tfidf.transform([judul_bersih])
        nz_cols = x_vec.nonzero()[1]
        feat_names = tfidf.get_feature_names_out()
        for col in nz_cols:
            tfidf_val = float(x_vec[0, col])
            score = float(tfidf_val * weights[col])
            if score > 0:
                kontribusi_kata.append(
                    {
                        "fitur": str(feat_names[col]),
                        "skor_kontribusi": round(score, 4),
                        "tipe": "kata",
                    }
                )
        kontribusi_kata.sort(key=lambda item: float(item["skor_kontribusi"]), reverse=True)
        return kontribusi_kata[:top_n_keywords]

    return []


def prediksi_judul_berita(
    judul: str,
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    top_k: int = 3,
    top_n_keywords: int = 5,
) -> dict[str, Any]:
    """
    Memprediksi kategori judul berita sekaligus menghasilkan:
    1. Kategori utama & deskripsi bahasa Indonesia,
    2. Skor keyakinan (confidence) dan status ambiguitas (is_ambiguous),
    3. Rekomendasi Top-K kategori beserta probabilitasnya,
    4. Kata/frasa (atau sub-kata) penentu dari dalam judul.
    """
    judul_bersih = (judul or "").strip()
    if not judul_bersih:
        raise ValueError("Judul berita tidak boleh kosong.")

    if model is None:
        model, loaded_meta = muat_model(model_path=model_path, metadata_path=metadata_path)
        if metadata is None:
            metadata = loaded_meta
    elif metadata is None:
        meta_file = Path(metadata_path)
        metadata = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

    threshold = float(metadata.get("confidence_threshold", 0.50))
    probas = model.predict_proba([judul_bersih])[0]
    classes = list(model.classes_)

    sorted_indices = np.argsort(probas)[::-1]
    best_idx = int(sorted_indices[0])
    kategori_utama = str(classes[best_idx])
    confidence = float(probas[best_idx])

    top_k_kategori = []
    for idx in sorted_indices[: max(1, top_k)]:
        kode = str(classes[int(idx)])
        prob = float(probas[int(idx)])
        top_k_kategori.append(
            {
                "kategori": kode,
                "label_id": LABEL_KATEGORI_ID.get(kode, kode),
                "probabilitas": round(prob, 4),
                "persentase": round(prob * 100, 2),
            }
        )

    kata_kunci = _ekstrak_kata_kunci_penentu(
        model=model,
        judul_bersih=judul_bersih,
        class_idx=best_idx,
        top_n_keywords=top_n_keywords,
    )

    return {
        "judul_input": judul_bersih,
        "kategori_utama": kategori_utama,
        "label_id": LABEL_KATEGORI_ID.get(kategori_utama, kategori_utama),
        "confidence": round(confidence, 4),
        "confidence_persen": round(confidence * 100, 2),
        "confidence_threshold": threshold,
        "is_ambiguous": bool(confidence < threshold),
        "top_k_kategori": top_k_kategori,
        "kata_kunci_penentu": kata_kunci,
    }


if __name__ == "__main__":
    contoh_judul = [
        "Bank Indonesia Tahan Suku Bunga Acuan di Level 5,75 Persen",
        "Resep Nasi Goreng Kampung Spesial yang Gurih dan Praktis",
        "Timnas Indonesia Siap Hadapi Thailand di Final Piala AFF",
        "Apple Resmi Merilis Update iOS Terbaru untuk Pengguna iPhone",
        "Jadwal Latihan Olaharaga Timnas Indonesia Jelang Laga Uji Coba",
    ]
    mdl, meta = muat_model()
    for teks in contoh_judul:
        out = prediksi_judul_berita(teks, model=mdl, metadata=meta)
        print(
            f"[{out['kategori_utama']} | {out['confidence_persen']}% | "
            f"Ambigu={out['is_ambiguous']}] {teks}"
        )
        print("  Kata kunci penentu:", out["kata_kunci_penentu"])
