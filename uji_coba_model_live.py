"""
Aplikasi Uji Coba Model Klasifikasi Judul Berita (Live Demo Web Lokal & CLI)
Menggunakan best_model_news_classifier.joblib via panduan_integrasi_streamlit.py.

Mode Web (default):
    python uji_coba_model_live.py
    Lalu buka http://127.0.0.1:8501 di browser.

Mode CLI Interaktif:
    python uji_coba_model_live.py --cli
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from panduan_integrasi_streamlit import muat_model, prediksi_judul_berita

MODEL: Any = None
METADATA: dict[str, Any] = {}


def build_html_page(metadata: dict[str, Any]) -> str:
    model_name = str(metadata.get("model_name", "Soft-Voting Ensemble (Hybrid Word+Char)"))
    test_metrics = metadata.get("test_metrics", {})
    acc = float(test_metrics.get("Accuracy", 0.7847)) * 100
    macro_f1 = float(test_metrics.get("Macro_F1", 0.7318))
    top3_acc = float(metadata.get("top3_accuracy", 0.9404)) * 100

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Uji Coba Live Model Klasifikasi Berita</title>
<style>
  :root {{
    --bg: #f4f6fb;
    --card: #ffffff;
    --primary: #1f4e79;
    --accent: #2563eb;
    --ok-bg: #dcfce7;
    --ok-fg: #166534;
    --warn-bg: #fef3c7;
    --warn-fg: #92400e;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .container {{
    max-width: 880px;
    margin: 28px auto;
    padding: 0 18px;
  }}
  .header {{
    background: linear-gradient(135deg, #1f4e79, #1e3a8a);
    color: #fff;
    border-radius: 14px;
    padding: 22px 26px;
    box-shadow: 0 10px 25px rgba(30, 58, 138, 0.16);
  }}
  .header h1 {{
    margin: 0 0 6px;
    font-size: 1.45rem;
  }}
  .header p {{
    margin: 0 0 14px;
    opacity: 0.92;
    font-size: 0.95rem;
  }}
  .stats {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .stat-pill {{
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.84rem;
    font-weight: 600;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 24px;
    margin-top: 18px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
  }}
  label {{
    display: block;
    font-weight: 600;
    margin-bottom: 8px;
    font-size: 0.96rem;
  }}
  .input-row {{
    display: flex;
    gap: 10px;
  }}
  input[type="text"] {{
    flex: 1;
    padding: 12px 14px;
    border: 1.5px solid #cbd5e1;
    border-radius: 10px;
    font-size: 1rem;
    outline: none;
  }}
  input[type="text"]:focus {{
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14);
  }}
  button.primary {{
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-size: 0.98rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }}
  button.primary:hover {{ background: #1d4ed8; }}
  .examples {{
    margin-top: 14px;
  }}
  .examples-title {{
    font-size: 0.84rem;
    color: var(--muted);
    margin-bottom: 8px;
    font-weight: 600;
  }}
  .ex-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .ex-btn {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 0.82rem;
    cursor: pointer;
    color: #1e293b;
    text-align: left;
  }}
  .ex-btn:hover {{
    background: #eff6ff;
    border-color: #93c5fd;
  }}
  .result-box {{
    display: none;
  }}
  .result-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }}
  .cat-main {{
    font-size: 1.5rem;
    font-weight: 800;
    color: var(--primary);
  }}
  .cat-sub {{
    font-size: 0.95rem;
    color: var(--muted);
  }}
  .badge {{
    display: inline-block;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 700;
  }}
  .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
  .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
  .section-title {{
    margin: 16px 0 10px;
    font-size: 0.95rem;
    font-weight: 700;
    color: #1e293b;
  }}
  .bar-row {{
    margin-bottom: 10px;
  }}
  .bar-label {{
    display: flex;
    justify-content: space-between;
    font-size: 0.9rem;
    margin-bottom: 4px;
  }}
  .bar-track {{
    height: 11px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    background: linear-gradient(90deg, #2563eb, #1f4e79);
    border-radius: 999px;
  }}
  .kw-wrap {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .kw-chip {{
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1e40af;
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 0.86rem;
    font-weight: 600;
  }}
  .latency {{
    margin-top: 12px;
    font-size: 0.82rem;
    color: var(--muted);
  }}
</style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>Uji Coba Live Model Klasifikasi Judul Berita</h1>
      <p>Model Aktif: <strong>{model_name}</strong> (dimuat langsung dari <code>best_model_news_classifier.joblib</code>)</p>
      <div class="stats">
        <span class="stat-pill">Akurasi Uji (10.000 data): {acc:.2f}%</span>
        <span class="stat-pill">Macro F1: {macro_f1:.4f}</span>
        <span class="stat-pill">Top-3 Accuracy: {top3_acc:.2f}%</span>
        <span class="stat-pill">9 Kategori Detikcom</span>
      </div>
    </div>

    <div class="card">
      <label for="judulInput">Masukkan Judul Berita Berbahasa Indonesia:</label>
      <div class="input-row">
        <input id="judulInput" type="text" placeholder="Contoh: Bank Indonesia Tahan Suku Bunga Acuan dan Rupiah Menguat" />
        <button id="predictBtn" class="primary" type="button">Prediksi Kategori</button>
      </div>

      <div class="examples">
        <div class="examples-title">Atau klik cepat contoh uji (termasuk kasus typo &amp; judul ambigu):</div>
        <div class="ex-grid">
          <button class="ex-btn" type="button" data-title="Bank Indonesia Tahan Suku Bunga Acuan dan Rupiah Menguat">Ekonomi: Bank Indonesia Tahan Suku Bunga...</button>
          <button class="ex-btn" type="button" data-title="Honda Luncurkan Motor Listrik Baru dengan Jarak Tempuh 120 Km">Otomotif: Honda Luncurkan Motor Listrik...</button>
          <button class="ex-btn" type="button" data-title="Resep Nasi Goreng Kampung Spesial yang Gurih dan Praktis">Kuliner: Resep Nasi Goreng Kampung...</button>
          <button class="ex-btn" type="button" data-title="Apple Resmi Merilis Update iOS Terbaru untuk Pengguna iPhone">Teknologi: Apple Resmi Merilis Update iOS...</button>
          <button class="ex-btn" type="button" data-title="Jadwal Latihan Olaharaga Timnas Indonesia Jelang Laga Uji Coba">Uji Typo: Jadwal Latihan Olaharaga...</button>
          <button class="ex-btn" type="button" data-title="Jokowi Pesan 2 Juta Obat Avigan untuk Kesembuhan Pasien Corona">Uji Lintas-Topik: Jokowi Pesan 2 Juta Obat...</button>
          <button class="ex-btn" type="button" data-title="Permisi...">Uji Judul Sangat Pendek: Permisi...</button>
        </div>
      </div>
    </div>

    <div id="resultCard" class="card result-box">
      <div class="result-top">
        <div>
          <div class="cat-main" id="catMain">-</div>
          <div class="cat-sub" id="catSub">-</div>
        </div>
        <div id="confBadge" class="badge badge-ok">-</div>
      </div>

      <div class="section-title">Rekomendasi Top-3 Kategori (Probabilitas Model):</div>
      <div id="top3Container"></div>

      <div class="section-title">Kata / Sub-kata Kunci Penentu Prediksi:</div>
      <div id="kwContainer" class="kw-wrap"></div>

      <div id="latencyInfo" class="latency"></div>
    </div>
  </div>

<script>
  const inputEl = document.getElementById("judulInput");
  const btnEl = document.getElementById("predictBtn");
  const resultCard = document.getElementById("resultCard");

  async function runPredict(judul) {{
    const clean = (judul || "").trim();
    if (!clean) {{
      alert("Silakan masukkan judul berita terlebih dahulu.");
      return;
    }}
    btnEl.disabled = true;
    btnEl.textContent = "Memproses...";
    try {{
      const resp = await fetch("/api/predict", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ judul: clean }}),
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        alert(data.error || "Terjadi kesalahan.");
        return;
      }}
      document.getElementById("catMain").textContent =
        data.kategori_utama.toUpperCase() + " — " + data.label_id;
      document.getElementById("catSub").textContent =
        "Judul: \\"" + data.judul_input + "\\"";

      const badge = document.getElementById("confBadge");
      if (data.is_ambiguous) {{
        badge.className = "badge badge-warn";
        badge.textContent =
          "Keyakinan " + data.confidence_persen.toFixed(2) + "% (Ambigu < 50% — Cek Top-3)";
      }} else {{
        badge.className = "badge badge-ok";
        badge.textContent =
          "Keyakinan Tinggi: " + data.confidence_persen.toFixed(2) + "%";
      }}

      const top3 = document.getElementById("top3Container");
      top3.innerHTML = "";
      data.top_k_kategori.forEach((item, idx) => {{
        const row = document.createElement("div");
        row.className = "bar-row";
        row.innerHTML = `
          <div class="bar-label">
            <span><strong>#${{idx + 1}} ${{item.kategori}}</strong> (${{item.label_id}})</span>
            <span><strong>${{item.persentase.toFixed(2)}}%</strong></span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width: ${{Math.min(100, item.persentase)}}%"></div>
          </div>
        `;
        top3.appendChild(row);
      }});

      const kwWrap = document.getElementById("kwContainer");
      kwWrap.innerHTML = "";
      if (data.kata_kunci_penentu && data.kata_kunci_penentu.length > 0) {{
        data.kata_kunci_penentu.forEach((kw) => {{
          const chip = document.createElement("span");
          chip.className = "kw-chip";
          chip.textContent = `${{kw.fitur}} (${{kw.tipe}}, +${{kw.skor_kontribusi.toFixed(4)}})`;
          kwWrap.appendChild(chip);
        }});
      }} else {{
        kwWrap.textContent = "Tidak ada fitur kata/sub-kata dominan yang terdeteksi.";
      }}

      document.getElementById("latencyInfo").textContent =
        `Waktu inferensi model nyata: ${{data.latency_ms.toFixed(2)}} ms`;
      resultCard.style.display = "block";
    }} finally {{
      btnEl.disabled = false;
      btnEl.textContent = "Prediksi Kategori";
    }}
  }}

  btnEl.addEventListener("click", () => runPredict(inputEl.value));
  inputEl.addEventListener("keydown", (e) => {{
    if (e.key === "Enter") runPredict(inputEl.value);
  }});
  document.querySelectorAll(".ex-btn").forEach((b) => {{
    b.addEventListener("click", () => {{
      const t = b.getAttribute("data-title");
      inputEl.value = t;
      runPredict(t);
    }});
  }});
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in ("/", "/index.html"):
            self.send_response(404)
            self.end_headers()
            return
        html = build_html_page(METADATA).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self._send_json(404, {"error": "Endpoint tidak ditemukan."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)
            judul = str(req.get("judul", "")).strip()
            if not judul:
                self._send_json(400, {"error": "Judul berita tidak boleh kosong."})
                return
            t0 = time.perf_counter()
            res = prediksi_judul_berita(judul, model=MODEL, metadata=METADATA)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._send_json(200, res)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def run_cli() -> None:
    print(f"Model dimuat: {METADATA.get('model_name')} | Siap diuji!")
    while True:
        try:
            judul = input("\nMasukkan judul berita (ketik 'keluar' untuk berhenti): ").strip()
        except EOFError:
            break
        if not judul or judul.lower() in ("keluar", "exit", "quit"):
            break
        t0 = time.perf_counter()
        out = prediksi_judul_berita(judul, model=MODEL, metadata=METADATA)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  Kategori Utama : {out['kategori_utama']} ({out['label_id']}) — {out['confidence_persen']}%")
        print(f"  Status Ambigu  : {'YA (< 50%)' if out['is_ambiguous'] else 'TIDAK (Keyakinan Tinggi)'}")
        print("  Top-3 Kandidat :", ", ".join(f"{t['kategori']} ({t['persentase']}%)" for t in out["top_k_kategori"]))
        print("  Kata Penentu   :", ", ".join(f"{k['fitur']} (+{k['skor_kontribusi']:.4f})" for k in out["kata_kunci_penentu"]) or "-")
        print(f"  Waktu Inferensi: {ms:.2f} ms")


def run_server() -> None:
    server = None
    chosen_port = 8501
    for port in (8501, 8502):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
            chosen_port = port
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError("Gagal membuka port 8501 atau 8502.")
    print(f"SERVER_READY http://127.0.0.1:{chosen_port}", flush=True)
    server.serve_forever()


def main() -> None:
    global MODEL, METADATA
    parser = argparse.ArgumentParser(description="Live demo klasifikasi judul berita.")
    parser.add_argument("--cli", action="store_true", help="Jalankan mode interaktif di terminal.")
    args = parser.parse_args()

    MODEL, METADATA = muat_model()
    if args.cli:
        run_cli()
    else:
        run_server()


if __name__ == "__main__":
    main()
