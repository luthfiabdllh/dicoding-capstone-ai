# dicoding-capstone-ai

Layanan AI Tumbass (FastAPI). Saat ini berisi chatbot pemesanan; rekomendasi menu (roadmap backend `1.1.0`) akan menjadi modul di layanan yang sama.

Acuan: `../prd-chatbot.md` (apa dan mengapa) dan `../kontrak-chatbot.md` (kontrak dengan Nest dan frontend).

## Cara kerja singkat

```
Frontend --(token sesi + pesan + snapshot keranjang)--> POST /v1/chat/messages (SSE)
   layanan ini --(X-Service-Token + token sesi)--> Nest GET /api/v1/internal/chatbot/context
   layanan ini --> LLM (Gemini / Groq, endpoint OpenAI-compatible) + tool
Frontend <--(teks, tombol_cepat, kartu_menu, keranjang_berubah, selesai/galat)--
```

- Tenant, meja, dan sesi hanya dari token ES256 yang ditandatangani Nest.
- Keranjang tetap milik frontend. Layanan ini memvalidasi perubahan terhadap katalog (aturan sama dengan order Nest) lalu mengirim **operasi**, bukan harga.
- Tidak ada tool untuk membuat pesanan atau pembayaran.

| Modul | Isi |
|---|---|
| `app/main.py` | Endpoint, autentikasi, batas laju, idempotensi `clientMessageId`, SSE + heartbeat |
| `app/agent.py` | Loop agen: model, tool, batas langkah, event |
| `app/tools.py` | Tool (PRD bagian 6) dan validasinya |
| `app/cart.py` | Keranjang kerja satu giliran, `cart_line_id` identik dengan frontend |
| `app/prompts.py` | Instruksi sistem (bagian statis di depan untuk prompt caching) |
| `app/llm/` | Lapisan tipis pembungkus LLM; `fake` untuk uji dan pengembangan frontend |
| `app/nest_client.py` | Klien konteks Nest dengan timeout dan satu kali percobaan ulang |
| `app/store.py` | Sesi percakapan (sementara di memori, lihat Batasan) |
| `evals/` | Set evaluasi, validator, dan runner perbandingan model |

## Menjalankan

Butuh [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # isi NEST_URL, CHATBOT_SERVICE_TOKEN, CHAT_SESSION_PUBLIC_KEY
uv run uvicorn app.main:app --reload --port 8000
```

`LLM_PROVIDER=fake` menjalankan chatbot tanpa API key (selalu membalas teks tiruan) untuk mengembangkan widget frontend.

Pemeriksaan:

```bash
uv run ruff check . && uv run ruff format --check .
uv run python evals/check_scenarios.py
uv run pytest
```

## Evaluasi dan perbandingan model

Isi `GEMINI_API_KEY` dan/atau `GROQ_API_KEY` di `.env`, lalu:

```bash
# satu model, dinilai Gemini kelas besar
uv run python -m evals.run_evals --provider groq --model llama-3.3-70b-versatile
uv run python -m evals.run_evals --provider gemini --model gemini-2.5-flash

# cepat: beberapa skenario, tanpa penilai LLM
uv run python -m evals.run_evals --provider gemini --only E05,E17,E47 --no-judge
```

Laporan ditulis ke `evals/results/` (JSON lengkap + ringkasan Markdown): persentase lulus per kategori, latensi teks pertama p50/p95, token, dan perkiraan biaya bila `--price-in/--price-out` diisi. Nama model dan harga harus dicek ke halaman resmi penyedia saat uji karena sering berubah. Format skenario dijelaskan di `evals/README.md`.

## Batasan saat ini

- **Sesi disimpan di memori proses.** Riwayat hilang saat restart dan tidak dibagi antar-container. Target kontrak bagian 5.5 adalah skema Postgres `chatbot` dengan masa simpan 30 hari; antarmuka `InMemorySessionStore` disiapkan untuk diganti.
- **Batas laju per IP juga di memori.** Di belakang reverse proxy, jalankan uvicorn dengan `--forwarded-allow-ips` yang sesuai agar IP klien terbaca benar.
- Kompatibilitas `stream_options.include_usage` dan tool calling pada endpoint OpenAI-compatible Gemini/Groq belum diuji dengan API key sungguhan.
