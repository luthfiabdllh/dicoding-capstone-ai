# Prosedur validasi mingguan label intent (Fase V)

Tujuan: mengukur akurasi label intent pada pesan pelanggan nyata dan memutuskan kapan tanda **beta** di dasbor dilepas. Keputusan privasi: antrean contoh hanya untuk tim pengembang, disimpan 90 hari (`prd-chatbot.md` bagian 2).

## Setiap Senin (untuk minggu sebelumnya)

1. **Ambil sampel** (dijalankan pemilik akses database produksi, bukan tim DS; cukup akses baca ke skema `chatbot`):

   ```bash
   DATABASE_URL=postgresql://... .venv/bin/python scripts/intent_review.py ambil --minggu 2026-W50
   ```

   Hasilnya di `data/intent/validasi/2026-W50/` (tidak di-commit): `sampel.csv` (lengkap, termasuk label produksi), `pelabel_1.csv`, `pelabel_2.csv`, dan `PETUNJUK.md`. Bawaan 70 contoh `acak` + 40 contoh `sulit`.

2. **Bagikan** satu file ke tiap pelabel tim DS beserta `PETUNJUK.md` dan `docs/intent/pedoman-pelabelan.md`, lewat saluran internal tim (bukan grup publik). File pelabel tidak memuat label produksi.

3. **Gabungkan** setelah keduanya selesai (file disimpan kembali dengan nama sama):

   ```bash
   .venv/bin/python scripts/intent_review.py gabung --minggu 2026-W50
   ```

   Keluarannya:
   - kappa antar pelabel; di bawah 0,7 berarti pedoman perlu diperjelas dulu;
   - akurasi label produksi pada sampel **acak** dengan interval kepercayaan 95%;
   - recall `keluhan`, akurasi per sumber label (aturan, model, LLM), dan akurasi model tanpa LLM pada kasus sulit;
   - salah label tersering;
   - `perbedaan.csv`: bahas, lalu isi `label_final` di `sampel.csv` dan jalankan `gabung` lagi.

   Angka (tanpa pesan) ditulis ke `docs/intent/validasi-mingguan.md` dan `.json`; commit kedua file itu.

4. **Tindak lanjut** bila minggu itu tidak lulus:
   - kesalahan terkumpul di satu pola: tambah templat atau parafrase untuk pola itu, latih ulang, rilis versi model baru lewat S3;
   - model sering salah tetapi LLM benar pada kasus sulit: naikkan `INTENT_THRESHOLD` agar lebih banyak pesan ke LLM (tanpa rilis model);
   - aturan tool salah: perbaiki `INTENT_BY_TOOL` di `app/chatbot/intent.py`.

## Lepas beta

Kriteria: akurasi sampel acak ≥ 90% dengan minimal 60 sampel acak dan recall `keluhan` ≥ 90%, **dua minggu berturut-turut**. `gabung` mencetak "KRITERIA LEPAS BETA TERPENUHI" bila tercapai. Lalu set `INTENT_BETA=false` di layanan AI dan restart; Nest meneruskannya ke dasbor tanpa perubahan kode.

Bila trafik kecil sehingga sampel acak di bawah 60 per minggu, naikkan `INTENT_REVIEW_SAMPLE_RATE` (bawaan 0,05).

## Melatih ulang dengan data nyata

Setelah minimal 300 pesan berlabel final terkumpul:

```bash
.venv/bin/python scripts/intent_review.py ekspor
.venv/bin/python scripts/train_intent.py --version intent-v1.2.0 --check-gates \
    --nyata data/intent/validasi/nyata.csv --bobot-nyata 3 --llm-baseline \
    --evals-results evals/results/<hasil-evals>.json
```

Data nyata dibagi per sesi (80% latih, 20% uji nyata) dan diberi bobot 3. Laporan membandingkan model gabungan dengan model sintetis saja pada uji nyata; rilis hanya bila gabungan tidak lebih buruk. Data nyata memakai penyamaran menu Banyu Bening; tenant lain perlu file menunya sendiri.
