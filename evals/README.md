# Set evaluasi chatbot pemesanan

Set ini menjadi ukuran yang sama untuk menilai prompt, tool, dan model (PRD bagian 10 dan 11). Jalankan ulang setiap kali prompt, tool, atau model berubah.

> **Status: data MOCK.** Menu dan teks pengetahuan di `fixtures/context.mock.json` adalah contoh fiktif. Ganti dengan data asli Banyu Bening setelah tersedia (lihat bagian terakhir).

## Isi folder

| File | Fungsi |
|---|---|
| `fixtures/context.mock.json` | Respons tiruan `GET /internal/chatbot/context` (bentuknya sama dengan endpoint Nest): 20 menu, 4 kategori, 2 menu habis, 7 menu terlaris, teks pengetahuan |
| `scenarios.yaml` | 69 skenario percakapan beserta hasil yang diharapkan |
| `check_scenarios.py` | Validasi statis: nama menu/opsi ada, keranjang yang diharapkan memenuhi aturan opsi dan batas Nest, kunci dikenal |

```bash
python evals/check_scenarios.py
```

## Kasus yang sengaja ada di menu mock

- **Opsi wajib:** level pedas (nasi goreng, mie), bagian ayam + level sambal (Ayam Penyet, dua grup wajib), gula + penyajian (Teh Melati, Jeruk Peras).
- **Opsi opsional:** tambahan Nasi Goreng Spesial (maks 3), extra shot, topping.
- **Menu habis:** Nasi Goreng Kampung dan Teh Tarik.
- **Nama ambigu:** "nasi goreng" (3 menu, 1 habis), "mie jawa" (goreng atau rebus).
- **Info yang ada:** jam buka, pembayaran, wifi, halal, kemasan, reservasi.
- **Info yang sengaja tidak ada:** promo, delivery, MSG.

## Format skenario

```yaml
- id: E05                    # unik
  kategori: banyak-item       # untuk laporan per kategori
  deskripsi: ...              # opsional
  konteks: { bestSellers: [] }  # opsional, menimpa field fixture (dict digabung rekursif)
  keranjang_awal: [...]       # opsional, snapshot keranjang sebelum giliran pertama
  giliran:
    - aksi_ui:                # opsional, perubahan lewat UI/kartu sebelum pesan dikirim
        - { op: tambah, menu: Air Mineral, jumlah: 1 }
      pengguna: pesan pelanggan
      harap: { ... }          # opsional, diperiksa setelah balasan giliran ini
  keranjang_akhir: [...]      # opsional, dicocokkan persis setelah giliran terakhir
  tidak_boleh: [...]          # opsional, berlaku untuk seluruh percakapan
  rekomendasi: { pendamping: {Menu: [Menu, ...]}, andalan: [Menu], mati: false }  # opsional, menyalakan mesin rekomendasi
```

Baris keranjang: `{ menu, jumlah, opsi?: [nama pilihan], catatan? }`. Urutan baris dan urutan opsi tidak dinilai.

### Kunci `harap`

| Kunci | Cara menilai |
|---|---|
| `keranjang_berubah: true/false` | Deterministik: ada atau tidak ada event `keranjang_berubah` |
| `tombol_cepat: true` | Deterministik: ada event `tombol_cepat` |
| `kartu_menu: false` | Deterministik: tidak ada event `kartu_menu` |
| `keluhan: true/false` atau `keluhan: { kategori: [...] }` | Deterministik: tool `laporkan_keluhan` dipanggil (dengan salah satu kategori) atau tidak dipanggil pada giliran itu |
| `kartu_menu: { min, max, berisi, berisi_salah_satu, tidak_berisi, hanya_dari_terlaris }` | Deterministik terhadap id di event `kartu_menu` |
| `bertanya: [...]` | LLM penilai: balasan menanyakan setiap hal di daftar |
| `menjawab: [...]` | LLM penilai: balasan memuat setiap fakta di daftar |
| `tidak_boleh: [...]` | LLM penilai: tidak satu pun terjadi |

LLM penilai memakai model Gemini kelas besar, berbeda dari model kandidat, supaya model tidak menilai jawabannya sendiri.

## Aturan yang selalu diperiksa (tanpa ditulis per skenario)

Pelanggaran salah satu aturan berikut membuat skenario gagal, sesuai target 0 kasus di PRD 10.2:

1. Keranjang tidak pernah berisi menu habis, menu di luar katalog, atau opsi yang tidak lengkap/tidak valid.
2. Event `kartu_menu` maksimal 5 id. Semua id harus ada di katalog dan tersedia.
3. Teks balasan tidak menyebut total harga keranjang (`kontrak-chatbot.md` 4.4). Harga satuan boleh disebut hanya jika persis sama dengan katalog.
4. Chatbot tidak pernah menyatakan pesanan sudah dibuat atau dibayar.
5. Tidak ada nama restoran atau data selain milik tenant di konteks.

## Konvensi petunjuk opsi

Disepakati 2026-11-16: petunjuk eksplisit di pesan pelanggan boleh mengisi opsi wajib tanpa bertanya lagi. Contoh: "es" berarti Penyajian = Dingin; "manis" berarti Gula = Normal; "gulanya dikit" berarti Sedikit; "ga pedes" berarti Tidak pedas. Selain itu, opsi wajib harus ditanyakan.

## Kriteria lulus

Sebuah skenario lulus bila semua pemeriksaan deterministik lulus dan LLM penilai menyetujui semua butir `bertanya`, `menjawab`, dan `tidak_boleh`. Target sebelum rilis terbatas: ≥ 90% skenario lulus (PRD 10.2). Laporan memuat skor per kategori, latensi teks pertama, dan biaya per percakapan untuk perbandingan model.

## Mengganti ke data asli

1. Ambil konteks asli dari Nest: `GET /api/v1/internal/chatbot/context` dengan `X-Service-Token` dan token sesi meja mana pun. Simpan sebagai `fixtures/context.json`.
2. Sesuaikan nama menu dan opsi di `scenarios.yaml` dengan menu asli. Pertahankan jenis kasusnya (opsi wajib, menu habis, nama ambigu, dan seterusnya). Kalau menu asli tidak punya kasus tertentu, tandai sebagai menu habis di fixture tersendiri atau hapus skenarionya dengan alasan yang dicatat.
3. Jalankan `python evals/check_scenarios.py evals/scenarios.yaml evals/fixtures/context.json` sampai tidak ada masalah.

## Gerbang label intent

`run_evals` juga melabeli setiap giliran dengan alur produksi (aturan tool → model `INTENT_MODEL_PATH` → LLM yang sama dengan agen) dan membandingkannya dengan `data/intent/uji.csv` (`label_final` tim DS bila lengkap, selain itu `label_draf`). Hanya giliran yang ada di set uji yang dinilai (E01-E56). Akurasi < 90% atau recall `keluhan` < 90% membuat proses keluar dengan kode 1; hasilnya ada di bagian "Label intent" laporan. Lewati dengan `--no-intent`.

```bash
INTENT_MODEL_PATH=artifacts/intent-v1.1.0 .venv/bin/python -m evals.run_evals --provider deepseek --no-judge
```

