# Model Card: Intent Chatbot `intent-v1.1.0`

Status: kandidat (2026-12-01). Set uji masih memakai **label draf**; angka di bawah dihitung ulang setelah dua pelabel tim DS mengisi `data/intent/uji.csv`.

## Tujuan pemakaian

- Memberi satu label intent pada pesan pelanggan chatbot pemesanan, **setelah giliran selesai**, untuk analitik dasbor (Owner, Admin tenant, Platform Admin).
- Dipakai hanya untuk giliran tanpa tool penentu (`app/chatbot/intent.py`), dan hanya bila keyakinannya ≥ ambang; sisanya diberi label oleh LLM.
- Sebelum balasan, router juga membaca prediksi model lokal yang mencapai ambang. Intent luar topik mengembalikan pengalihan ke menu. Lima intent lain memberi petunjuk alur kepada agen. Pengiriman keluhan tetap memerlukan tool `laporkan_keluhan`. Hasil uji per pertanyaan ada di README.

## Label

`pemesanan`, `tanya_menu`, `info_resto`, `keluhan`, `sapaan_penutup`, `di_luar_topik` (definisi: `pedoman-pelabelan.md`, versi `v1`). Untuk laporan DS, dua label terakhir dipetakan ke `lainnya`.

## Masukan dan model

- Masukan: pasangan (balasan asisten sebelumnya, pesan pelanggan). Nama menu tenant diganti `menu_x` (`MenuMasker`) sebelum masuk model, supaya model tidak menghafal menu satu restoran. Varian nama: nama lengkap, tanpa embel-embel ("Spesial BB"), singkatan umum ("nasgor"), dan dua kata pertama untuk nama ≥ 3 kata ("soto ayam" untuk Soto Ayam Kampung; sejak `v1.1.0`, skema fitur `2`).
- Fitur: TF-IDF kata (1-2) dan karakter `char_wb` (2-5) atas pesan, TF-IDF kata (1-2) atas balasan sebelumnya.
- Klasifikasi: LogisticRegression (`class_weight='balanced'`, C dipilih dari {1, 4, 10} lewat validasi; terpilih 4). Tanpa kalibrasi tambahan: ECE validasi 0,03, dan kalibrasi sigmoid/isotonik tidak memperbaikinya.
- Ukuran artefak sekitar 500 KB; latensi p95 sekitar 1-2 ms per pesan (CPU).

## Data

Semua sintetis; tidak ada pesan pelanggan asli.

| Sumber | Baris | Keterangan |
|---|---|---|
| Templat (`latih_templat.csv`) | 2.691 | 52 kelompok templat, menu asli Banyu Bening, slang, salah ketik, 10% campuran Jawa |
| Parafrase DeepSeek | 1.747 | Variasi dari baris templat; id templat ikut sumbernya |
| Kalimat baru DeepSeek | 656 | Per label dan konteks |
| Dibuang karena mirip set uji | 12 | Sama atau hampir kembar (rasio ≥ 0,85) dengan pesan uji > 3 kata |

Set uji: 130 baris = 78 giliran skenario `evals/` (menu MOCK, balasan asisten dari transkrip evals) + 52 kasus tulisan tangan (keluhan, Jawa, pesan lanjutan). Tidak pernah dipakai melatih atau masuk prompt parafrase.

## Hasil (label draf)

| | Akurasi | Macro-F1 | Recall keluhan | Biaya / 1.000 pesan |
|---|---|---|---|---|
| Validasi, split per templat | 77,0% | 0,65 | | |
| Uji, model saja | 89,2% | 0,86 | 92,9% | 0 |
| Uji, model di atas ambang 0,7 (75,4% pesan) | 96,9% | | | 0 |
| Uji, hibrida model + LLM | 96,9% | 0,97 | 100% | US$0,036 |
| Uji, LLM zero-shot saja | 99,2% | 0,99 | 100% | US$0,145 |
| Uji, model Kode D (5 kelas) | 61,5% | 0,63 | | 0 |

Alur produksi (aturan tool dulu) pada 78 giliran evals + 52 kasus tambahan. Label aturan diambil dari tool per giliran di hasil evals `20261123-201303`; kasus tambahan tidak punya transkrip sehingga tidak pernah berlabel aturan, jadi porsi LLM di produksi kemungkinan lebih kecil.

| Alur | Akurasi | Macro-F1 | Recall keluhan | Porsi ke LLM | Biaya / 1.000 pesan |
|---|---|---|---|---|---|
| (1) Aturan tool saja | 95,5% dari 33,8% pesan yang berlabel | | | | 0 |
| Aturan + model (tanpa LLM) | 91,5% | 0,88 | 92,9% | 0% | 0 |
| (3) Aturan + LLM | 97,7% | 0,98 | 100% | 66,2% | sekitar US$0,096 |
| **(4) Aturan + model + LLM (dipakai)** | **96,2%** | **0,96** | **100%** | **15,4%** | **US$0,022** |

(4) dan (3) berbeda dua baris dari 130, sedangkan biaya (4) sekitar seperlimanya. Angka LLM berubah antarjalan (97,7% → 98,5% → 99,2%) walau `temperature=0`, jadi selisih (3) dan (4) di bawah derau ini.

Dibanding `v1.0.0` (tanpa varian dua kata pertama): akurasi uji sama (89,2%), cakupan di atas ambang turun dari 78,5% ke 75,4%. Pada pesanan dengan nama yang dipotong ("bihun goreng 2", "ayam goreng 2"), `v1.0.0` salah 7 dari 8 dengan keyakinan sekitar 0,35, sedangkan `v1.1.0` benar 8 dari 8 dengan keyakinan ≥ 0,93. Kasus ini tidak ada di set uji, sehingga perbaikannya tidak terlihat di tabel.

Rincian per kelas, confusion matrix, dan daftar salah prediksi ada di `artifacts/intent-v1.1.0/laporan.md` (dibuat ulang oleh `scripts/train_intent.py`).

## Batasan yang diketahui

- **Data sintetis**: pola kalimat berasal dari templat dan satu LLM; gaya pelanggan nyata bisa berbeda. Karena itu rilis bertanda beta dan divalidasi mingguan (Fase V).
- **Penulis templat dan set uji sama** (dibantu Claude). Kalimat yang tersalin sudah diganti dan kemiripan disaring, tetapi bias gaya tetap mungkin. Akurasi validasi per templat (77%) lebih rendah dari uji (89%), artinya pola kalimat yang benar-benar baru lebih sulit.
- **Kelas kecil di set uji**: `sapaan_penutup` dan `di_luar_topik` masing-masing 9 baris; angka per kelasnya kasar.
- **Pesanan pendek dengan nama menu yang tidak dikenali** (salah ketik berat, singkatan baru, atau potongan selain dua kata pertama seperti "ayam kampung") masih sering salah; di produksi sebagian besar giliran ini dilabeli aturan tool.
- **LLM zero-shot** diberi tabel label dari pedoman yang memuat beberapa contoh mirip set uji, sehingga angkanya mungkin sedikit terlalu tinggi.
- Hanya bahasa Indonesia santai dan campuran Jawa umum.

## Melatih ulang

```bash
.venv/bin/python scripts/build_intent_data.py latih
.venv/bin/python scripts/paraphrase_intent.py          # berbayar, sekali jalan
.venv/bin/python scripts/train_intent.py --version intent-v1.1.1 --check-gates \
    --ds-model ../dicoding-capstone-ds/models/model_intent_classifier.joblib --llm-baseline \
    --evals-results evals/results/20261123-201303-deepseek-deepseek-flash.json
```

Rilis: unggah `model.joblib` dan `manifest.json` ke `intent/models/<versi>/` di bucket artefak, perbarui `intent/models/latest.json` menjadi `{"version": "<versi>", "manifestKey": "intent/models/<versi>/manifest.json"}`, lalu panggil `POST /v1/internal/intent/reload` (atau restart). Rollback: kembalikan pointer ke versi lama, lalu reload.

Gerbang: akurasi uji di atas ambang ≥ 85% dengan cakupan ≥ 50%, recall keluhan ≥ 90%, latensi p95 < 20 ms. Manifest mencatat SHA-256 artefak, hash dataset, seed, C, ambang, dan versi sklearn.
