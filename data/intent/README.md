# Data intent (Fase M)

Acuan: `../../../rencana-intent.md` dan `../../docs/intent/pedoman-pelabelan.md`. Semua data di sini **sintetis** atau ditulis manual; tidak ada pesan pelanggan asli.

| File | Isi | Dibuat oleh |
|---|---|---|
| `menu_banyu_bening.json` | Nama menu dan kategori aktif Banyu Bening (tanpa kemasan dan item gratis) | `build_intent_data.py menu` dari `master-data.json` seeder backend |
| `latih_templat.csv` | Data latih dari templat: `sebelumnya`, `pesan`, `label`, `templat` (kelompok untuk split), `asal`, `bahasa` (`id`/`jw`) | `build_intent_data.py latih` |
| `latih_llm.csv` | Parafrase baris templat (`asal=parafrase`, id templat sama dengan sumbernya, `sumber_id`) dan kalimat baru per label (`asal=llm_baru`) dari DeepSeek | `paraphrase_intent.py` (berbayar, sekitar US$0,08; jangan dijalankan ulang tanpa alasan) |
| `uji_evals_label.csv` | Label draf untuk tiap giliran `evals/scenarios.yaml` | Ditulis manual |
| `uji_tambahan.csv` | Kasus uji tambahan (keluhan, Jawa, pesan lanjutan, sapaan) yang tidak ada di skenario evals | Ditulis manual |
| `uji.csv` | Set uji gabungan untuk pelabel: `label_draf` + kolom kosong `label_pelabel_1`, `label_pelabel_2` | `build_intent_data.py uji` |

```bash
.venv/bin/python scripts/build_intent_data.py menu \
    --master ../dicoding-capstone-backend/src/database/factories/data/master-data.json
.venv/bin/python scripts/build_intent_data.py latih
.venv/bin/python scripts/build_intent_data.py uji \
    --results evals/results/20261123-201303-deepseek-deepseek-flash.json
```

`uji` membutuhkan hasil evals lengkap (`evals/results/` tidak di-commit) untuk mengambil balasan asisten sebelumnya.

## Aturan

- Set uji tidak pernah dipakai melatih dan tidak pernah dimasukkan ke prompt parafrase.
- Data latih memakai menu asli Banyu Bening; set uji dari skenario evals memakai menu MOCK, sehingga nama menunya belum pernah dilihat model.
- Pesan uji yang sama persis dengan data latih hanya boleh berupa kalimat umum pendek (≤ 3 kata, mis. "halo", "iya", "sudah"); `build_intent_data.py uji` mencetak daftarnya.

## Untuk pelabel tim DS

1. Buka `uji.csv` di spreadsheet. Sembunyikan kolom `label_draf` dan `catatan` dulu.
2. Pelabel 1 mengisi `label_pelabel_1`, pelabel 2 mengisi `label_pelabel_2`, terpisah dan tanpa melihat isian yang lain.
3. Label harus salah satu dari: `pemesanan`, `tanya_menu`, `info_resto`, `keluhan`, `sapaan_penutup`, `di_luar_topik`.
