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

## Pelabelan set uji (dua pelabel tim DS)

Pelabel **tidak** mengisi `uji.csv` langsung, supaya tidak melihat label draf atau isian pelabel lain.

1. `.venv/bin/python scripts/intent_labeling.py siapkan` membuat `pelabelan/pelabel_1.csv` dan `pelabel_2.csv` (tanpa label draf, id, dan sumber; urutan diacak berbeda) serta `pelabelan/PETUNJUK.md`.
2. Kirim satu file ke tiap pelabel bersama `PETUNJUK.md` dan `docs/intent/pedoman-pelabelan.md`. Kolom `label` boleh diisi nama label atau angka 1-6.
3. Simpan kembali file yang sudah diisi di `pelabelan/` dengan nama yang sama, lalu jalankan `scripts/intent_labeling.py gabung`. Skrip mengisi `label_pelabel_1`, `label_pelabel_2`, dan `label_final` (bila sepakat) di `uji.csv`, menghitung Cohen's kappa (target ≥ 0,7), dan menulis `pelabelan/perbedaan.csv`.
4. Bahas tiap baris di `perbedaan.csv`, lalu isi `label_final` di `uji.csv`. `gabung` berikutnya tidak menimpa isian itu. Bila kappa < 0,7, perjelas pedoman dulu.
5. Setelah semua `label_final` terisi, `scripts/train_intent.py` memakai label itu, bukan label draf.

`build_intent_data.py uji` mempertahankan isian pelabel bila pesan dan konteks barisnya tidak berubah.
