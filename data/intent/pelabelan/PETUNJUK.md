# Petunjuk pelabelan set uji intent

Baca dulu `docs/intent/pedoman-pelabelan.md` (definisi, prioritas, kasus ambigu).

1. Buka file milikmu (`pelabel_1.csv` atau `pelabel_2.csv`) di Google Sheets
   (File > Impor > Unggah, pemisah koma). Di Excel: Data > From Text/CSV, encoding UTF-8.
2. Untuk tiap baris, baca `balasan_asisten_sebelumnya` lalu `pesan_pelanggan`.
3. Isi kolom `label` dengan nama label atau angka:

| Angka | Label |
|---|---|
| 1 | `pemesanan` |
| 2 | `tanya_menu` |
| 3 | `info_resto` |
| 4 | `keluhan` |
| 5 | `sapaan_penutup` |
| 6 | `di_luar_topik` |

4. Ragu? Tetap pilih label terbaik dan tulis alasannya di `catatan`.
5. Kerjakan sendiri: jangan melihat file pelabel lain dan jangan berdiskusi sebelum selesai.
6. Simpan kembali sebagai CSV dengan nama yang sama di folder ini, lalu jalankan
   `.venv/bin/python scripts/intent_labeling.py gabung`.
