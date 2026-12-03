# Modul forecast: kontrak API dan operasi

Modul `app/forecast/` meramal pemakaian bahan 7 hari ke depan dan menyusun saran stok. Layanan **tanpa status**, mengikuti pola modul rekomendasi: Nest mengirim riwayat pemakaian dan stok, layanan mengembalikan hasil. Layanan tidak menarik data sendiri, tidak menyimpan data tenant, dan tidak boleh dibuka ke publik (hanya dipanggil Nest dengan `X-Service-Token`).

> **Status: usulan kontrak.** Belum disepakati dengan tim backend. Model dilatih dari data sintetis; jangan dipakai untuk keputusan nyata sebelum dilatih ulang dengan penjualan asli.

## Alur

```
Nest --(X-Service-Token, riwayat pemakaian harian semua bahan + stok saat ini)--> POST /v1/internal/forecast/stock-advice
Nest <--(forecast per bahan, saran beli, estimasi biaya)--
```

Pemakaian bahan harian dihitung Nest: jumlah `quantity` item pesanan berstatus `paid` dikali takaran resep per porsi (`qty_per_portion`), per bahan per hari, dalam `base_unit` bahan. Hari tanpa pemakaian harus dikirim sebagai `0`.

## Endpoint

Semua endpoint di bawah `/v1/internal/forecast`, wajib header `X-Service-Token` (sama dengan token layanan lain; `FORECAST_SERVICE_TOKEN` bila diisi, jika tidak `CHATBOT_SERVICE_TOKEN`).

| Metode | Path | Fungsi |
|---|---|---|
| POST | `/predict` | Forecast pemakaian harian per bahan |
| POST | `/stock-advice` | Forecast + saran beli (butuh `currentStock` semua bahan) |
| POST | `/reload` | Muat ulang model dari sumber artefak (setelah rilis model baru) |
| GET | `/health` (tingkat aplikasi) | Memuat `forecast_ready` dan `forecast_model_version` |

### Request (`/predict` dan `/stock-advice`)

```json
{
  "tenantId": "BBR001",
  "asOfDate": "2026-10-31",
  "horizonDays": 7,
  "ingredients": [
    {
      "id": "ING001",
      "name": "Ayam Potong (Paha/Dada)",
      "category": "protein",
      "unit": "gram",
      "shelfLifeDays": 2,
      "minimumStock": 800,
      "unitCostIdr": 36,
      "currentStock": 1200,
      "purchaseStep": 50,
      "usage": [0, 410, 380, "... satu angka per hari, terlama dulu, hari terakhir = asOfDate"]
    }
  ]
}
```

Aturan data:

- `usage` **sepanjang sama untuk semua bahan** (hari yang sama), berurutan dari yang terlama, hari terakhir = `asOfDate`. Nilai >= 0.
- Kirim **semua bahan tenant**, bukan sebagian: faktor hari dipelajari dari seluruh bahan sekaligus. Bahan yang tidak pernah terpakai tetap dikirim (nol semua).
- Panjang riwayat 35 sampai 400 hari. **Disarankan >= 90 hari.** Uji sensitivitas pada data riset (forecast dari jendela pendek dibandingkan jendela 150 hari): jendela 35 hari menggeser total +9,8% (selisih per bahan 12%), 60 hari +3,0% (6%), 90 hari +1,7% (4%), 120 hari +1,4% (2%). Skala bahan dan kelompok bahan dihitung dari jendela yang dikirim.
- `horizonDays` 1 sampai 7 (bawaan 7). `currentStock` wajib untuk `/stock-advice`. `purchaseStep` opsional (kelipatan beli); bawaan 50 untuk gram/ml dan 1 untuk pcs.
- Maksimal `FORECAST_MAX_INGREDIENTS` bahan (500) dan `FORECAST_MAX_HISTORY_DAYS` hari (400).

### Response `/predict`

```json
{
  "asOfDate": "2026-10-31",
  "dates": ["2026-11-01", "...", "2026-11-07"],
  "horizonDays": 7,
  "modelVersion": "forecast-v1.0.0",
  "serviceLevel": 0.95,
  "items": [
    {
      "id": "ING001", "group": "rutin", "reliable": true,
      "daily": [249.8, 197.1, 188.9, 189.9, 205.4, 238.9, 238.8],
      "weeklyTotal": 1508.8,
      "baselineDaily": [290.7, 202.7, 237.9, 206.3, 188.9, 305.4, 298.7],
      "note": ""
    }
  ]
}
```

- `group`: `rutin`, `jarang`, `sangat_jarang`, atau `tanpa_riwayat` (dari proporsi hari tanpa pemakaian di riwayat).
- `reliable=false` untuk bahan `sangat_jarang` (forecast tidak boleh diandalkan) dan `tanpa_riwayat` (`daily` = `null`, tidak diramal).
- `baselineDaily` = pembanding sederhana (level bahan x faktor hari) untuk memantau model.

### Response `/stock-advice`

Per bahan: `coverDays` (min(7, umur simpan)), `need` (jumlah forecast selama cakupan), `safetyStock`, `targetStock`, `currentStock`, `suggestedPurchase`, `estimatedCostIdr`, `belowMinimumStock`, `reliable`, `note`; plus `totalEstimatedCostIdr`, `modelVersion`, `serviceLevel`.

Aturan:

- `targetStock = need + safetyStock`; `suggestedPurchase = max(0, targetStock - currentStock)` dibulatkan ke atas ke kelipatan beli.
- `safetyStock` = persentil galat peramalan mingguan hasil backtest per kelompok (disimpan di manifest) x skala bahan x akar(coverDays/7). Pengecilan untuk cakupan di bawah 7 hari adalah **asumsi yang belum diuji**.
- `tanpa_riwayat`: target = `minimumStock`. `sangat_jarang`: target tidak boleh di bawah `minimumStock`.
- Tingkat layanan tetap sama dengan saat pembuatan artefak (`serviceLevel`, 0,95). Menurunkannya berarti membuat artefak baru.

### Kode error

Format `{"detail": {"kode", "pesan"}}`:

| Status | `kode` | Penyebab |
|---|---|---|
| 401 | `UNAUTHORIZED` | `X-Service-Token` salah/kosong |
| 422 | `INVALID_REQUEST` | Skema salah, panjang `usage` berbeda antar bahan, id ganda, `currentStock` kosong di `/stock-advice`, terlalu banyak bahan/hari |
| 503 | `MODEL_UNAVAILABLE` | Model belum dimuat atau modul dimatikan (`FORECAST_ENABLED=false`) |

Kegagalan memuat model saat startup tidak menjatuhkan layanan; endpoint forecast menjawab 503 dan chatbot tetap berjalan.

## Konfigurasi

| Variabel | Fungsi |
|---|---|
| `FORECAST_ENABLED` | Saklar modul (bawaan `true`) |
| `FORECAST_SERVICE_TOKEN` | Token khusus; kosong = `CHATBOT_SERVICE_TOKEN` |
| `FORECAST_MODEL_PATH` | Folder artefak lokal (`manifest.json` + `model.joblib`) |
| `FORECAST_S3_BUCKET`, `_ACCESS_KEY`, `_SECRET_KEY`, `_ENDPOINT`, `_REGION` | Sumber artefak S3; bila kosong memakai `SENTIMENT_S3_*` |
| `FORECAST_S3_LATEST_KEY` | Pointer versi terbaru (bawaan `forecast/models/latest.json`) |
| `FORECAST_MAX_INGREDIENTS`, `FORECAST_MAX_HISTORY_DAYS` | Batas ukuran permintaan |

Jika `FORECAST_MODEL_PATH` terisi, folder itu dipakai lebih dulu daripada S3.

## Artefak model

Sama dengan model sentimen: `manifest.json` (versi, `sha256`, kolom fitur, kuantil safety stock, versi scikit-learn) dan `model.joblib` (hanya `RandomForestRegressor`). SHA-256 dan versi skema fitur (`forecast-v1`) diverifikasi sebelum `joblib.load`. Peringatan muncul di `/health` bila versi scikit-learn pelatihan berbeda dari runtime.

Membuat artefak (butuh pandas dan openpyxl hanya untuk skrip ini):

```bash
uv run --with pandas --with openpyxl python scripts/train_forecast.py \
    --dataset <dataset.xlsx> --out-dir artifacts/forecast-v1.0.0 --version forecast-v1.0.0 \
    --safety-quantiles '{"rutin": 4.47, "jarang": 9.05, "sangat_jarang": 28.11}'
```

Fitur pelatihan dan layanan berasal dari kode yang sama (`app/forecast/features.py`). Mengubah fitur berarti menaikkan `FEATURE_SCHEMA_VERSION` dan melatih artefak baru. Kuantil safety stock berasal dari backtest mingguan di notebook riset (`stock-forecasting`), bukan dari skrip.

Belum ada skrip unggah artefak forecast ke S3 (hanya milik sentimen). Untuk sementara pakai `FORECAST_MODEL_PATH`, atau unggah manual `model.joblib`, `manifest.json`, dan pointer `latest.json` (`{"version": ..., "manifestKey": ...}`) ke bucket.

## Hasil riset yang mendasari

Dua lipatan waktu (uji September dan Oktober). WAPE mingguan Random Forest 0,266 vs baseline sederhana 0,268: **selisih tidak meyakinkan**. Galat harian per bahan tinggi (WAPE berbobot ±0,67). Bahan `sangat_jarang` WAPE mingguan >1. Pada backtest Oktober aturan stok menutup 96% minggu tetapi kelebihan stok sekitar 84% dari pemakaian; tingkat layanan sebaiknya ditinjau bersama pemilik usaha. Detail: `stock-forecasting/README.md`.
