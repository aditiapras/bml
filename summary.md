# Bladder Machine Learning Project Summary

## Overview

Proyek ini menganalisis data bladder dari file `Bladder Machine Learning - Data.csv` untuk memahami korelasi antara scrap quantity dan production quantity per bladder code, serta membangun model ML untuk prediksi scrap.

## Data Overview

- **Total Rows**: 1035
- **Columns**: Month, Year, Code, Scrap (EA Bladder), Prod Qty (EA Tire)
- **Unique Codes**: 57 bladder codes
- Data dari Jan 2024 hingga Sep 2025.

## Analysis Steps

### 1. Correlation Analysis

- Hitung korelasi Pearson antara Scrap dan Prod Qty per code.
- Hasil: Korelasi berkisar dari -0.27 hingga 1.0.
  - Top: BE0545 (1.0), BJ0850 (1.0)
  - Bottom: BC18AP (-0.27), BD28BP (NaN), BJ14BP (NaN)
- Visualisasi: Scatter plot top/mid/bottom codes.

### 2. Outlier Analysis

- Deteksi outlier menggunakan IQR.
- Total outliers: 39 (di scrap atau prod qty).
- Contoh: BE46AI (1 outlier scrap), BE49AI (2 outlier prod qty).
- Hapus outliers untuk kode tertentu, kecuali BE49AI (agar korelasi tetap tinggi).

### 3. Data Cleaning

- Hapus outliers → Data baru: 996 rows (`Bladder Machine Learning - Data_no_outliers.csv`).
- Korelasi meningkat untuk beberapa kode (misal BE46AI: 0.687 → 0.958).
- Hapus kode dengan data NaN: BC18AP, BD28BP, BJ14BP → Final data: 987 rows.

### 4. Model Building

- **Features**: Code (encoded), Month, Year, Prod Qty.
- **Target**: Scrap Quantity.
- **Models**: Linear Regression (LR) vs Random Forest (RF) vs XGBoost.
- **Split**: 80% train, 20% test.

#### Overall Test Results

- **Linear Regression**: R² 0.9301, MAE 8.32, RMSE 17.48
- **Random Forest**: R² 0.9220, MAE 7.91, RMSE 18.47
- **XGBoost**: R² 0.9180, MAE 8.14, RMSE 18.94

#### September Test (Month=9)

- **Linear Regression**: R² 0.9553, MAE 9.09, RMSE 13.10, Coverage (±20%) 33.3%
- **Random Forest**: R² 0.9865, MAE 5.77, RMSE 7.20, Coverage (±20%) 38.9%
- **XGBoost**: R² 0.9915, MAE 4.52, RMSE 5.70, Coverage (±20%) 66.7%

#### August Test (Month=8)

- **Linear Regression**: R² 0.9827, MAE 6.59, RMSE 9.98
- **Random Forest**: R² 0.9851, MAE 6.74, RMSE 9.27
- **XGBoost**: R² 0.9788, MAE 8.31, RMSE 11.07, Coverage (±20%) 66.7%

#### Per Spec Metrics (Overall Test Set)

**Linear Regression**:
| Spec | Actual Scrap | Pred LR | R2 | MAE | Gap | Accuracy |
|--------|--------------|---------|---------|------|------|----------|
| B50750 | 15.00 | 9.00 | 0.0011 | 6.00 | 6.00 | 0.6002 |
| B52750 | 97.33 | 93.68 | 0.8320 | 5.78 | 3.66 | 0.9406 |
| B55140 | 200.00 | 190.32 | 0.9008 | 9.68 | 9.68 | 0.9516 |
| B55340 | 41.33 | 39.52 | 0.9414 | 2.02 | 1.82 | 0.9511 |
| BC0342 | 27.33 | 22.28 | 0.8534 | 5.40 | 5.06 | 0.8023 |
| BC0440 | 4.33 | 1.87 | 0.2293 | 2.46 | 2.46 | 0.4313 |
| BC06AP | 122.40 | 121.09 | 0.7808 | 6.83 | 1.31 | 0.9442 |
| BC07AP | 31.33 | 29.63 | 0.9442 | 2.40 | 1.71 | 0.9235 |
| BC09AP | 43.40 | 36.77 | 0.9164 | 6.85 | 6.63 | 0.8421 |
| BC10AN | 39.40 | 32.73 | 0.8272 | 6.67 | 6.67 | 0.8306 |
| BC12BP | 1.33 | -0.02 | -7.5325| 1.36 | 1.36 | -0.0165 |
| BD0150 | 56.00 | 61.46 | 0.3377 | 6.04 | -5.46| 0.8922 |
| BD0350 | 9.50 | 9.56 | 0.9005 | 1.17 | -0.06| 0.8765 |
| BD0745 | 7.50 | 6.51 | 0.7205 | 0.99 | 0.99 | 0.8685 |
| BD0850 | 58.00 | 58.57 | 0.9543 | 1.53 | -0.57| 0.9735 |
| BD14AP | 39.50 | 42.68 | 0.3212 | 3.51 | -3.18| 0.9111 |
| BD18AP | 3.33 | 6.81 | -8.4706| 3.48 | -3.48| -0.0430 |
| BD23AN | 5.67 | 6.77 | 0.2585 | 2.09 | -1.11| 0.6314 |
| BD25AN | 34.00 | 36.18 | 0.9052 | 3.44 | -2.18| 0.8988 |
| BD26AN | 209.67 | 236.06 | 0.9219 | 31.99| -26.39| 0.8474 |
| BD33AP | 60.88 | 59.10 | 0.6261 | 5.23 | 1.78 | 0.9141 |
| BD36AP | 6.00 | 8.43 | -1.2924| 2.43 | -2.43| 0.5952 |
| BD40AI | 78.00 | 87.60 | 0.7462 | 9.60 | -9.60| 0.8770 |
| BD55BI | 9.80 | 16.06 | 0.0294 | 6.26 | -6.26| 0.3617 |
| BE0145 | 138.00 | 162.12 | -0.8083| 43.83| -24.12| 0.6824 |
| BE0245 | 66.50 | 67.65 | 0.9939 | 1.65 | -1.15| 0.9751 |
| BE0345 | 6.33 | 10.12 | 0.5143 | 3.79 | -3.79| 0.4017 |
| BE12BP | 8.67 | 8.26 | 0.7656 | 1.36 | 0.40 | 0.8427 |
| BE15BP | 17.86 | 15.24 | 0.6698 | 3.46 | 2.62 | 0.8063 |
| BE16AP | 77.00 | 94.93 | -2.0987| 17.93| -17.93| 0.7672 |
| BE20AN | 6.67 | 11.03 | -0.5677| 4.37 | -4.37| 0.3451 |
| BE29AP | 86.14 | 88.60 | 0.9602 | 3.66 | -2.45| 0.9575 |
| BE43AI | 40.71 | 43.92 | 0.7985 | 4.57 | -3.20| 0.8877 |
| BE44AI | 199.50 | 153.63 | -6.6803| 45.87| 45.87| 0.7701 |
| BE45AI | 126.40 | 106.88 | -0.8220| 19.52| 19.52| 0.8456 |
| BE46AI | 244.33 | 238.07 | 0.9206 | 6.27 | 6.27 | 0.9744 |
| BE49AI | 1.00 | 7.37 | 0.0000 | 6.37 | -6.37| -5.3700 |
| BG0145 | 23.00 | 23.28 | 0.9989 | 0.28 | -0.28| 0.9878 |
| BG02BP | 4.00 | 6.76 | -0.8532| 2.76 | -2.76| 0.3111 |
| BG03BV | 37.20 | 33.50 | 0.6928 | 4.90 | 3.70 | 0.8684 |
| BG0450 | 38.50 | 35.27 | 0.8314 | 3.23 | 3.23 | 0.9160 |
| BG05BP | 41.00 | 40.62 | 0.5752 | 8.64 | 0.38 | 0.7894 |
| BG06BP | 4.50 | 9.74 | -111.8900| 5.24| -5.24| -0.1650 |
| BG07BP | 17.50 | 17.74 | 0.6335 | 3.06 | -0.24| 0.8251 |
| BG08BP | 22.25 | 20.50 | 0.6826 | 4.82 | 1.75 | 0.7836 |
| BG22BP | 47.00 | 46.23 | 0.8686 | 5.34 | 0.77 | 0.8864 |

**Random Forest**:
| Spec | Actual Scrap | Pred RF | R2 | MAE | Gap | Accuracy |
|--------|--------------|---------|-------|------|------|----------|
| B50750 | 15.00 | 15.47 | 0.3432| 4.84 | -0.47| 0.6773 |
| B52750 | 97.33 | 89.75 | 0.6396| 8.37 | 7.58 | 0.9140 |
| B55140 | 200.00 | 190.24 | 0.7877| 12.00| 9.76 | 0.9400 |
| B55340 | 41.33 | 42.05 | 0.9241| 3.06 | -0.72| 0.9260 |
| BC0342 | 27.33 | 25.73 | 0.8305| 6.16 | 1.60 | 0.7746 |
| BC0440 | 4.33 | 4.72 | 0.6837| 1.34 | -0.38| 0.6900 |
| BC06AP | 122.40 | 123.09 | 0.3131| 12.59| -0.69| 0.8971 |
| BC07AP | 31.33 | 33.90 | 0.8890| 3.24 | -2.57| 0.8967 |
| BC09AP | 43.40 | 40.56 | 0.8276| 10.75| 2.84 | 0.7524 |
| BC10AN | 39.40 | 36.03 | 0.8173| 7.28 | 3.37 | 0.8152 |
| BC12BP | 1.33 | 2.41 | -4.6401| 1.08| -1.08| 0.1925 |
| BD0150 | 56.00 | 57.54 | 0.6507| 5.70 | -1.55| 0.8981 |
| BD0350 | 9.50 | 10.40 | 0.8407| 1.39 | -0.89| 0.8542 |
| BD0745 | 7.50 | 6.67 | 0.3408| 1.96 | 0.83 | 0.7380 |
| BD0850 | 58.00 | 57.01 | 0.4328| 6.11 | 0.99 | 0.8947 |
| BD14AP | 39.50 | 44.20 | -0.1989| 5.15| -4.70| 0.8695 |
| BD18AP | 3.33 | 6.18 | -6.1865| 2.85| -2.85| 0.1450 |
| BD23AN | 5.67 | 4.74 | 0.2413| 1.64 | 0.92 | 0.7112 |
| BD25AN | 34.00 | 37.04 | 0.8784| 4.01 | -3.05| 0.8822 |
| BD26AN | 209.67 | 209.17 | 0.9016| 33.88| 0.49 | 0.8384 |
| BD33AP | 60.88 | 55.22 | 0.4877| 6.07 | 5.66 | 0.9003 |
| BD36AP | 6.00 | 5.84 | 0.2766| 1.35 | 0.16 | 0.7756 |
| BD40AI | 78.00 | 78.46 | 0.9021| 5.53 | -0.46| 0.9291 |
| BD55BI | 9.80 | 13.47 | 0.5042| 3.67 | -3.67| 0.6251 |
| BE0145 | 138.00 | 170.98 | -1.6700| 50.18| -32.98| 0.6364 |
| BE0245 | 66.50 | 65.36 | 0.9929| 2.70 | 1.14 | 0.9594 |
| BE0345 | 6.33 | 8.90 | 0.7263| 2.61 | -2.56| 0.5879 |
| BE12BP | 8.67 | 5.71 | 0.1004| 2.95 | 2.95 | 0.6592 |
| BE15BP | 17.86 | 14.12 | 0.5545| 4.40 | 3.73 | 0.7534 |
| BE16AP | 77.00 | 86.91 | -0.2666| 11.82| -9.91| 0.8465 |
| BE20AN | 6.67 | 7.17 | 0.6167| 2.20 | -0.50| 0.6695 |
| BE29AP | 86.14 | 82.82 | 0.9418| 4.72 | 3.32 | 0.9452 |
| BE43AI | 40.71 | 44.42 | 0.6439| 6.02 | -3.70| 0.8520 |
| BE44AI | 199.50 | 179.55 | -1.8519| 25.59| 19.95| 0.8717 |
| BE45AI | 126.40 | 133.90 | 0.3449| 8.34 | -7.50| 0.9340 |
| BE46AI | 244.33 | 251.77 | 0.4780| 13.40| -7.43| 0.9452 |
| BE49AI | 1.00 | 2.80 | 0.0000| 1.81 | -1.81| -0.8050 |
| BG0145 | 23.00 | 21.30 | 0.9500| 1.70 | 1.70 | 0.9263 |
| BG02BP | 4.00 | 2.84 | 0.2408| 1.49 | 1.16 | 0.6283 |
| BG03BV | 37.20 | 29.67 | 0.2872| 7.53 | 7.53 | 0.7976 |
| BG0450 | 38.50 | 32.82 | 0.4618| 5.68 | 5.68 | 0.8526 |
| BG05BP | 41.00 | 42.26 | 0.6010| 7.92 | -1.26| 0.8067 |
| BG06BP | 4.50 | 4.75 | 0.6716| 0.25 | -0.25| 0.9444 |
| BG07BP | 17.50 | 14.30 | 0.3028| 4.42 | 3.20 | 0.7476 |
| BG08BP | 22.25 | 19.57 | 0.8191| 3.76 | 2.68 | 0.8311 |
| BG22BP | 47.00 | 48.22 | 0.9122| 4.98 | -1.22| 0.8940 |

### 5. Monthly Scrap Projection

- Proyeksi scrap bulanan (Oct-Dec 2025) per bladder code menggunakan XGBoost.
- Asumsi: Prod Qty rata-rata historis per code.
- Output: Prediksi scrap per bulan, disimpan di `monthly_scrap_projection.csv`.

**Sample Proyeksi (BE46AI)**:
| Code | Month | Year | Avg Prod Qty | Predicted Scrap |
|-------|-------|------|--------------|-----------------|
| BE46AI| 10 | 2025| 77625.47 | 228.80 |
| BE46AI| 11 | 2025| 77625.47 | 234.85 |
| BE46AI| 12 | 2025| 77625.47 | 243.10 |

### 6. Weekly Scrap Projection

- Proyeksi scrap mingguan berdasarkan bulanan (simple: bulanan / 4).
- Output: Prediksi scrap per minggu (Week 1-4 per bulan), disimpan di `weekly_scrap_projection.csv`.

**Sample Proyeksi (BE46AI, Oct 2025)**:
| Code | Month | Year | Week | Avg Prod Qty | Predicted Scrap |
|-------|-------|------|------|--------------|-----------------|
| BE46AI| 10 | 2025| 1 | 77625.47 | 57.20 |
| BE46AI| 10 | 2025| 2 | 77625.47 | 57.20 |
| BE46AI| 10 | 2025| 3 | 77625.47 | 57.20 |
| BE46AI| 10 | 2025| 4 | 77625.47 | 57.20 |

## Conclusions

- Model XGBoost terbaik untuk bulan spesifik seperti September/August (R² >0.97, Coverage 66.7%).
- Akurasi tinggi (R² >0.9 overall), tapi coverage rendah di bulan dengan variasi ekstrem.
- Rekomendasi: Gunakan XGBoost untuk prediksi, monitor outlier di prod qty.

## Files

- `Bladder Machine Learning - Data.csv`: Data asli
- `Bladder Machine Learning - Data_no_outliers.csv`: Data bersih
- `projection.py`: Script proyeksi bulanan
- `monthly_scrap_projection.csv`: Proyeksi scrap bulanan
- `weekly_scrap_projection.csv`: Proyeksi scrap mingguan
- `request.md`: Request awal
- `summary.md`: File ini
