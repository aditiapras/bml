# Bladder Machine Learning Project

Proyek ini menganalisis data bladder untuk memprediksi scrap quantity berdasarkan bladder code menggunakan machine learning.

## Features

- Analisis korelasi antara scrap dan production quantity per bladder code.
- Deteksi outlier menggunakan IQR.
- Model ML: Linear Regression, Random Forest, XGBoost.
- Prediksi scrap quantity.
- Proyeksi bulanan scrap (Oct-Dec 2025).
- CLI interaktif untuk prediksi, evaluasi, retrain, dan proyeksi.

## Requirements

- Python 3.12+
- Libraries: pandas, numpy, scikit-learn, xgboost, tensorflow (untuk NN, tapi tidak digunakan), matplotlib, seaborn

## Installation

1. Clone repo:

   ```
   git clone https://github.com/yourusername/bladder-ml.git
   cd bladder-ml
   ```

2. Create virtual environment:

   ```
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

Jalankan CLI:

```
python main.py
```

### Menu Options:

1. **Predict Scrap Quantity**: Input code, month, year, prod qty, pilih model → Prediksi scrap.
2. **Evaluate Models**: Tampilkan R² dan MAE di test set.
3. **Retrain Models with New Data**: Input path CSV baru, cek outlier, retrain semua model, bandingkan performa.
4. **Monthly Scrap Projection**: Generate proyeksi scrap bulanan Oct-Dec 2025.
5. **Weekly Scrap Projection**: Generate proyeksi scrap mingguan berdasarkan bulanan (simple divide by 4).
6. **Exit**.

## Data Format

CSV harus memiliki kolom:

- Month (1-12)
- Year
- Code (bladder code)
- Scrap (EA Bladder)
- Prod Qty (EA Tire)

## Files

- `analysis.py`: Script analisis korelasi.
- `model.py`: Script training model.
- `main.py`: CLI utama.
- `summary.md`: Ringkasan lengkap.
- Model files: `linear_regression_model.pkl`, dll.

## License

MIT License.
