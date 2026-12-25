# MLAI Project – Satellite Temperature Correction for Nepal

## 📌 Overview
This project uses **Machine Learning (LightGBM)** to correct satellite‑derived temperature data (NASA POWER) using ground observations from weather stations across Nepal.  
The model reduces the mean absolute error (MAE) from **10.21°C to 2.91°C** – a **71.5% improvement** – making satellite data reliable for agricultural, climate, and disaster management applications.

---

## 📊 Key Results

| Metric | Raw Satellite | Corrected (ML) | Improvement |
|--------|---------------|----------------|-------------|
| **MAE** | 10.21°C | 2.91°C | **71.5%** |
| **RMSE** | 13.91°C | 7.33°C | **47.3%** |

- **Features used**: T2M, precipitation, elevation, seasonality (month, sin/cos day‑of‑year), station ID, variable (tmax/tmin).
- **Best features**: T2M (satellite temperature), seasonal index (`sin_doy`), precipitation.

---

## 📁 Folder Structure
MLAI_PROJECT/
├── data/
│ ├── raw/ # All raw files (DHM, NOAA, Supervisor, MODIS)
│ ├── interim/ # Cleaned intermediate files (temperature, precipitation, DHM)
│ ├── processed/
│ │ ├── ground/ # Station master, ground database
│ │ ├── matched/ # Ground–satellite matched data
│ │ ├── ml_ready/ # ML‑ready feature set
│ │ └── corrected/ # ✅ FINAL CORRECTED TEMPERATURE DATASET
│
├── notebooks/ # All Jupyter notebooks (01 → 14)
│ ├── 01_project_setup.ipynb
│ ├── 02_supervisor_temperature_qc.ipynb
│ ├── 04_supervisor_precipitation_qc.ipynb
│ ├── 05_dhm_ground_qc.ipynb
│ ├── 06_noaa_ground_qc.ipynb
│ ├── 07_station_master.ipynb
│ ├── 08_ground_database.ipynb
│ ├── 10_ground_satellite_matching.ipynb
│ ├── 11_error_analysis.ipynb
│ ├── 12_ml_correction.ipynb
│ ├── 13_model_evaluation.ipynb
│ └── 14_final_correction.ipynb
│
├── figures/
│ └── model_results/ # Scatter plots, error histograms, time series
│
├── models/
│ └── temperature_correction_model.pkl # Trained LightGBM model
│
├── results/
│ └── predictions/ # Test set predictions (CSV)
│
├── reports/
│ └── project_report.md # Detailed project summary
│
├── requirements.txt # Python dependencies
├── environment.yml # Conda environment (optional)
└── README.md # This file


---

## 🚀 How to Run the Project

### 1. Clone / Unzip
Place the project folder in your working directory.

### 2. Set up the environment

```bash
conda create -n satground python=3.10 -y
conda activate satground
pip install -r requirements.txt

3. Run notebooks in order
Open notebooks/ and execute the notebooks numerically (01 → 14).
Skip 03_supervisor_humidity_qc.ipynb if not used.

4. Get the final corrected data
After running 14_final_correction.ipynb, the corrected temperature dataset will be saved at:

text
data/processed/corrected/corrected_temperature_all_stations.csv

## 🧠 Technologies Used

- **Python** (3.10) – Pandas, NumPy
- **Machine Learning** – LightGBM, Scikit‑learn
- **Visualisation** – Matplotlib, Seaborn
- **Geospatial** – PyProj, Shapely, Rasterio
- **Data** – OpenPyXL, Xarray, Rioxarray

---

## 👤 Author

Pratyush Bhattarai  
Internship Project – MLAI  
August 2025  

**Supervisor**: Yagya Raj Pandey Sir  
**Institution**: DIGNEP group.pvt.Ltd

---

## 📜 License

This project is for academic submission purposes. Please contact the author for permissions.