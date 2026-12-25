# Project Report: Machine Learning Correction of Satellite Temperature Data

## 1. Project Objective
To correct satellite‑derived temperature estimates (NASA POWER) using ground observations from Nepal, with the goal of improving accuracy for agricultural and climate applications.

## 2. Data Sources

| Source | Type | Period | Stations |
|--------|------|--------|----------|
| Supervisor TMP/PCP | Tmax, Tmin, Precip | 1980–2020 | 18 temperature, ~80 precipitation |
| DHM (Flow/Gauge) | River flow, gauge height | 1964–2019 | 3 flow, 2 gauge |
| NOAA | Tmax, Tmin, Precip | 2025 | 1 station |
| NASA POWER | T2M, Precip (reanalysis) | 1981–2020 | Global grid |

## 3. Methodology

### 3.1 Data Processing
- Cleaned and merged ground data from all sources.
- Removed duplicates and handled missing values.

### 3.2 Satellite Matching
- Matched ground observations with NASA POWER T2M on **Date** and **rounded coordinates** (2 decimal places).

### 3.3 Feature Engineering
- **Temporal**: month, day of year (sin/cos for seasonality).
- **Spatial**: elevation (from station metadata).
- **Categorical**: station_id (for local biases), variable (tmax/tmin).

### 3.4 Machine Learning
- **Model**: LightGBM (Gradient Boosting).
- **Target**: Error = Satellite T2M – Ground Temperature.
- **Categorical support**: station_id, variable (tmax/tmin).

## 4. Results

| Metric | Raw Satellite | Corrected | Improvement |
|--------|---------------|-----------|-------------|
| MAE | 10.21°C | 2.91°C | **71.5%** |
| RMSE | 13.91°C | 7.33°C | **47.3%** |

### 4.1 Feature Importance
| Feature | Importance |
|---------|------------|
| T2M (satellite temperature) | 4760 |
| sin_doy (seasonality) | 3351 |
| PRECTOTCORR (precipitation) | 2555 |
| variable (tmax/tmin) | 1121 |
| elevation | 974 |

## 5. Deliverables
- [x] Corrected temperature dataset (all stations, 1980–2020)
- [x] Trained LightGBM model (PKL)
- [x] All Jupyter notebooks (processing → ML → visualisation)
- [x] Visualisations (scatter, histogram, time series)
- [x] Summary report

## 6. Conclusion
Machine learning significantly improves satellite temperature estimates, reducing MAE from 10.21°C to 2.91°C. The model captures seasonal patterns and local station biases, making corrected data reliable for applications in Nepal.

## 7. Future Work
- Apply correction to MODIS or other satellite products.
- Extend to precipitation, humidity, and wind.
- Deploy as a web service for real‑time correction.

---
**Author**: Pratyush Bhattarai 
**Date**: August 2025  
**Supervisor**: Yagya Raj Panday