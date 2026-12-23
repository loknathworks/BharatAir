# Bharat AI - Model Card

- **Generated:** 2026-12-23T08:35:17+00:00
- **Selected model:** Random Forest
- **Target:** CPCB-style AQI calculated from trailing 24-hour averages of PM2.5, PM10, NO2 and SO2, and trailing 8-hour averages of CO and O3 (CO converted to mg/m³); maximum sub-index with at least 3 pollutants available.
- **Rows used:** 24,444 hourly feature rows from 12 Indian cities
- **Raw observed data range:** 2026-09-22T17:00:00 to 2026-12-23T13:00:00

## Chronological splits

- Train ends: 2026-11-28T01:00:00
- Validation ends: 2026-12-10T18:00:00
- Test ends: 2026-12-23T13:00:00
- Chronological 70/15/15 split by timestamp (no shuffling); all cities at the same timestamp stay in one split. Lags use only past values. Test set is untouched until final evaluation.

## Model comparison

| Model | Walk-forward RMSE | Validation RMSE | Validation MAE | Test RMSE | Test MAE | Test R² | Test MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence baseline | 11.22 | 9.53 | 5.73 | 8.50 | 5.39 | 0.9907 | 4.69 |
| Random Forest **(selected)** | 5.75 | 3.24 | 2.01 | 4.22 | 2.25 | 0.9977 | 1.82 |
| Gradient Boosting | 6.15 | 4.34 | 3.10 | 5.05 | 3.24 | 0.9967 | 2.69 |
| XGBoost | 5.95 | 3.97 | 2.69 | 4.63 | 2.76 | 0.9972 | 2.25 |

Walk-forward and validation metrics are one-step-ahead predictions. The test columns come from models refit on train+validation and evaluated once on the untouched final 15% of timestamps. MAPE is reported only when every actual AQI is greater than zero.

## Multi-step backtest

Recursive forecasts from daily origins over the validation+test period, compared with a persistence baseline (origin AQI held constant):

| Lead time | Model RMSE | Model MAE | Persistence RMSE | RMSE skill vs persistence | Samples |
|---:|---:|---:|---:|---:|---:|
| 24 h | 40.56 | 23.63 | 44.86 | 9.6% | 300 |
| 48 h | 57.33 | 34.11 | 63.92 | 10.3% | 288 |
| 72 h | 62.48 | 36.73 | 72.12 | 13.4% | 276 |
| 168 h | 85.23 | 49.72 | 88.54 | 3.7% | 228 |

## Top feature signals

- AQI 1h ago (68.0%)
- AQI 2h ago (21.7%)
- 6h AQI maximum (4.4%)
- AQI 3h ago (3.0%)
- AQI 24h ago (1.0%)
- 6h AQI minimum (0.5%)
- Time-of-day cycle (cos) (0.4%)
- Hour of day (0.1%)
- AQI 48h ago (0.1%)
- 6h AQI variability (0.1%)

## Limitations

- Input air-quality fields come from Open-Meteo's CAMS-based model/reanalysis service, not official CPCB monitoring stations.
- Calculated AQI follows CPCB sub-index breakpoints and averaging windows but is not an official CPCB/SPCB AQI bulletin.
- Forecasts are recursive: after the first step, predictions feed into later lags, so errors accumulate and uncertainty widens with lead time.
- Forecast weather is used as an exogenous input; an unexpected change in weather or emissions can make actual AQI differ from the forecast.
- The model is trained on the preset Indian cities. Unseen cities use the cross-city model without a city-specific intercept and are less certain.
- The 7-day outlook is lower confidence than the 24- and 48-hour forecasts and should not be treated as a regulatory or medical warning.
