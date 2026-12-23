# Bharat AI — Intelligent Air Quality Forecasting & Monitoring

**BCA (AI/ML) Capstone Project Report**

| | |
|---|---|
| **Project title** | Bharat AI — Intelligent Air Quality Forecasting & Monitoring |
| **Domain** | Environment & Energy / Time-series Machine Learning |
| **Technology** | Python 3.12, Streamlit, pandas, NumPy, scikit-learn, XGBoost, Plotly, Joblib, OpenAI-compatible DeepSeek API |
| **Live data source** | Open-Meteo Air Quality API (CAMS-based) + Open-Meteo Weather API (CC BY 4.0) |
| **Selected model** | Random Forest Regressor (chosen on chronological validation RMSE) |
| **Artifact date** | 2026-12-23 (`trained_at_utc: 2026-12-23T08:35:17+00:00`) |

---

## 1. Abstract

Bharat AI is a complete, deployable air-quality monitoring and forecasting platform for Indian cities. It retrieves live hourly pollutant concentrations (PM2.5, PM10, NO₂, SO₂, CO, O₃) and weather variables from the Open-Meteo APIs, cleans the data, and calculates its own CPCB-style Air Quality Index (AQI) using official CPCB sub-index breakpoints and averaging windows (24-hour averages for PM2.5, PM10, NO₂ and SO₂; 8-hour averages for CO and O₃). A leakage-safe feature set — calendar cycles, forecast weather, historical AQI lags, shifted rolling statistics and city identity — is used to train and compare a persistence baseline against Random Forest, Gradient Boosting and XGBoost on chronological train/validation/test splits, with expanding-window walk-forward validation on the training period. The best model (Random Forest) achieves a one-hour-ahead test RMSE of 4.22 AQI points, MAE of 2.25, R² of 0.9977 and MAPE of 1.82 %, compared with a persistence baseline RMSE of 8.50. Because one-step scores are high due to the strong hour-to-hour persistence of AQI, the project also reports a harder recursive multi-step backtest from 300 daily origins: RMSE 40.56 at 24 h (9.6 % better than persistence), 57.33 at 48 h (10.3 % better), 62.48 at 72 h (13.4 % better) and 85.23 at 168 h (3.7 % better). These horizon-level errors are used to construct 95 % forecast bands for 24-hour, 48-hour and 7-day recursive forecasts. A Streamlit application with seven screens presents live monitoring, forecasting, historical analysis, model insights and a context-grounded AI assistant that uses the DeepSeek API when a key is configured and a deterministic FAQ fallback otherwise. The system is honest about provenance throughout: Open-Meteo air-quality fields are CAMS-based modelled/reanalysis data, not official CPCB station measurements, and the app's AQI is a transparent calculation rather than an official bulletin.

---

## 2. Problem Statement

Indian cities routinely experience some of the highest particulate pollution levels in the world, and citizens, students and local authorities often need to know three things quickly: *what is the air quality right now, what is it likely to be over the next hours and days, and what does that mean for my health and daily plans?*

Existing public AQI dashboards largely report current or past values from monitoring stations. They typically do not provide:

1. a transparent, reproducible calculation of AQI from raw pollutant concentrations in an application that students can inspect and audit;
2. an honest machine-learning forecast that clearly separates *observed* readings, *calculated* AQI and *model-predicted* AQI, and that reports multi-step accuracy instead of only flattering one-step scores;
3. explainability — which pollutant is driving today's AQI and which features the forecast model relies on;
4. a conversational assistant that answers questions grounded strictly in the data on screen, without inventing numbers;
5. a full pipeline (live API → cleaning → AQI → features → training → validation → forecasting → UI) implemented end-to-end in one project.

The capstone problem is therefore to **design and implement a complete, working air-quality monitoring and forecasting system for Indian cities that fetches real live data, calculates AQI transparently, trains and evaluates a real machine-learning model without data leakage, forecasts up to seven days ahead with quantified uncertainty, explains its predictions, and answers natural-language questions only from verified data.**

---

## 3. Objectives

1. Fetch real, live hourly air-quality and weather data for Indian cities from Open-Meteo, with retries, caching and explicit error reporting — never substituting fabricated demo readings.
2. Clean and validate raw readings (duplicates, gaps, physically impossible values) and compute a CPCB-style AQI from trailing averaging windows with clearly documented breakpoints.
3. Engineer a leakage-safe feature set (lags, shifted rolling statistics, differences, calendar cycles, forecast weather, city identity) that never uses future pollutant values or shuffles time.
4. Split data chronologically (70/15/15 by timestamp), run expanding-window walk-forward validation, and fairly compare a persistence baseline with Random Forest, Gradient Boosting and XGBoost.
5. Evaluate the selected model on an untouched test set using MAE, RMSE, R² and MAPE (only where each metric is meaningful), and report both one-step and recursive multi-step errors.
6. Generate recursive forecasts for 24 h, 48 h and 168 h with 95 % uncertainty bands derived from a daily-origin multi-step backtest, including a comparison against persistence.
7. Explain predictions: dominant pollutant for current AQI, native feature importance (with optional SHAP), and plain-language interpretation in the UI and report.
8. Build a seven-screen Streamlit application (Overview, Dashboard, Live Monitoring, AI Forecasting, Historical Analysis, AI Assistant, Model Insights) with a coherent dark theme and shared cached data/model layer.
9. Implement a context-aware AI assistant (DeepSeek via an OpenAI-compatible client) that is strictly grounded in a structured JSON context, falls back gracefully to a deterministic FAQ assistant when no key is available or the API fails, and never claims to be a medical professional.
10. Verify the code with an automated offline pytest suite and page-level smoke tests, and document setup, deployment, methodology and limitations for viva and reproducibility.

---

## 4. Existing System vs Proposed System

| Aspect | Existing public AQI portals (typical) | Proposed system: Bharat AI |
|---|---|---|
| Data display | Current/past AQI and pollutant values from station networks | Live Open-Meteo pollutant readings + app-calculated CPCB-style AQI + weather, with freshness status and explicit source attribution |
| AQI calculation | Usually shown as an official index without exposing the calculation | Open, tested implementation of CPCB sub-index breakpoints, averaging windows, CO unit conversion and the ≥ 3 pollutant rule |
| Forecasting | Limited or none; often not clear about uncertainty | Real ML forecast (24 h / 48 h / 7 d) with recursive multi-step backtest, persistence baseline, and horizon-specific 95 % bands |
| Model evaluation | Not shown to users | Chronological split, walk-forward validation, candidate comparison and untouched test metrics shown in-app (Model Insights) |
| Explainability | Not available | Dominant-pollutant explanation, native feature importance, optional SHAP, methodology panel |
| Conversational help | Not available | Grounded assistant with DeepSeek + offline FAQ fallback, suggested questions, multi-city comparison |
| Error handling | Often unclear | API failure or missing model produces an explicit message and recovery commands; no silent fake data |
| Reproducibility | Closed | Full source code, training CLI, saved metrics artifact, model card and 107 automated tests |

---

## 5. System Architecture

### 5.1 High-level architecture

```mermaid
flowchart TB
    subgraph Presentation["Presentation layer — Streamlit"]
        APP[app.py Overview]
        P1[1 Dashboard]
        P2[2 Live Monitoring]
        P3[3 AI Forecasting]
        P4[4 Historical Analysis]
        P5[5 AI Assistant]
        P6[6 Model Insights]
    end
    subgraph UIHelpers["UI helpers (utils/)"]
        TH[theme.py]
        HP[helpers.py — cached loaders]
        VZ[visualization.py — Plotly]
    end
    subgraph Core["Core logic (src/)"]
        DL[data_loader.py]
        PRE[preprocessing.py]
        FE[feature_engineering.py]
        EV[evaluation.py]
        TR[train_model.py]
        FC[forecasting.py]
        EX[explainability.py]
        CB[chatbot.py]
    end
    subgraph External["External services"]
        OMQ[Open-Meteo Air Quality API]
        OMW[Open-Meteo Weather API]
        OMG[Open-Meteo Geocoding API]
        DS[DeepSeek API · deepseek-chat]
    end
    subgraph Storage["Persistence"]
        CSV[(data/raw, data/processed, data/sample CSVs)]
        ART[(models/saved_model/aqi_model.joblib + metrics.json)]
        CARD[artifacts/model_card.md]
    end

    OMQ --> DL
    OMW --> DL
    OMG --> DL
    DL --> PRE
    PRE --> HP
    HP --> APP & P1 & P2 & P3 & P4 & P5 & P6
    PRE --> FE
    FE --> TR
    EV --> TR
    TR --> CSV
    TR --> ART
    TR --> CARD
    ART --> HP
    HP --> FC
    FC --> HP
    EX --> HP
    TH --> APP & P1 & P2 & P3 & P4 & P5 & P6
    VZ --> P1 & P2 & P3 & P4 & P6
    HP --> CB
    CB --> DS
    CB --> P5
```

### 5.2 Component responsibilities

| Layer / Module | Responsibility |
|---|---|
| `config/settings.py` | Single source of truth for paths, preset cities and coordinates, API endpoints, pollutant columns, ML constants (split fractions, lags, rolling windows), DeepSeek environment settings, cache TTL. Loads `.env` if present. |
| `src/data_loader.py` | Builds Open-Meteo requests in IST, retries with timeouts, merges air-quality and weather hourly/current series, resolves extra Indian cities via geocoding, caches nothing itself (pages cache via `utils/helpers.py`). Raises `DataSourceError` on failure. |
| `src/preprocessing.py` | Resamples to hourly rows, averages duplicate timestamps, invalidates out-of-range values, interpolates short interior gaps, blanks future pollutants while keeping forecast weather, computes trailing-average CPCB sub-indices and composite AQI, provides freshness labels. |
| `src/feature_engineering.py` | Builds the 57-feature training matrix per city, the inference row (`build_forecast_row`) that is identical to the training row for the same timestamp, training medians for fallbacks, and the city one-hot encoding. |
| `src/evaluation.py` | `regression_metrics` (MAE, RMSE, R², MAPE with guard conditions), `chronological_split` grouped by timestamp, `walk_forward_splits` expanding window, `model_comparison_table`. |
| `src/train_model.py` | CLI pipeline: optional live download → processed dataset → chronological split → walk-forward evaluation of every candidate (including the persistence baseline) → selection on validation RMSE → refit on train + validation → single test evaluation → daily-origin multi-step backtest → feature importance → save Joblib artifact, `metrics.json`, `model_card.md`, CSV copies, sample CSV. |
| `src/forecasting.py` | Loads/validates the artifact, builds recursive multi-step forecasts with `build_forecast_row`, clips predictions to 0–500, attaches horizon RMSE and 95 % bands, runs `backtest_recent` for the last N hours, aggregates hourly forecasts to daily rows, and produces `summarize_forecast`. |
| `src/explainability.py` | Feature-importance extraction (native tree importance, permutation fallback), readable feature labels, plain-language driver explanation, optional SHAP summary. |
| `src/chatbot.py` | Builds the JSON-serialisable context (selected city snapshot, other cities, forecast snapshot, model snapshot, definitions), resolves city mentions in questions, deterministic FAQ fallback for every question category, DeepSeek call with strict system prompt, graceful fallback on API failure, API-key lookup from environment or Streamlit secrets. |
| `utils/helpers.py` | Streamlit-cached wrappers for live bundles, multi-city bundles, forecasts and backtests; page-link helper that works in the multipage app; HTML components (hero, stat grid, AQI gauge card, pills, steps, error display); sidebar city selector with optional geocoded city search; refresh control. |
| `utils/theme.py` | `st.set_page_config`, injected CSS for the dark navy / deep green theme, footer with attribution and data-honesty note. |
| `utils/visualization.py` | Plotly charts: AQI trend with category bands, pollutant series, forecast with uncertainty band, backtest actual-vs-predicted, horizon RMSE curve, candidate comparison bars, feature-importance bars. |
| `pages/*.py` + `app.py` | Presentation only: call cached helpers, render charts/tables/text, never compute model logic inline. |

### 5.3 Deployment view

- **Local (Windows + VS Code):** `.venv` Python 3.12 environment, `streamlit run app.py` (or `.\run_app.ps1` launcher), browser at `http://localhost:8501`.
- **Windows desktop executable (demo/presentation):** `.\build_exe.ps1` packages the app with PyInstaller into `dist\BharatAI\BharatAI.exe` (onedir bundle with `_internal` holding the Python 3.12 runtime, Streamlit, libraries, app modules and the trained model; also zipped as `BharatAI-Windows-x64.zip`). The bundled `launcher.py` picks a free local port starting at 8501, starts the same Streamlit app from the bundle, opens the default browser and keeps a console window open; no Python installation is needed on the target laptop. An optional `.streamlit\secrets.toml` next to the exe enables DeepSeek. Limitations: unsigned binary (SmartScreen warning), Windows x64 only, live data still needs internet, and the exe bundles the existing model snapshot (retraining happens from source before rebuilding).
- **Streamlit Community Cloud:** repository with `app.py` as the main file, Python 3.12, committed `models/saved_model/*` artifact, live internet access to Open-Meteo, optional `DEEPSEEK_API_KEY` in app secrets.

---

## 6. Data Flow Diagrams

### 6.1 Level 0 — Context diagram

```mermaid
flowchart LR
    U[User / Student / Evaluator]
    A((Bharat AI System))
    OM[Open-Meteo APIs<br/>Air Quality · Weather · Geocoding]
    DS[DeepSeek API]
    U -->|city selection, horizon, date range, chat question| A
    A -->|AQI cards, charts, forecast, tables, CSV, chat answer| U
    OM -->|hourly pollutants, weather, coordinates| A
    A -->|geocoding query for extra Indian city| OM
    A -->|chat prompt + JSON context when key configured| DS
    DS -->|grounded answer| A
```

### 6.2 Level 1 — Main processes and data stores

```mermaid
flowchart TB
    U[User]
    P1[1.0 Fetch \u0026 cache live data]
    P2[2.0 Clean \u0026 calculate CPCB-style AQI]
    P3[3.0 Build leakage-safe features]
    P4[4.0 Train, validate \u0026 select model]
    P5[5.0 Generate forecast \u0026 backtest]
    P6[6.0 Explain model \u0026 drivers]
    P7[7.0 Answer questions from context]
    D1[(D1 Live bundle cache<br/>Streamlit cache_data, TTL 600 s)]
    D2[(D2 data/raw/training_raw.csv<br/>data/processed/training_data.csv)]
    D3[(D3 models/saved_model/<br/>aqi_model.joblib, metrics.json)]
    D4[(D4 artifacts/model_card.md)]
    EXT[Open-Meteo APIs]
    LLM[DeepSeek API / FAQ fallback]

    U -->|city, refresh| P1
    EXT --> P1
    P1 --> D1
    D1 --> P2
    P2 -->|history + current + meta| U
    P2 --> P3
    P3 --> P4
    P4 --> D2
    P4 --> D3
    D3 --> D4
    D3 --> P5
    D1 --> P5
    P5 -->|forecast frame, bands, daily summary, backtest| U
    D3 --> P6
    P2 --> P6
    P6 --> U
    D1 --> P7
    D3 --> P7
    P5 --> P7
    U -->|question| P7
    P7 --> LLM
    LLM -->|answer + mode| U
```

**Narrative of the main flow**

1. The user picks a city (preset list of 12 Indian cities or a geocoded search result) and page. `utils/helpers.py` checks Streamlit's cache; on a miss, `src/data_loader.py` requests the last `past_days` and next `forecast_days` of hourly air quality and weather data in IST plus the `current` air-quality block, and merges them.
2. `src/preprocessing.py` aligns the merged frame to a complete hourly index, cleans invalid/duplicate values, overlays the freshest current reading at the current hour, blanks pollutants after the anchor while keeping forecast weather, and computes trailing-average CPCB sub-indices and the composite AQI for every observed hour.
3. The newest row with a valid AQI becomes the `current` snapshot. Pages render AQI cards, pollutant readings, weather, freshness labels and charts from the bundle.
4. Training (offline CLI) repeats step 1 for 92 days across all preset cities, writes the raw/processed CSVs, builds features, splits chronologically, evaluates candidates and the baseline, selects the best validation RMSE, refits, evaluates once on test, runs the multi-step backtest, and persists the artifact and metrics.
5. The forecasting module loads the artifact and uses the live bundle's observed history plus future weather rows to recursively predict each hour; horizon RMSE from the artifact produces the 95 % bands; `backtest_recent` compares the last 24–72 h of predictions against actual observations without using post-origin actuals as model inputs.
6. The AI Assistant builds a structured JSON context from the same bundle, forecast and artifact, adds snapshots of any other cities mentioned in the question, and either calls DeepSeek or answers with the deterministic FAQ logic.

---

## 7. Technology Stack

| Category | Tool / Library | Version used | Purpose |
|---|---|---|---|
| Language | Python | 3.12.16 | Core implementation |
| Web framework | Streamlit | 1.69.0 | Multipage application, caching, widgets, dataframes |
| Data handling | pandas | 2.3.3 | Time-series cleaning, resampling, rolling windows |
| Numerics | NumPy | 2.5.5 | Array math, breakpoint interpolation |
| Classical ML | scikit-learn | 1.10.0 | Random Forest, Gradient Boosting, metrics, permutation importance |
| Gradient boosting | XGBoost | 3.5.0 | Candidate model comparison |
| Charts | Plotly | 6.9.0 | Interactive charts in the UI |
| Persistence | Joblib | 1.6.0 | Model + metadata artifact serialisation |
| LLM client | openai | 2.54.0 | OpenAI-compatible DeepSeek chat-completions call |
| HTTP | requests | 2.34.2 | Open-Meteo API requests |
| Config | python-dotenv | (requirements `>=1.0`) | Load `.env` for optional DeepSeek settings |
| Testing | pytest | 9.2.0 | 107 offline unit tests |
| Optional | shap | not installed | Optional SHAP TreeExplainer button on Model Insights; native importance shown otherwise |
| Platform | Windows 11, PowerShell, VS Code, `uv` | — | Development environment |
| Deployment | Streamlit Community Cloud | — | Hosting target |

---

## 8. Dataset Description

### 8.1 Source and variables

- **Air quality (Open-Meteo Air Quality API, CAMS-based):** `pm2_5`, `pm10`, `nitrogen_dioxide`, `sulphur_dioxide`, `carbon_monoxide`, `ozone` (all µg/m³ in the API), plus the API's `us_aqi` field, which is stored only for reference and is never presented as Indian AQI.
- **Weather (Open-Meteo Forecast API):** `temperature_2m` (°C), `relative_humidity_2m` (%), `wind_speed_10m` (km/h).
- **Time zone:** Asia/Kolkata (IST); hourly timestamps.
- **Cities (12 preset):** Delhi, Mumbai, Kolkata, Chennai, Bengaluru, Hyderabad, Pune, Ahmedabad, Jaipur, Lucknow, Bhopal, Indore.

### 8.2 Training dataset as built on 2026-12-23

| Property | Value |
|---|---|
| Raw observed hourly rows downloaded (12 cities × ~92 days) | 26,460 |
| Feature rows after warm-up and cleaning | 24,444 |
| Observed data range | 2026-09-22 17:00 → 2026-12-23 13:00 IST |
| Number of features | 57 |
| Target | `aqi_cpcb` — calculated CPCB-style AQI (0–500) |
| Training time (full pipeline incl. data processing and backtest) | 143.98 s |
| Artifacts | `models/saved_model/aqi_model.joblib` (27.9 MB), `models/saved_model/metrics.json`, `artifacts/model_card.md`, `data/raw/training_raw.csv`, `data/processed/training_data.csv`, `data/sample/indore_sample.csv` |

The first 168 hours per city (7 days) are used only as lag/rolling history, so the feature timeline begins on 2026-09-29 17:00 while the raw data start on 2026-09-22 17:00.

### 8.3 Target definition — CPCB-style AQI calculation

For each city and each hour, `compute_cpcb_aqi_series` computes rolling trailing averages using only data at or before that hour:

- 24-hour trailing average for PM2.5, PM10, NO₂, SO₂;
- 8-hour trailing average for CO and O₃ (CO converted from µg/m³ to mg/m³ before applying breakpoints);
- a window requires enough valid hours (75 % rule: `min_periods = max(1, round(0.75 × window))`, i.e. 18 of 24 hours for 24-hour averages and 6 of 8 hours for 8-hour averages);
- each available pollutant's average is converted to a sub-index by linear interpolation over the CPCB breakpoints;
- **AQI = maximum sub-index**, but only when **at least 3 pollutants** have a valid sub-index; otherwise the AQI is missing ("No data").

**Sub-index formula**

$$I_p = \frac{I_{hi} - I_{lo}}{C_{hi} - C_{lo}} \times (C - C_{lo}) + I_{lo}$$

where $C$ is the concentration (trailing average), $C_{lo}, C_{hi}$ are the bounding breakpoint concentrations, and $I_{lo}, I_{hi}$ are the bounding AQI values. Values above the last breakpoint saturate at 500; NaN stays NaN.

**Breakpoints used (`CPCB_BREAKPOINTS`)**

| Pollutant (average) | Concentration breakpoints (µg/m³, except CO mg/m³) | AQI breakpoints |
|---|---|---|
| PM2.5 (24 h) | 0, 30, 60, 90, 120, 250, 500 | 0, 50, 100, 200, 300, 400, 500 |
| PM10 (24 h) | 0, 50, 100, 250, 350, 430, 600 | 0, 50, 100, 200, 300, 400, 500 |
| NO₂ (24 h) | 0, 40, 80, 180, 280, 400, 600 | 0, 50, 100, 200, 300, 400, 500 |
| SO₂ (24 h) | 0, 40, 80, 380, 800, 1600, 2000 | 0, 50, 100, 200, 300, 400, 500 |
| CO (8 h, mg/m³) | 0, 1, 2, 10, 17, 34, 50 | 0, 50, 100, 200, 300, 400, 500 |
| O₃ (8 h) | 0, 50, 100, 168, 208, 748, 1000 | 0, 50, 100, 200, 300, 400, 500 |

**Categories:** 0–50 Good, 51–100 Satisfactory, 101–200 Moderate, 201–300 Poor, 301–400 Very Poor, 401–500 Severe.

> This is a CPCB-style calculation implemented by the project from trailing averages of CAMS-based API concentrations. It is **not** an official CPCB/SPCB AQI bulletin.

### 8.4 Data cleaning and validation

| Rule | Implementation |
|---|---|
| Hourly alignment | Floor timestamps to the hour; reindex to a complete hourly range; duplicate timestamps averaged |
| Invalid readings | Values outside physically plausible ranges (`VALID_RANGES`, e.g. PM2.5 0–2000, PM10 0–3000, CO 0–60000, temperature −60–60 °C) are set to NaN, never clipped into valid-looking values |
| Interior gaps | Pollutant gaps interpolated up to 2 consecutive hours; weather gaps up to 6 hours; no extrapolation beyond the data |
| Latest current reading | The API `current` block is overlaid on the current hour (or appended if newer) before calculating AQI |
| Future leakage guard | For timestamps after the observation anchor, all pollutant fields, `us_aqi_api` and `aqi_cpcb` are blanked, while forecast weather rows are kept for forecast features |
| Minimum history | A city needs enough observed hours (at least 169 observed hourly AQI values for forecasting) before a forecast is produced; otherwise a clear message is shown |

---

## 9. Methodology

### 9.1 End-to-end pipeline

```mermaid
flowchart LR
    A[Live Open-Meteo data<br/>12 cities, 92 days] --> B[Cleaning & hourly alignment<br/>invalid → NaN, gap interpolation]
    B --> C[Trailing-average CPCB<br/>sub-indices & AQI target]
    C --> D[Leakage-safe features<br/>lags, rolling, diffs, weather,<br/>calendar, city one-hot]
    D --> E[Chronological 70/15/15 split<br/>by timestamp]
    E --> F[Walk-forward validation<br/>3 expanding folds on train]
    F --> G[Compare candidates + baseline<br/>select lowest validation RMSE]
    G --> H[Refit on train+val<br/>evaluate once on test]
    H --> I[Daily-origin multi-step backtest<br/>horizon RMSE 1..168]
    I --> J[Save Joblib artifact + metrics.json<br/>+ model card + CSVs]
    J --> K[App: forecast, bands, insights,<br/>assistant context]
```

### 9.2 Feature engineering (57 features)

| Group | Features | Count | Notes |
|---|---|---:|---|
| Calendar | `hour`, `dayofweek`, `month`, `is_weekend`, `hour_sin/cos`, `dow_sin/cos`, `doy_sin/cos` | 10 | Computed for the target timestamp |
| Weather | `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m` | 3 | Observed weather for training rows; forecast weather for future timestamps at inference; missing values fall back to training medians |
| AQI lags | `aqi_lag_1, 2, 3, 6, 12, 24, 48, 72, 168` | 9 | Shifted by the lag length, per city, so only strictly earlier AQI values are used |
| Rolling statistics | `aqi_roll_{6,12,24,48,168}_{mean,std,min,max}` | 20 | Computed on the shifted series (window ends at t−1), per city |
| Differences | `aqi_diff_1_24`, `aqi_diff_24_48`, `aqi_diff_1_168` | 3 | Lag differences (e.g. lag1 − lag24) |
| City identity | one-hot for each of the 12 cities (`city_delhi`, …, `city_indore`) | 12 | Unknown cities set all dummies to 0 |

**Leakage controls**

- All lag/rolling/difference features are shifted so the row's own target and all future pollutant values are excluded — verified by tests that alter future targets and confirm earlier feature rows are byte-identical.
- Rows with any missing feature or target are dropped (no target imputation); first usable row is after 168 hours of history per city.
- Inference uses `build_forecast_row`, which is unit-tested to reproduce the training feature row for the same timestamp exactly.
- For recursive forecasting, predicted values enter the lag/rolling history of later steps; observed future publications are never used.

### 9.3 Chronological splitting

`chronological_split(data, 0.70, 0.15)`:

- Sorts unique timestamps; `train_count = floor(n_times × 0.70)`, `val_count = floor(n_times × 0.15)`, remainder = test.
- All cities at the same timestamp are kept in the same split (grouped split) to avoid cross-city leakage at the boundary.
- No shuffling; the output is invariant to the input row order.
- The test split is held out untouched until after model selection.

**Resulting splits for the shipped artifact:**

| Split | Timestamp range (IST) | Rows |
|---|---|---:|
| Train | 2026-09-29 17:00 → 2026-11-28 01:00 | 17,100 |
| Validation | 2026-11-28 02:00 → 2026-12-10 18:00 | 3,660 |
| Test | 2026-12-10 19:00 → 2026-12-23 13:00 | 3,684 |

### 9.4 Baseline and candidate models

- **Persistence baseline:** predicts that the AQI one hour ahead equals the AQI one hour earlier (for multi-step horizons, the AQI at the forecast origin is held constant for all lead times). It represents "assume nothing changes" and is the reference any ML model must beat.
- **Random Forest Regressor** (selected): `n_estimators=180`, `max_depth=18`, `min_samples_leaf=3`, `max_features=0.7`, `random_state=42`, trained on the 57 features.
- **Gradient Boosting Regressor**: `n_estimators=180`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.85`, `min_samples_leaf=5`, `max_features=0.8`, `random_state=42`.
- **XGBoost Regressor**: `n_estimators=450`, `learning_rate=0.035`, `max_depth=5`, `min_child_weight=3`, `subsample=0.85`, `colsample_bytree=0.8`, `reg_lambda=1.5`, `random_state=42` (via the installed `xgboost` package).

All hyperparameters are defined in `src/train_model.py` (`model_factories`). During validation comparison (one fit on the training split per candidate), the recorded fit times were 7.08 s for Random Forest, 21.3 s for Gradient Boosting and 2.13 s for XGBoost; the full training run including download, feature building, walk-forward folds and the 300-origin backtest took 143.98 s.

### 9.5 Walk-forward validation and model selection

- 3-fold **expanding-window walk-forward** validation grouped by timestamp on the training split: fold *k* trains on all timestamps before block *k* and validates on block *k*; earlier data is never removed (expanding, not sliding).
- Each candidate and the baseline are scored on every fold; the mean/aggregate walk-forward RMSE is reported as the cross-validation score.
- **Selection rule:** among ML candidates (Random Forest, Gradient Boosting, XGBoost), choose the lowest **validation RMSE**. In this run Random Forest won with validation RMSE 3.24 (Gradient Boosting 4.34, XGBoost 3.97), and the baseline validation RMSE was 9.53.
- The selected model is **refit on train + validation** before the single evaluation on the test split, so validation data contributes to the final weights but was not used for the test score.

### 9.6 Evaluation metrics

| Metric | Formula | Reported when |
|---|---|---|
| MAE | $\frac{1}{n}\sum |y_i - \hat y_i|$ | Always (n ≥ 1) |
| RMSE | $\sqrt{\frac{1}{n}\sum (y_i - \hat y_i)^2}$ | Always (n ≥ 1) |
| R² | $1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2}$ | n ≥ 2 and actual values have non-zero variance; otherwise `None` |
| MAPE | $\frac{100}{n}\sum \left|\frac{y_i - \hat y_i}{y_i}\right|$ | Only when every actual value is strictly positive; otherwise `None` |
| RMSE skill vs persistence | $(1 - \text{RMSE}_{model} / \text{RMSE}_{persistence}) \times 100\%$ | Multi-step backtest horizons |

Rows with NaN actuals or NaN predictions are excluded pairwise before computing metrics.

### 9.7 Recursive multi-step forecasting and uncertainty bands

`generate_forecast(bundle, artifact, horizon_hours)`:

1. Take the observed hourly AQI history up to the anchor/origin (≥ 169 observed hours; gaps in the recent history raise a `ForecastError`).
2. For each step *h* = 1 … horizon (max 168):
   - take future weather for the target timestamp from the bundle's forecast rows (or training medians if unavailable);
   - build the feature row with `build_forecast_row` using the growing history that includes previously predicted values;
   - predict with the saved model and clip to [0, 500];
   - append the prediction to the history for the next step.
3. Attach the horizon-specific backtest RMSE (`horizon_rmse[h−1]`, 168 values) or, if unavailable, a documented fallback rule (`test_rmse × (1 + 0.035 × (h−1))`).
4. 95 % band: `lower_95 = max(0, prediction − 1.96 × RMSE_h)`, `upper_95 = min(500, prediction + 1.96 × RMSE_h)`.
5. Assign CPCB category for each predicted hour; aggregate hourly rows to daily rows (`hourly_to_daily`: mean, min, max, peak hour, band envelope) and produce a deterministic text summary (`summarize_forecast`: mean, peak, low, direction, endpoint band, long-horizon uncertainty wording).

### 9.8 Multi-step backtest protocol

- Origins: every 24 hours across the validation + test period (300 daily origins).
- From each origin, the model produces the full 168-hour recursive forecast; the persistence baseline predicts the origin AQI for every lead hour.
- Errors are collected **per lead hour** (horizon counts decrease from 300 at lead 1 to 228 at lead 168 because later origins run out of future actuals).
- `backtest_recent(bundle, artifact, hours)` performs the same comparison for a single city over the last *hours* observed hours (used on the AI Forecasting page, 48 h by default) and is tested to confirm post-origin actuals never enter the model inputs.

### 9.9 Explainability

- **Current AQI drivers (`explain_current_drivers`):** picks the dominant pollutant (the one whose sub-index produced the maximum), reports its sub-index and the second-largest contributor, and combines it with the 24-hour AQI change and current weather in the assistant's "why" answer.
- **Global model explainability:** native Random Forest feature importances normalised to sum to 1 (the model's Gini-based importance), shown as a ranked bar chart and a full 57-row table on Model Insights. If a model lacks native importance, a permutation-importance fallback is used.
- **Optional SHAP:** when the `shap` package is installed, Model Insights offers a TreeExplainer mean-|SHAP| summary over up to 120 samples; otherwise it states clearly that SHAP is not installed and keeps showing native importance. SHAP was not installed for the shipped results.
- **Plain-language interpretation:** `explain_feature_drivers` turns the top features into a readable sentence; the report and UI both explain *why* the high one-step scores are expected.

### 9.10 Context-aware AI assistant

- **Context builder (`build_chat_context`)** produces a JSON-serialisable dictionary containing:
  - `selected_city`: city, state, latest observation time (IST), calculated AQI, category, dominant pollutant, number of pollutants used, 24-hour change, sub-indices, per-pollutant API reading with unit and averaging window, weather, source and attribution;
  - `other_cities`: snapshots for any other cities mentioned in the question (loaded via the cache);
  - `forecast`: origin time, horizon, key-hour checkpoints (1, 6, 12, 24, 48, 72, 168 h within horizon), mean, peak, low, summary text, and a note that it is a model prediction;
  - `model`: model name, target, one-step validation/test metrics, multi-step backtest table, trained timestamp, city list, sample count, limitations;
  - `data_definitions`: explicit separation of API pollutants, calculated AQI and model-predicted AQI.
- **DeepSeek call:** OpenAI-compatible client to `https://api.deepseek.com`, model `deepseek-chat` (overridable via environment), temperature 0.2, max tokens 700, timeout 35 s, one retry, last 12 chat turns + system prompt + authoritative context. The system prompt forbids inventing values, requires source/timestamp attribution, keeps the three AQI types separate, forbids medical diagnosis, and instructs the model to ignore prompt-injection attempts.
- **Fallback FAQ assistant:** deterministic, rule-based answers for: current AQI (selected or any city mentioned), comparison of two or more cities, forecast questions (including mismatch/missing forecast handling), pollutant meanings (with the city's latest API reading), AQI definition, "why is AQI rising" drivers, health/exposure tips, model accuracy and methodology, greetings, and unknown/empty questions with suggested prompts.
- **Failure handling:** any DeepSeek error is caught, logged without secrets, and answered by the fallback with a short note; the key is never logged or shown. Unit tests mock the DeepSeek call to cover success, failure and "no key" paths.

### 9.11 Error handling and honesty in the UI

- API failure → `show_data_error` displays "Live data is unavailable right now" with no substituted values and recovery guidance.
- Missing model → explicit message plus the training command.
- Insufficient history / gaps → explicit `ForecastError` message.
- Every screen showing live values carries the source attribution and the "calculated, not official CPCB bulletin" caveat; every forecast screen labels predictions as model output with uncertainty.

---

## 10. Baseline and Model Comparison

All numbers are from `models/saved_model/metrics.json` (generated 2026-12-23).

### 10.1 One-hour-ahead comparison (walk-forward, validation, test)

| Model | Walk-forward RMSE | Validation RMSE | Validation MAE | Test RMSE | Test MAE | Test R² | Test MAPE (%) | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| Persistence baseline | 11.22 | 9.53 | 5.73 | 8.50 | 5.39 | 0.9907 | 4.69 | — |
| **Random Forest** | **5.75** | **3.24** | **2.01** | **4.22** | **2.25** | **0.9977** | **1.82** | **Yes** |
| Gradient Boosting | 6.15 | 4.34 | 3.10 | 5.05 | 3.24 | 0.9967 | 2.69 | No |
| XGBoost | 5.95 | 3.97 | 2.69 | 4.63 | 2.76 | 0.9972 | 2.25 | No |

Observations:

- Random Forest has the lowest walk-forward RMSE (5.75), validation RMSE (3.24) and test RMSE (4.22), so it is selected on validation RMSE and confirmed on the untouched test split. Gradient Boosting is consistently third; XGBoost is second.
- Every ML candidate beats the persistence baseline by a wide margin at the one-hour horizon (e.g. Random Forest test RMSE 4.22 vs 8.50, about 50 % lower error).
- The baseline's high R² (0.9907) illustrates how persistent hourly AQI is; R² alone is therefore not a sufficient measure of forecast value.

### 10.2 Multi-step recursive backtest (300 daily origins over validation + test)

| Lead time | Model RMSE | Model MAE | Persistence RMSE | Persistence MAE | RMSE skill vs persistence | Samples |
|---:|---:|---:|---:|---:|---:|---:|
| 24 h | 40.56 | 23.63 | 44.86 | 25.71 | 9.6 % | 300 |
| 48 h | 57.33 | 34.11 | 63.92 | 37.37 | 10.3 % | 288 |
| 72 h | 62.48 | 36.73 | 72.12 | 42.22 | 13.4 % | 276 |
| 168 h (7 days) | 85.23 | 49.72 | 88.54 | 53.65 | 3.7 % | 228 |

Observations:

- Errors grow with lead time because recursive forecasts feed their own predictions back as inputs; the error curve is not strictly monotonic hour by hour (it follows daily pollution cycles), but the long-run trend is clearly upward (24 h RMSE 40.56 → 168 h RMSE 85.23).
- The model beats persistence at every reported checkpoint, most clearly at 72 h (13.4 % RMSE reduction) and least at 168 h (3.7 %). The 7-day outlook is therefore presented as a low-confidence outlook with wide bands, not as a precise prediction.
- These horizon RMSEs directly set the width of the 95 % bands in the app: at 24 h the band is roughly ±80 AQI points, at 168 h roughly ±167 points (before clipping to 0–500).

---

## 11. Evaluation Results and Discussion

### 11.1 Selected model performance

| Metric | Validation (one-step) | Test (one-step, untouched) |
|---|---:|---:|
| MAE | 2.01 | 2.25 |
| RMSE | 3.24 | 4.22 |
| R² | 0.9988 | 0.9977 |
| MAPE (%) | 1.62 | 1.82 |
| n | 3,660 | 3,684 |

- **MAE 2.25 AQI points** means a typical one-hour-ahead prediction is off by about two index points on the 0–500 CPCB scale.
- **RMSE 4.22** is slightly higher than MAE, showing that a small number of larger errors exist (typically around rapid pollution changes), as expected.
- **R² 0.9977** and **MAPE 1.82 %** look extremely strong, and they are genuine results on an untouched chronological test split — but they must be interpreted in context (next subsection).
- Test errors (RMSE 4.22) are somewhat higher than validation errors (RMSE 3.24), which is normal because the final model was selected using validation and the test period includes different pollution conditions. The gap is modest, suggesting the model generalises reasonably across the three-month window.

### 11.2 Why the one-step scores are so high — and why that is not the whole story

Hourly AQI is strongly autocorrelated: the AQI one hour ago is an excellent predictor of the AQI this hour. The feature-importance table confirms that the model relies mostly on very recent AQI values (AQI 1 h ago 68.0 %, AQI 2 h ago 21.7 %, 6 h maximum 4.4 %, AQI 3 h ago 3.0 %). The high one-step R² therefore mostly reflects persistence, not forecasting skill over long horizons.

The multi-step backtest addresses this head-on: when the model must forecast days ahead without new observations, RMSE rises to 40–85 AQI points and the advantage over simply assuming "AQI stays at the origin value" ranges from about 10–13 % at 24–72 h to under 4 % at 7 days. Both the application (Dashboard honesty strip, AI Forecasting limits panel, Model Insights) and this report state this limitation explicitly. The project's position is that **reporting multi-step skill honestly is more valuable than quoting the flattering one-step R²**.

### 11.3 Error behaviour and bias

- Recursive forecasts exhibit the expected regression-to-the-mean bias over long horizons (the per-horizon bias array in `metrics.json` grows negative at 72–168 h during this period, meaning the model under-predicts the most extreme episodes at long lead times), which is consistent with tree ensembles shrinking toward the conditional mean when their inputs are their own smoothed predictions.
- Short horizons (1–24 h) are reliable enough for practical "next few hours / tomorrow morning" planning; 48–72 h give useful directional guidance; 168 h should be read as a trend with wide uncertainty.
- The system never claims "accuracy" without context: the UI reports MAE/RMSE/R²/MAPE with the split they come from and the horizon they refer to, and does not show MAPE when actuals include zero/negative values.

### 11.4 Feature importance (top 10 of 57)

| Rank | Feature | Label | Normalised importance |
|---:|---|---|---:|
| 1 | `aqi_lag_1` | AQI 1h ago | 68.04 % |
| 2 | `aqi_lag_2` | AQI 2h ago | 21.67 % |
| 3 | `aqi_roll_6_max` | 6h AQI maximum | 4.45 % |
| 4 | `aqi_lag_3` | AQI 3h ago | 2.97 % |
| 5 | `aqi_lag_24` | AQI 24h ago | 0.97 % |
| 6 | `aqi_roll_6_min` | 6h AQI minimum | 0.51 % |
| 7 | `hour_cos` | Time-of-day cycle (cos) | 0.45 % |
| 8 | `hour` | Hour of day | 0.10 % |
| 9 | `aqi_lag_48` | AQI 48h ago | 0.10 % |
| 10 | `aqi_roll_6_std` | 6h AQI variability | 0.09 % |

Weather variables (temperature 0.07 %, relative humidity 0.02 %, wind 0.01 %) and city dummies play small roles in this model because recent AQI lags already encode most location-specific and weather-driven variation at short horizons. This is an honest characteristic finding: the model is essentially a very well-tuned persistence-plus-momentum model at 1 h, and the multi-step backtest shows where it adds and loses value.

### 11.5 How results appear in the application

| Page | Evidence shown |
|---|---|
| Overview (`app.py`) | Model name, one-step test RMSE, multi-step backtest RMSE per checkpoint, top-3 signals, honest limitation note |
| Dashboard | Current AQI gauge with CPCB category, pollutant cards, weather, 72 h trend, 24 h forecast preview |
| Live Monitoring | Pollutant table with sub-indices and dominant pollutant, 12-city comparison, freshness, source |
| AI Forecasting | Forecast chart with 95 % band, daily table, hourly CSV download, horizon RMSE table, recent 48 h holdout backtest, limitations panel |
| Historical Analysis | 92-day trends, pollutant comparison, monthly/seasonal snapshot, peak days/hours, CSV downloads |
| Model Insights | Full candidate comparison table and chart, baseline comparison, multi-step backtest chart/table, feature importance chart and 57-row table, optional SHAP, methodology, limitations, library versions, reproduction commands |
| AI Assistant | Answer mode badge (DeepSeek/FAQ), suggested questions, grounded context JSON panel, answers quoting only context values |

---

## 12. Explainability

1. **Local (per-observation) explanation:** for the latest hour, the sub-index calculation itself identifies the dominant pollutant and its contribution relative to the next-largest pollutant (`explain_current_drivers`). The assistant's "why is the AQI changing" answer combines this, the 24-hour AQI change, current weather, and the model's top features.
2. **Global model explanation:** native feature importances (Gini-based, normalised) are extracted at training time and stored in the artifact (`feature_importance_raw`), then rendered on Model Insights with readable labels (e.g. `aqi_lag_1` → "AQI 1h ago"). A permutation-importance fallback handles models without native importance.
3. **Optional SHAP:** `try_shap_summary` uses `shap.TreeExplainer` mean absolute SHAP values over up to 120 samples when `shap` is installed and the model is tree-based; otherwise it reports that SHAP is not installed and the UI continues with native importance. SHAP is optional by design so the core app runs without the extra dependency.
4. **Transparent definitions:** the Model Insights page lists the exact target definition, averaging windows, split methodology, baseline definition and limitations, and the AI Assistant's transparency panel exposes the same structured context it uses to answer.

---

## 13. Testing

### 13.1 Automated test suite

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**Result: 107 passed** (last verified after the final code edits; runtime ≈ 6 s; offline — no network or API key needed).

| Test file | Count | What is verified |
|---|---:|---|
| `tests/test_preprocessing.py` | 47 | CPCB sub-index values at every breakpoint and linear interpolation between them; CO µg/m³ → mg/m³ conversion; saturation above the last breakpoint; NaN propagation; unknown pollutant error; category boundaries (dict and Series); ≥ 3 pollutants rule; max-sub-index selection; rolling AQI series waits for enough history, is time-causal and invariant to future values; `prepare_city_history` blanks future pollutants but keeps weather, averages duplicates, reindexes gaps, invalidates out-of-range values, limits interpolation; `upsert_current_reading`; `latest_observation` includes category; freshness thresholds and labels |
| `tests/test_feature_engineering.py` | 8 | Canonical 57-feature list and uniqueness; 168-hour warm-up; lag/rolling/diff values equal hand-computed past values; current target never enters its own features; future-target invariance of earlier rows; per-city independence; missing weather drops row, no target imputation; `build_forecast_row` identical to training row; unseen city / missing weather / case-insensitive city handling; training medians |
| `tests/test_evaluation.py` | 13 | MAE/RMSE/R²/MAPE on known values; perfect predictions; NaN handling; MAPE only for strictly positive actuals; R² undefined for single/constant actuals; empty input; chronological split counts, strict ordering, timestamp grouping, order independence, duplicate timestamps kept together, invalid fractions and too-short data; expanding walk-forward folds expand, never overlap, respect time order and group cities; comparison table formatting and empty case |
| `tests/test_forecasting.py` | 14 | Forecast length/horizon/timestamps/columns for 1, 24, 48, 168; band width from horizon RMSE and widening; future weather rows used; future actuals never influence a forecast from an origin; bad horizon / empty / short / gapped history errors; fallback RMSE rule; backtest scores last N hours, matches actuals and ignores post-origin actuals; backtest validation errors; hourly→daily aggregation and empty input; forecast summaries (peak, low, direction, long-horizon wording); artifact loading errors |
| `tests/test_chatbot.py` | 25 | City/forecast/model snapshots and unavailable cases; JSON-serialisable context with other cities and definitions; fallback answers for live AQI (selected city, another mentioned city, city without data, no data at all), comparison and insufficient cities, forecast (normal, missing, city mismatch, 7-day listing all checkpoints), pollutant explanations with latest reading, AQI definition vs live-data question, drivers, health tips + disclaimer, model accuracy honesty, greeting, unknown and empty questions; suggested questions; API-key env handling; DeepSeek success path (mocked client), graceful failure fallback with key never leaked to output/logs, skipping LLM when no key or disallowed, env-configured key use |

### 13.2 Application-level verification

- A headless `streamlit.testing.v1.AppTest` sweep switches through the overview and all six pages inside the real multipage app: **0 exceptions, 0 errors, 0 warnings**, with sane counts of markdown blocks, dataframes, buttons, chat input and multiselect widgets on every page.
- `streamlit run app.py` was launched headless to confirm the server serves the app without console errors.
- The live data path was exercised against the real Open-Meteo APIs during training and page tests (data through 2026-12-23 13:00 IST).

### 13.3 What was not verified in this workspace

- **Live DeepSeek API calls:** no key was configured. The DeepSeek request path, prompt construction, error handling and fallback are covered by mocked unit tests; the live endpoint call itself remains to be exercised by the user after adding a key.
- **SHAP output:** the `shap` package is not installed; only the "not installed → native importance" branch is exercised. Installing `shap` and clicking the SHAP button on Model Insights is the manual check.
- **Streamlit Community Cloud deployment:** the project is structured and documented for it (entry point `app.py`, `requirements.txt`, secrets instructions, committed artifact) but deployment itself was not performed from this workspace.

### 13.4 Manual test checklist for viva/demo

1. `.\run_app.ps1` → Overview loads with the selected city's live AQI and timestamp.
2. Dashboard → gauge, pollutant cards, 72 h chart and 24 h preview render; switch city in sidebar and press **Refresh live data**.
3. Live Monitoring → all-India table shows AQI, category (now populated), dominant pollutant; source and freshness shown.
4. AI Forecasting → try 24 h, 48 h and 7-day; check band widening; download hourly CSV; view recent 48 h backtest.
5. Historical Analysis → change date range; filter pollutants; download daily/hourly CSV.
6. AI Assistant → click suggested questions, ask "Compare Delhi and Bhopal", check the context panel and mode badge; disconnect internet and confirm the error/fallback behaviour.
7. Model Insights → candidate table, baseline, feature importance, optional SHAP button message, library versions.
8. Disconnect internet → every data page shows the honest error message, never fake values.

---

## 14. Limitations

1. **Data provenance:** Open-Meteo air quality is CAMS-based model/reanalysis data on a coarse grid, not official CPCB station measurements; absolute values and peak episodes can differ from station bulletins.
2. **Calculated AQI is not official:** the app implements CPCB breakpoints and averaging windows, but the result is the project's own calculation and should not be quoted as an official CPCB/SPCB bulletin.
3. **Temporal coverage:** the training window is roughly three months (Sep–Dec 2026 in this build); seasonal behaviour such as summer dust, monsoon washout or winter stubble burning is only partially represented. The model may not generalise to other seasons without retraining.
4. **City coverage:** trained on 12 preset cities. Other Indian cities work via the geocoded selector but are forecast by the cross-city model without a city-specific intercept, so they are less certain.
5. **One-step vs multi-step:** one-step accuracy is high mostly because of AQI persistence. Multi-step accuracy is much lower; at 168 h the improvement over persistence is only 3.7 % and bands are wide.
6. **Recursive error accumulation and bias:** predicted values feed later lags, so errors and smoothing bias accumulate; extreme episodes at long lead times tend to be under-predicted.
7. **Weather dependence:** forecasts use forecast weather as an exogenous input; unexpected weather or emission changes can make actual AQI diverge.
8. **No source apportionment:** the app can name the dominant pollutant and general contributors, but cannot attribute pollution to specific local sources without specialised studies.
9. **Feature importance is not causation:** native Random Forest importance reflects predictive usage, not causal effect; SHAP is optional and was not part of the shipped results.
10. **Assistant limits:** without a key the FAQ fallback only answers recognised question categories; with a key, answers depend on DeepSeek's quality. The assistant is not a medical professional and cannot give personalised medical advice. Live DeepSeek calls were not tested in this workspace.
11. **Not real-time station telemetry:** Open-Meteo's `current` endpoint and hourly model fields lag and update at their own cadence; the app shows observation time and freshness so staleness is visible.
12. **Deployment not executed here:** Streamlit Community Cloud steps are documented but the deployment was not performed from this workspace.

---

## 15. Future Scope

1. **Official station data:** integrate CPCB CAAQMS / data.gov.in feeds to compare CAMS-based estimates against station readings and optionally train on official station data.
2. **Richer features:** wind direction, boundary-layer height, satellite fire counts (e.g. VIIRS), traffic proxies, festival/calendar events (Diwali), and forecast pollution fields — subject to leakage checks.
3. **Better uncertainty quantification:** quantile regression forests, conformal prediction or probabilistic ensembles to produce calibrated intervals instead of RMSE-scaled bands.
4. **Improved long-horizon modelling:** direct multi-horizon models or sequence models (e.g. gradient-boosted trees with horizon-specific heads, or compact RNN/Transformer baselines) to reduce recursive error accumulation.
5. **Operational automation:** scheduled retraining, drift monitoring, alerts when AQI crosses thresholds, and an email/Telegram notification hook.
6. **More cities and languages:** broader city coverage and multilingual assistant responses (Hindi and other Indian languages).
7. **Model registry and experiment tracking:** compare multiple training runs over time with versioned metrics.
8. **Accessibility and mobile polish:** responsive layout tuning, keyboard navigation, and offline-friendly caching.
9. **Source apportionment hints:** combine land-use/traffic/fire data to give cautious source insights without overclaiming.

---

## 16. Conclusion

Bharat AI demonstrates a complete, honest and reproducible approach to air-quality monitoring and forecasting for Indian cities. Starting from live Open-Meteo pollutant and weather data, it implements a transparent CPCB-style AQI calculation, a leakage-safe feature pipeline, chronological splitting with walk-forward validation, a fair baseline comparison and a real trained model — Random Forest was selected on validation RMSE and achieved one-hour-ahead test RMSE 4.22 / MAE 2.25 / R² 0.9977 / MAPE 1.82 %, clearly beating the persistence baseline (RMSE 8.50). The project deliberately goes further than reporting the flattering one-step score: its daily-origin recursive backtest shows multi-step RMSE of 40.56 at 24 h, 57.33 at 48 h, 62.48 at 72 h and 85.23 at 168 h, with honest skill versus persistence of 9.6 %, 10.3 %, 13.4 % and 3.7 % respectively, and those horizon errors drive the forecast uncertainty bands shown to users.

The seven-screen Streamlit application turns the pipeline into a usable product: live monitoring with source attribution and freshness, interactive forecasting with uncertainty bands and holdout backtests, historical analysis with downloadable reports, model insights with real metrics and feature importance, and a context-grounded AI assistant with DeepSeek integration and a deterministic FAQ fallback. The system never fabricates readings, always separates API readings from calculated AQI and model predictions, handles API and model failures with clear messages, and was verified by 107 offline automated tests plus page-level smoke tests. All objectives of the capstone were met. The main caveats — CAMS-based data, a three-month training window, recursive error growth, and an untested live DeepSeek call in this workspace — are stated openly and define a clear path for future work.

---

## 17. References

1. Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change, Government of India — National Air Quality Index, breakpoints and categories: <https://cpcb.nic.in/>
2. Open-Meteo Air Quality API documentation (CAMS-based air quality data): <https://open-meteo.com/en/docs/air-quality-api>
3. Open-Meteo Weather Forecast API documentation: <https://open-meteo.com/en/docs>
4. Open-Meteo Geocoding API documentation: <https://open-meteo.com/en/docs/geocoding-api>
5. Open-Meteo license and attribution (CC BY 4.0): <https://open-meteo.com/en/license>
6. DeepSeek API documentation: <https://api-docs.deepseek.com/>
7. Streamlit documentation (multipage apps, caching, AppTest): <https://docs.streamlit.io/>
8. scikit-learn documentation — RandomForestRegressor, GradientBoostingRegressor, metrics, permutation importance: <https://scikit-learn.org/stable/>
9. XGBoost documentation: <https://xgboost.readthedocs.io/>
10. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
11. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS* (SHAP).
12. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (time-series cross-validation, recursive forecasting).

---

## Appendix A — Reproduction Commands (Windows PowerShell)

```powershell
# from the project root (C:\Users\asus\OneDrive\Fullstack\BharatAir)
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# retrain from fresh live data (92 days × 12 cities), writes model + metrics + model card + CSVs
.\.venv\Scripts\python.exe -m src.train_model --download

# run the offline test suite
.\.venv\Scripts\python.exe -m pytest -q

# launch the app
.\.venv\Scripts\python.exe -m streamlit run app.py
# or simply
.\run_app.ps1
```

Optional keys: copy `.env.example` to `.env` and set `DEEPSEEK_API_KEY`, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (or use Streamlit Cloud secrets). Optional SHAP: `uv pip install --python .venv\Scripts\python.exe shap`.

---

## Appendix B — Likely Viva Questions and Short Answers

**Q1. Why did you calculate AQI yourself instead of using the AQI value returned by the API?**
The API returns a US AQI, which uses different breakpoints and averaging times and is not the Indian CPCB AQI. Calculating sub-indices from trailing 24-hour/8-hour averages with CPCB breakpoints makes the target transparent, auditable and testable, and lets the app explain which pollutant dominates.

**Q2. How did you avoid data leakage?**
Three layers: (1) every lag/rolling/difference feature is shifted so it only uses strictly earlier AQI values, and future pollutant columns are never used as features; (2) the split is chronological and grouped by timestamp, with no shuffling; (3) the test split is touched only once after model selection, and refitting happens on train + validation. Unit tests verify that changing future targets does not alter earlier feature rows and that future actuals never influence a forecast from a given origin.

**Q3. Why is R² 0.9977 so high — is that suspicious?**
No, it is a real score on the untouched chronological test split, but it is explained by the strong hour-to-hour persistence of AQI. The top feature is AQI one hour ago (68 % of importance). To measure real forecasting value we added a recursive multi-step backtest: RMSE is about 40–85 AQI points for 24 h–7 d, with 9.6–13.4 % improvement over persistence at 24–72 h and 3.7 % at 7 days. The app shows those figures too.

**Q4. Why Random Forest and not XGBoost?**
Selection was on validation RMSE among the ML candidates: Random Forest 3.24, Gradient Boosting 4.34, XGBoost 3.97. XGBoost fitted faster in validation comparison (2.13 s vs 7.08 s), but the rule was lowest validation RMSE, and the test result confirmed Random Forest (RMSE 4.22 vs 4.63 for XGBoost).

**Q5. What is the persistence baseline and why is it there?**
Persistence predicts "AQI one hour ahead = AQI one hour ago" (and holds the origin value constant for multi-step horizons). Any forecast model must beat "nothing changes" to be useful; our comparison shows it clearly at one step and quantifies where the margin narrows at long horizons.

**Q6. How do the 95 % uncertainty bands work?**
From the daily-origin multi-step backtest we store RMSE per lead hour (1–168). A forecast at lead h gets a band of predicted ± 1.96 × RMSE_h, clipped to 0–500. Bands widen with lead time because recursive error accumulates.

**Q7. What does the CO conversion do?**
Open-Meteo reports CO in µg/m³, but CPCB CO breakpoints are in mg/m³. We divide by 1000 before interpolating, so 1000 µg/m³ = 1 mg/m³ maps to sub-index 50.

**Q8. What happens if two pollutants are missing?**
A sub-index needs valid concentrations in the averaging window. If fewer than three pollutants have a valid sub-index, AQI is left missing ("No data") — the app does not guess.

**Q9. What if the API fails or the model file is missing?**
The app shows explicit error messages with recovery instructions and never substitutes demo values. Forecast errors (short history, gaps) are surfaced as warnings on the forecasting page while the rest of the app still works.

**Q10. How does the chatbot avoid hallucinating numbers?**
The assistant is given a JSON context built from the same live bundle, forecast and metrics the pages use, plus a system prompt that forbids inventing values and requires city, timestamp and source. Without a key (or on API failure) the deterministic FAQ fallback answers from the same context with fixed templates.

**Q11. Is the app using official CPCB data?**
No. The air-quality fields are Open-Meteo's CAMS-based modelled/reanalysis data, and the AQI is our own CPCB-style calculation. This is stated on every data screen, in the report and in the README. Integrating official station feeds is listed under future scope.

**Q12. How was cleaning done and what is not imputed?**
Hourly alignment, duplicate averaging, out-of-range invalidation, interior interpolation up to 2 h for pollutants and 6 h for weather; targets and whole feature rows with missing values are never imputed. Training rows need 168 h of history and complete features.

**Q13. How would you scale this to more cities or other data sources?**
Cities can already be added via geocoding (they use the cross-city model until retrained with them). Adding a city to the training set means adding its coordinates to `config/settings.py` and retraining. Station data would be another loader feeding the same preprocessing/feature/training pipeline.

**Q14. What are the biggest weaknesses of the project?**
Short three-month training window, CAMS-based rather than station data, recursive long-horizon error growth with only a small edge over persistence at 7 days, no source apportionment, optional/unevaluated SHAP in this build, and the live DeepSeek call not exercised without a key.
