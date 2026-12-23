<div align="center">

<img src="assets/bharat_ai_icon_1024.png" alt="BharatAir logo" width="120"/>

# 🇮🇳 BharatAir — Bharat AI

### Intelligent Air Quality Forecasting & Monitoring for Indian Cities

<p>
  <img src="https://img.shields.io/badge/Platform-Streamlit%20%7C%20Python-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Data-Open--Meteo%20Live-1B7A43?style=flat-square" alt="Open-Meteo"/>
  <img src="https://img.shields.io/badge/Forecast-7%20Days%20Ahead-0B3D5C?style=flat-square" alt="7 day forecast"/>
  <img src="https://img.shields.io/badge/Tests-107%20Passed-2E7D32?style=flat-square" alt="107 tests passed"/>
  <img src="https://img.shields.io/badge/License-Academic%20Project-lightgrey?style=flat-square" alt="Academic project"/>
</p>

<p>
  <b>Live AQI Dashboard</b> · <b>AI Forecasting up to 7 days</b> · <b>12 Indian Cities</b> · <b>AI Assistant (DeepSeek + FAQ)</b> · <b>CPCB-style AQI</b>
</p>

<a href="https://github.com/loknathworks/BharatAir"><b>[ ⭐ Star this repo ]</b></a>
&nbsp;·&nbsp;
<a href="#-quick-start--run-it-on-your-machine"><b>[ 🚀 Quick Start ]</b></a>
&nbsp;·&nbsp;
<a href="#-meet-the-team--credits"><b>[ 👥 Team ]</b></a>

</div>

---

<div align="center">
<table>
<tr>
<td align="center" width="20%"><b>🌍 12</b><br/><sub>Cities monitored</sub></td>
<td align="center" width="20%"><b>📡 Live</b><br/><sub>Open-Meteo data</sub></td>
<td align="center" width="20%"><b>🤖 7 Days</b><br/><sub>AI forecast horizon</sub></td>
<td align="center" width="20%"><b>🎯 0.9977</b><br/><sub>Test R² (1-hour)</sub></td>
<td align="center" width="20%"><b>✅ 107</b><br/><sub>Automated tests</sub></td>
</tr>
</table>
</div>

> ⚠️ **Honest data note:** Air-quality readings come from Open-Meteo's CAMS-based model/reanalysis service (**not** official CPCB stations).
> The AQI shown is **calculated by this app** using CPCB-style averaging windows — it is not an official CPCB/SPCB bulletin.
> Forecasts are model predictions with uncertainty bands, not warnings. When the API fails, the app shows an error — it never invents readings.

---

## 🖥️ The App — Seven Screens, One Dashboard

| Screen | What you see & do | File |
|:---|:---|:---|
| 🏠 **Overview** | Project pitch, live snapshot for your city, how-it-works pipeline, model-at-a-glance with real metrics | `app.py` |
| 📊 **Dashboard** | AQI gauge on the CPCB scale, pollutant cards, weather, 72-hour trend, 24-hour forecast preview, health guidance | `pages/1_Dashboard.py` |
| 📡 **Live Monitoring** | Full pollutant breakdown, sub-indices, dominant pollutant, 12-city all-India comparison table, freshness status | `pages/2_Live_Monitoring.py` |
| 🔮 **AI Forecasting** | Pick 24 h / 48 h / 7-day horizon — recursive forecast chart with 95% bands, daily summary, backtest vs actuals, CSV export | `pages/3_AI_Forecasting.py` |
| 📈 **Historical Analysis** | Date-range trends, hour-of-day & day-of-week profiles, peak pollution episodes, filtered CSV downloads | `pages/4_Historical_Analysis.py` |
| 💬 **AI Assistant** | Ask questions grounded in the selected city's live data — DeepSeek when a key is set, built-in FAQ otherwise | `pages/5_AI_Assistant.py` |
| 🔍 **Model Insights** | Real model metrics, candidate comparison, persistence baseline, feature importance, methodology & limitations | `pages/6_Model_Insights.py` |

> The static prototype (`index.html` · `script.js` · `style.css`) is kept at the repo root for reference — the Streamlit app above is the real GUI.

---

## ⚙️ How It Works

```mermaid
flowchart LR
    subgraph Data
        OM[Open-Meteo Air Quality API] --> DL[src/data_loader.py]
        OM2[Open-Meteo Weather API] --> DL
        DL -->|cache 10 min| PRE[src/preprocessing.py<br/>cleaning + CPCB-style AQI]
    end
    PRE --> UI[Streamlit GUI<br/>app.py + pages 1–6]
    PRE --> FE[src/feature_engineering.py]
    FE --> TR[src/train_model.py<br/>split + walk-forward + compare]
    TR --> ART[(models/saved_model<br/>aqi_model.joblib + metrics.json)]
    ART --> FC[src/forecasting.py<br/>recursive forecast + bands]
    FC --> UI
    ART --> EX[src/explainability.py]
    EX --> UI
    UI -->|context JSON| CB[src/chatbot.py]
    CB -->|key configured| DS[DeepSeek API]
    CB -->|no key / failure| FAQ[Built-in FAQ fallback]
    CB --> UI
```

**Three things are always kept separate in the UI:** ① API pollutant readings · ② AQI calculated by the app (CPCB-style) · ③ Model-predicted AQI with 95% bands.

---

## 🧠 Machine Learning — Real Results

Trained 2026-12-23 on **26,460 hourly rows · 12 cities · 57 leakage-safe features** (chronological 70/15/15 split, walk-forward validation).

| Model | Test RMSE | Test MAE | Test R² | Test MAPE |
|:---|---:|---:|---:|---:|
| Persistence baseline | 8.50 | 5.39 | 0.9907 | 4.69% |
| **Random Forest ✅ selected** | **4.22** | **2.25** | **0.9977** | **1.82%** |
| Gradient Boosting | 5.05 | 3.24 | 0.9967 | 2.69% |
| XGBoost | 4.63 | 2.76 | 0.9972 | 2.25% |

**Multi-step backtest (the honest, harder test):** the model beats persistence at every horizon — 24 h RMSE **40.6 vs 44.9** (+9.6%), 48 h **57.3 vs 63.9**, 72 h **62.5 vs 72.1**, 168 h **85.2 vs 88.5** (+3.7%). Bands widen with lead time precisely because error accumulates.

**What drives the forecast:** AQI 1 h ago **68%** · AQI 2 h ago **21.7%** · 6 h max **4.4%** · AQI 3 h ago **3.0%** · AQI 24 h ago **1.0%**.

---

## 🚀 Quick Start — Run It on Your Machine

**You need:** Windows 10/11 · Python 3.11/3.12 · Internet (for live Open-Meteo data)

### 1️⃣ Create the environment & install

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```
<sub>No `uv`? Use: `py -3.12 -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`</sub>

### 2️⃣ Run the app (model artifact is already in the repo — no training needed)

```powershell
.\run_app.ps1
```
<sub>If PowerShell blocks it: `powershell -ExecutionPolicy Bypass -File .\run_app.ps1` — or run directly: `.\.venv\Scripts\python.exe -m streamlit run app.py`</sub>

### 🌐 Open **http://localhost:8501** in your browser

### 3️⃣ (Optional) Retrain the model from fresh live data — ~2–3 min

```powershell
.\.venv\Scripts\python.exe -m src.train_model --download
```

### 4️⃣ Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
<sub>Expected: **107 passed** — offline, no API key needed.</sub>

### 💻 Windows desktop executable (no Python needed on the target machine)

```powershell
.\build_exe.ps1 -Zip     # builds dist\BharatAI\BharatAI.exe + shareable zip
```
<sub>Double-click `BharatAI.exe` — the browser opens automatically. Unsigned-app SmartScreen prompt (“More info → Run anyway”) is normal for a local college-demo build.</sub>

### 🤖 Enable the DeepSeek assistant (optional)

The assistant always works via its built-in FAQ fallback. To enable DeepSeek:

```powershell
Copy-Item .env.example .env        # then add DEEPSEEK_API_KEY=your_key_here
```
<sub>…or copy `.streamlit\secrets.toml.example` → `.streamlit\secrets.toml`. Never commit a real key — `.env` and `secrets.toml` are gitignored.</sub>

### ☁️ Deploy to Streamlit Community Cloud

This repo → [share.streamlit.io](https://share.streamlit.io) → **Create app** → Branch `main`, Main file `app.py`, Python **3.12** → (optional) add `DEEPSEEK_API_KEY` in App settings → Secrets → Deploy.

---

## 🧰 Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/XGBoost-337AB7?style=flat-square" alt="XGBoost"/>
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly"/>
  <img src="https://img.shields.io/badge/DeepSeek-4D6BFE?style=flat-square" alt="DeepSeek"/>
  <img src="https://img.shields.io/badge/Open--Meteo-1B7A43?style=flat-square" alt="Open-Meteo"/>
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest"/>
</p>

---

## 📁 Project Structure

<details>
<summary><b>Click to expand file tree</b></summary>

```text
BharatAir/
├── app.py                       # 🏠 Overview / home (Streamlit entry point)
├── pages/                       # 📊 Dashboard · Live · Forecast · History · Assistant · Insights
├── config/settings.py           # Paths, cities, ML constants, API settings
├── src/                         # data_loader · preprocessing · feature_engineering
│                                # evaluation · explainability · forecasting · chatbot · train_model
├── utils/                       # theme · helpers · visualization (Plotly charts)
├── models/saved_model/          # aqi_model.joblib (trained Random Forest) + metrics.json
├── artifacts/model_card.md      # Generated model card
├── docs/PROJECT_REPORT.md       # Full viva-ready project report
├── tests/                       # pytest suite — 107 offline tests
├── assets/bharat_ai.ico         # App icon
├── run_app.ps1                  # One-command Windows launcher
├── build_exe.ps1 · BharatAI.spec# Desktop .exe build
├── requirements.txt
└── index.html · script.js · style.css   # Legacy static prototype (reference only)
```

</details>

---

## 🛠️ Troubleshooting

| Symptom | Fix |
|:---|:---|
| “Live data is unavailable right now” | Check internet, then press **Refresh live data** in the sidebar — the app never fabricates readings |
| “No trained model is available yet” | Run `.\.venv\Scripts\python.exe -m src.train_model --download` (or `.\run_app.ps1`, which trains automatically) |
| “needs at least 169 hourly observations” | Pick a preset city or refresh — that city's history is too short |
| `.\run_app.ps1` cannot be loaded | `powershell -ExecutionPolicy Bypass -File .\run_app.ps1` |
| Assistant replies in FAQ style | No DeepSeek key configured (or the API call failed) — check `.env` / `.streamlit/secrets.toml` |
| Model Insights: “SHAP is not installed” | Expected — SHAP is optional; native feature importance is shown |

---

## 📚 Documentation & References

- 📄 **Full project report:** [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) — abstract, architecture, DFDs, methodology, evaluation, viva notes
- 🃏 **Model card:** [`artifacts/model_card.md`](artifacts/model_card.md)
- 📊 **Live metrics:** [`models/saved_model/metrics.json`](models/saved_model/metrics.json)
- 🌦️ Open-Meteo — <https://open-meteo.com/> · 🏛️ CPCB National AQI — <https://cpcb.nic.in/> · 🤖 DeepSeek API — <https://api-docs.deepseek.com/>

> *Data attribution: Air quality and weather data by Open-Meteo.com (CC BY 4.0).*

---

<div align="center">

## 👥 Meet the Team — Credits

<br/>

<table>
<tr>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/-LN-0B3D5C?style=for-the-badge" alt="LN"/><br/><br/>
<b>Loknath Neupane</b><br/>
<sub>Project Lead & Developer</sub><br/>
<sub><a href="https://github.com/loknathworks">@loknathworks</a></sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/-AM-1B7A43?style=for-the-badge" alt="AM"/><br/><br/>
<b>Anubhav Maurya</b><br/>
<sub>Developer</sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/-VK-7B1FA2?style=for-the-badge" alt="VK"/><br/><br/>
<b>Vikash Kushwaha</b><br/>
<sub>Developer</sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/-HD-E65100?style=for-the-badge" alt="HD"/><br/><br/>
<b>Harshita Dwivedi</b><br/>
<sub>Developer</sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/-DR-00695C?style=for-the-badge" alt="DR"/><br/><br/>
<b>Durgesh Rajput</b><br/>
<sub>Developer</sub>
</td>
</tr>
</table>

<br/>

*Built with ❤️ as a BCA AI/ML capstone project by the BharatAir team.*
*Loknath Neupane · Anubhav Maurya · Vikash Kushwaha · Harshita Dwivedi · Durgesh Rajput*

<br/>

<img src="https://img.shields.io/badge/BharatAir-🇮🇳%20Made%20in%20India-FF9933?style=flat-square" alt="Made in India"/>

</div>
