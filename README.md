<div align="center">

<img src="assets/readme_banner.svg" alt="Bharat AI — Breathe with foresight. Live air-quality monitoring and AI forecasting for Indian cities." width="100%"/>

<br/>

<a href="https://loknathworks.github.io/BharatAir/">
  <img src="https://img.shields.io/badge/LIVE_DEMO-Open_Bharat_AI-34d8a4?style=for-the-badge&logo=githubpages&logoColor=06231a" alt="Open the live Bharat AI web app"/>
</a>
&nbsp;
<a href="#run-the-full-app">
  <img src="https://img.shields.io/badge/FULL_APP-Streamlit_+_AI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Run the full Streamlit app"/>
</a>
&nbsp;
<a href="docs/PROJECT_REPORT.md">
  <img src="https://img.shields.io/badge/REPORT-Project_Documentation-0B3D5C?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Read the project report"/>
</a>
&nbsp;
<a href="#team">
  <img src="https://img.shields.io/badge/TEAM-Meet_the_builders-FF9933?style=for-the-badge&logo=github&logoColor=white" alt="Meet the Bharat AI team"/>
</a>

<br/><br/>

<a href="https://github.com/loknathworks/BharatAir/actions/workflows/deploy-pages.yml">
  <img src="https://img.shields.io/github/actions/workflow/status/loknathworks/BharatAir/deploy-pages.yml?branch=main&style=flat-square&label=Pages%20deploy&logo=githubactions&logoColor=white" alt="GitHub Pages deployment status"/>
</a>
&nbsp;
<a href="https://github.com/loknathworks/BharatAir/commits/main">
  <img src="https://img.shields.io/github/last-commit/loknathworks/BharatAir/main?style=flat-square&label=last%20commit" alt="Last commit on main"/>
</a>
&nbsp;
<a href="https://github.com/loknathworks/BharatAir">
  <img src="https://img.shields.io/github/languages/top/loknathworks/BharatAir?style=flat-square" alt="Top programming language in the repository"/>
</a>

<br/><br/>

**Live AQI dashboard** &nbsp;·&nbsp; **AI forecasting up to 7 days** &nbsp;·&nbsp; **12 Indian cities** &nbsp;·&nbsp; **AI assistant with DeepSeek + FAQ fallback**

<sub>An academic AI/ML capstone project built with Python, Streamlit, scikit-learn and a lot of care for honest data.</sub>

</div>

---

<div align="center">
<table>
<tr>
<td align="center" width="20%">
<h2>12</h2>
<sub><b>Indian cities</b><br/>monitored live</sub>
</td>
<td align="center" width="20%">
<h2>6</h2>
<sub><b>Dashboard pages</b><br/>in the Streamlit app</sub>
</td>
<td align="center" width="20%">
<h2>7 days</h2>
<sub><b>AI forecast</b><br/>horizon</sub>
</td>
<td align="center" width="20%">
<h2>0.9977</h2>
<sub><b>Test R²</b><br/>1-hour-ahead RF</sub>
</td>
<td align="center" width="20%">
<h2>107</h2>
<sub><b>Automated tests</b><br/>passing offline</sub>
</td>
</tr>
</table>
</div>

> [!IMPORTANT]
> **Honest data note:** Air-quality readings come from Open-Meteo's CAMS-based model/reanalysis service, **not** official CPCB monitoring stations. AQI is **calculated by Bharat AI** using CPCB-style averaging windows and breakpoints; it is not an official CPCB or state board bulletin. Forecasts are estimates with uncertainty, not medical or regulatory warnings. When live data fails, the app says so and never invents readings.

---

<a id="live-demo"></a>

## Live demo

<p align="center">
  <a href="https://loknathworks.github.io/BharatAir/">
    <img src="docs/screenshots/web-app.png" alt="Bharat AI live web dashboard showing an AQI of 116 (Moderate) for Indore, with PM2.5 and PM10 readings and health guidance." width="100%"/>
  </a>
</p>

<p align="center">
  <a href="https://loknathworks.github.io/BharatAir/"><b>Open Bharat AI in your browser →</b></a>
  <br/>
  <sub>Search any Indian city, or pick one of the 12 quick-access cities. No install or API key needed.</sub>
</p>

The **public web dashboard** is a fast, mobile-friendly app hosted on GitHub Pages. It loads live Open-Meteo data directly in your browser and shows:

- **Calculated CPCB-style AQI** from trailing 24-hour averages (PM2.5, PM10, NO2, SO2) and 8-hour averages (CO, O3), plus the dominant pollutant.
- **Six pollutant cards** with current concentrations and sub-indices.
- **Health guidance and local weather** — temperature, humidity and wind speed.
- **A 5-day PM2.5 outlook** with daily summaries and an interactive chart.
- **City search across India**, not just the 12 preset cities.

> [!NOTE]
> The GitHub Pages demo is the browser dashboard: live data, calculated AQI and a 5-day atmospheric-model outlook. The **trained machine-learning forecasts (24 h / 48 h / 7 days with uncertainty bands), historical analysis, model insights and AI assistant** live in the full Streamlit app described below.

---

## Two ways to explore Bharat AI

| | 🌐 Live web dashboard | 🧠 Full Streamlit AI suite |
|:---|:---|:---|
| **Best for** | Instant air-quality check from any phone or computer | Complete project demo, analytics and viva walkthrough |
| **Where it runs** | GitHub Pages — [open now](https://loknathworks.github.io/BharatAir/) | Local Python, Streamlit Community Cloud or the Windows `.exe` |
| **Live data** | Open-Meteo Air Quality + Weather APIs | Same Open-Meteo APIs, merged and cached |
| **AQI** | Calculated in the browser using CPCB-style trailing averages | Same CPCB-style calculation in the Python pipeline |
| **Forecast** | 5-day PM2.5 outlook from Open-Meteo's CAMS-based model | **Trained Random Forest** recursive forecast for 24 h, 48 h and 7 days, with 95% uncertainty bands |
| **AI assistant** | GitHub link to the full suite | DeepSeek when a key is configured, built-in FAQ fallback otherwise |
| **Extra** | Air-care guide and AQI category reference | Historical analysis, 12-city comparison, model insights, feature importance, CSV exports |

---

## What's inside the full app

<table>
<tr>
<td align="center" width="33%">
<h3>📊 Dashboard</h3>
<p>AQI gauge on the CPCB scale, pollutant cards, weather, a 72-hour trend and a 24-hour forecast preview for the selected city.</p>
</td>
<td align="center" width="33%">
<h3>📡 Live Monitoring</h3>
<p>Full pollutant breakdown, sub-indices, dominant pollutant, a 12-city all-India comparison table and data-freshness status.</p>
</td>
<td align="center" width="33%">
<h3>🔮 AI Forecasting</h3>
<p>Pick 24 h, 48 h or 7 days. Recursive forecast chart with 95% bands, daily summaries, backtest versus actuals and CSV export.</p>
</td>
</tr>
<tr>
<td align="center" width="33%">
<h3>📈 Historical Analysis</h3>
<p>Date-range trends, hour-of-day and day-of-week profiles, peak pollution episodes and filtered CSV downloads.</p>
</td>
<td align="center" width="33%">
<h3>🤖 AI Assistant</h3>
<p>Ask questions grounded in the selected city's live data. Uses DeepSeek when a key is set and a built-in FAQ fallback otherwise.</p>
</td>
<td align="center" width="33%">
<h3>🔍 Model Insights</h3>
<p>Real metrics, candidate comparison, persistence baseline, feature importance, methodology and limitations — shown transparently.</p>
</td>
</tr>
</table>

---

## How it works

```mermaid
flowchart LR
    OM[Open-Meteo Air Quality API] --> DL[src/data_loader.py]
    OM2[Open-Meteo Weather API] --> DL
    DL -->|cache 10 min| PRE[src/preprocessing.py<br/>clean + CPCB-style AQI]
    PRE --> WEB[Public web dashboard<br/>index.html + script.js]
    PRE --> FE[src/feature_engineering.py]
    FE --> TR[src/train_model.py<br/>chronological split + model comparison]
    TR --> ART[(models/saved_model<br/>aqi_model.joblib + metrics.json)]
    ART --> FC[src/forecasting.py<br/>recursive forecast + bands]
    ART --> EX[src/explainability.py]
    PRE --> UI[Streamlit GUI<br/>app.py + 6 pages]
    FC --> UI
    EX --> UI
    UI -->|city context| CB[src/chatbot.py]
    CB -->|key configured| DS[DeepSeek API]
    CB -->|no key or failure| FAQ[Built-in FAQ fallback]
    CB --> UI
```

**Three things stay separate everywhere in the UI:** pollutant readings from the API, AQI calculated by Bharat AI, and AQI predicted by the machine-learning model.

---

## Machine learning — real results

Trained on **26,460 hourly rows × 12 cities** with **57 leakage-safe features**, using a chronological 70/15/15 split and walk-forward validation. No shuffling, no future leakage.

| Model | Test RMSE | Test MAE | Test R² | Test MAPE |
|:---|---:|---:|---:|---:|
| Persistence baseline | 8.50 | 5.39 | 0.9907 | 4.69% |
| **Random Forest ✅ selected** | **4.22** | **2.25** | **0.9977** | **1.82%** |
| Gradient Boosting | 5.05 | 3.24 | 0.9967 | 2.69% |
| XGBoost | 4.63 | 2.76 | 0.9972 | 2.25% |

**The harder, more honest test — multi-step backtesting:** the model beats persistence at every horizon: **24 h RMSE 40.6 vs 44.9** (+9.6%), **48 h 57.3 vs 63.9**, **72 h 62.5 vs 72.1**, and **168 h 85.2 vs 88.5** (+3.7%). Uncertainty bands widen with lead time because errors accumulate.

**What drives the forecast:** AQI 1 h ago (**68.0%**) → AQI 2 h ago (**21.7%**) → 6 h AQI maximum (**4.4%**) → AQI 3 h ago (**3.0%**) → AQI 24 h ago (**1.0%**).

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/XGBoost-337AB7?style=flat-square" alt="XGBoost"/>
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly"/>
  <img src="https://img.shields.io/badge/Chart.js-FF6384?style=flat-square&logo=chartdotjs&logoColor=white" alt="Chart.js"/>
  <img src="https://img.shields.io/badge/DeepSeek-4D6BFE?style=flat-square" alt="DeepSeek"/>
  <img src="https://img.shields.io/badge/Open--Meteo-1B7A43?style=flat-square" alt="Open-Meteo"/>
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest"/>
</p>

---

<a id="run-the-full-app"></a>

## Run the full app

**You need:** Python 3.11 or 3.12 and an internet connection for live Open-Meteo data. The trained model artifact is already in the repository, so no retraining is needed.

### Windows — one command

```powershell
.\run_app.ps1
```

The launcher creates `.venv`, installs packages if needed, and starts the app at **http://localhost:8501**. If PowerShell blocks local scripts, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_app.ps1
```

### Windows, macOS or Linux — manual setup

```bash
python -m venv .venv

# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Run the tests

```bash
python -m pytest -q
```

Expected: **107 passed** — all offline, no API key needed.

### Optional: enable the DeepSeek assistant

The AI Assistant always works with its built-in FAQ fallback. To enable DeepSeek:

```powershell
Copy-Item .env.example .env
# Add DEEPSEEK_API_KEY=your_key_here to .env
```

You can also copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add the key there. **Never commit a real key** — `.env` and `secrets.toml` are gitignored.

### Optional: retrain from fresh live data (~2–3 min)

```bash
python -m src.train_model --download
```

### Optional: build a Windows desktop executable

```powershell
.\build_exe.ps1 -Zip
```

This produces `dist\BharatAI\BharatAI.exe` and a shareable zip. Double-click the executable and the browser opens automatically.

---

## Deployment

| Target | What gets deployed | How |
|:---|:---|:---|
| **GitHub Pages** | Public browser dashboard (`index.html`, `style.css`, `script.js`) | Automatic on every push to `main` via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) → [loknathworks.github.io/BharatAir](https://loknathworks.github.io/BharatAir/) |
| **Streamlit Community Cloud** | Full Streamlit AI suite (`app.py` + `pages/`) | [share.streamlit.io](https://share.streamlit.io) → **Create app** → repository `loknathworks/BharatAir`, branch `main`, main file `app.py`, Python 3.12 → optionally add `DEEPSEEK_API_KEY` under app secrets |
| **Windows executable** | Standalone desktop bundle | `.\build_exe.ps1 -Zip` |

GitHub Pages only serves static files, so the Streamlit app is not hosted there; the public Pages site is the browser dashboard, while the full app runs locally or on Streamlit Cloud.

---

## Project structure

<details>
<summary><b>Click to expand the file tree</b></summary>

```text
BharatAir/
├── index.html / style.css / script.js   # Public web dashboard (GitHub Pages)
├── app.py                               # Streamlit overview / home
├── pages/                               # Dashboard, Live Monitoring, Forecasting, History, Assistant, Insights
├── config/settings.py                   # Paths, cities, ML constants, API settings
├── src/
│   ├── data_loader.py                   # Open-Meteo fetches + caching
│   ├── preprocessing.py                 # Cleaning + CPCB-style AQI
│   ├── feature_engineering.py           # Lag, rolling, weather and calendar features
│   ├── train_model.py                   # Chronological split, training and model selection
│   ├── forecasting.py                   # Recursive forecasts + uncertainty bands
│   ├── explainability.py                # Feature importance / SHAP helpers
│   └── chatbot.py                       # DeepSeek + FAQ fallback assistant
├── utils/                               # Theme, helpers, Plotly visualizations
├── models/saved_model/                  # Trained Random Forest (.joblib) + metrics.json
├── artifacts/model_card.md              # Model card
├── docs/PROJECT_REPORT.md               # Full project report
├── docs/screenshots/web-app.png         # README preview of the live web app
├── tests/                               # 107 offline pytest tests
├── assets/                              # App icon + README banner
├── .github/workflows/deploy-pages.yml   # Automatic GitHub Pages deployment
├── run_app.ps1                          # One-command Windows launcher
├── build_exe.ps1 / BharatAI.spec        # Desktop executable build
└── requirements.txt / requirements-build.txt
```

</details>

---

## Documentation & data credits

- 📄 **[Full project report](docs/PROJECT_REPORT.md)** — abstract, architecture, DFDs, methodology, evaluation and viva notes
- 🧾 **[Model card](artifacts/model_card.md)** — intended use, training data, metrics and limitations
- 📊 **[Live metrics JSON](models/saved_model/metrics.json)** — exact numbers behind the results above
- 🌐 **Open-Meteo** — <https://open-meteo.com/> (air quality and weather data, CC BY 4.0)
- 🇮🇳 **CPCB National AQI** — <https://cpcb.nic.in/> (reference for breakpoints and categories)
- 🤖 **DeepSeek API** — <https://api-docs.deepseek.com/> (optional assistant provider)

---

<a id="team"></a>

## Meet the team

<div align="center">

<p><b>The people behind Bharat AI</b><br/>
<sub>From the first idea to the final test — credit belongs to every name below.</sub></p>

<table>
<tr>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/LN-0B3D5C?style=for-the-badge" alt="Loknath Neupane"/><br/><br/>
<b>Loknath Neupane</b><br/>
<sub>Project Lead &amp; Maintainer</sub><br/>
<sub><a href="https://github.com/loknathworks">@loknathworks</a></sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/AM-1B7A43?style=for-the-badge" alt="Anubhav Maurya"/><br/><br/>
<b>Anubhav Maurya</b><br/>
<sub>Core Contributor</sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/VK-7B1FA2?style=for-the-badge" alt="Vikash Kushwaha"/><br/><br/>
<b>Vikash Kushwaha</b><br/>
<sub>Core Contributor</sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/HD-E65100?style=for-the-badge" alt="Harshita Dwivedi"/><br/><br/>
<b>Harshita Dwivedi</b><br/>
<sub>Core Contributor</sub>
</td>
<td align="center" width="20%">
<img src="https://img.shields.io/badge/DR-00695C?style=for-the-badge" alt="Durgesh Rajput"/><br/><br/>
<b>Durgesh Rajput</b><br/>
<sub>Core Contributor</sub>
</td>
</tr>
</table>

<br/>

**Loknath Neupane &nbsp;·&nbsp; Anubhav Maurya &nbsp;·&nbsp; Vikash Kushwaha &nbsp;·&nbsp; Harshita Dwivedi &nbsp;·&nbsp; Durgesh Rajput**

<sub>Built with care as a BCA AI/ML capstone project.</sub>

</div>

---

<div align="center">

<a href="https://loknathworks.github.io/BharatAir/"><b>🌐 Try the live dashboard</b></a>
&nbsp;&nbsp;·&nbsp;&nbsp;
<a href="https://github.com/loknathworks/BharatAir"><b>⭐ View the source</b></a>
&nbsp;&nbsp;·&nbsp;&nbsp;
<a href="#top"><b>⬆ Back to top</b></a>

<br/><br/>

<img src="https://img.shields.io/badge/Bharat_AI-Breathe_with_foresight-34d8a4?style=flat-square" alt="Bharat AI — Breathe with foresight"/>

</div>
