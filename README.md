# Canadian Smartphone Market Demand Forecast 2026

[![CI](https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026/actions/workflows/ci.yml)

A forecasting system that predicts monthly 2026 smartphone demand in Canada for Apple, Samsung, Google and Motorola. Each brand's model is chosen from nine candidates on a 12-month holdout, where the champions for Apple, Samsung and Google beat a same-month-last-year forecast by up to 15%. The forecasts are served in an interactive dashboard.

[![The dashboard on a laptop and a phone, showing monthly phone sales and the 2026 forecast for Apple, Samsung, Google and Motorola](images/dashboard/dashboard.png)](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/)

**[Open the live dashboard](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/)** and see the forecast for each brand, month by month. It runs in the browser, with nothing to install.

## The new dashboard

The dashboard has a new design and more to work with. Click a page to open it.

| [Scenarios](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#scenarios) | [Stock planner](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#planner) |
|---|---|
| [![Scenarios page with a price slider and launch months for each brand](images/dashboard/scenarios.png)](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#scenarios) | [![Stock planner page with market share, safety stock and monthly orders](images/dashboard/stock-planner.png)](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#planner) |
| Move prices by up to 20% either way, pick any launch months, and see how each brand's model responds. | Enter a retailer's share of sales and the phones it already holds. Get monthly orders and safety stock. |

| [Model comparison](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#models) | [How it was built](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#method) |
|---|---|
| [![Model comparison page with a chart and the errors of nine methods](images/dashboard/model-comparison.png)](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#models) | [![How it was built page with numbered steps and a chart of imports and sales](images/dashboard/how-it-was-built.png)](https://rrraiyan.github.io/Canadian-Smartphone-Demand-Forecasting-for-2026/#method) |
| Compare nine methods for each brand, see what the winners add over repeating last year, and read a plain guide to each one. | Follow the project in 12 steps, from Canadian import records to the 2026 forecast. |

Forecasts, scenarios and stock plans download as CSV files.

The [first version](https://canadian-smartphone-demand-forecasting-for-2026-gbq7kezxhapaad.streamlit.app/), built in Streamlit, is still online. Streamlit Community Cloud puts idle apps to sleep, so if you see a "wake up" button, click it and wait for the app to restart.

---

## The 2026 Forecast

![2026 monthly forecast with uncertainty ranges for Apple, Samsung, Google and Motorola](images/business_impact_monthly_risk.png)

*Monthly unit forecast per brand with its uncertainty range, December 2025 (month 0) to November 2026 (month 11), produced by the backend notebook. Samsung (Gaussian Process) and Google (SARIMAX) show 80% intervals from the model; Apple (XGBoost) and Motorola (LightGBM) show a fixed ±15% range, because tree models give no interval of their own.*

---

## Methodology

**Data Collection**
Monthly smartphone import volumes were sourced from Statistics Canada under HS codes 8517.12 and 8517.13, covering January 2011 through October 2025. The models train on a committed snapshot of the processed data (February 2011 to November 2025, 178 months), so every run sees the same numbers. A one-month supply chain lag was applied to convert import data into estimated retail sales. Google Trends search interest was blended in where Granger causality tests confirmed it leads sales, with a statistically derived 1-month lag, to sharpen the seasonal signal. Finally, brand-level market share splits were applied using StatCounter monthly reports. Annual totals were cross-validated against SellCell industry figures using calibration.

**Feature Engineering**
Each model was trained on a feature set including lagged sales values (1-month, 12-month), moving averages (3-month, 12-month) computed from past months only, CPI from the Bank of Canada (projected forward for 2026 from its recent trend), product launch indicators by brand, and seasonal flags for holiday season, back-to-school, and Black Friday periods.

**Model Training & Selection**
Nine candidates were evaluated for each brand independently: SARIMAX, XGBoost, LightGBM, CatBoost, Gaussian Process, Prophet (multivariate), Prophet (univariate), a Caruana-weighted ensemble of the seven, and a seasonal naive baseline (the same month last year). Each trained model was tuned with Optuna (TPE sampler, 50 to 100 trials) on 5-fold walk-forward cross-validation, then scored on a holdout of the last 12 months (December 2024 to November 2025). Cross-validation and holdout forecasts are made recursively, with each month's prediction feeding the next month's lags, exactly as the 2026 forecast is made. Statistical tests that shape model settings use only months before the holdout. Champion models were selected using a weighted score: 60% holdout MAPE, 25% CV MAPE, 15% R². Each champion is then re-tuned on all data, including the holdout year, with the same search before forecasting 2026.

**Forecast Generation**
2026 forecasts are generated recursively: each month's prediction feeds into the next as a lagged feature. All models were trained on log-transformed targets and predictions are inverse-transformed back to unit scale.

---

## Model Performance

Holdout year, December 2024 to November 2025 (positive bias means the model forecast too high):

| Brand | Champion | Holdout MAPE | CV MAPE | Bias | Seasonal naive MAPE | Forecast, Dec 2025 to Nov 2026 (units) |
|-------|----------|-------------|---------|------|---------------------|-----------------------|
| Apple | XGBoost | 15.61% | 17.78% | -5.42% | 15.79% | 7,572,654 |
| Samsung | Gaussian Process | 16.59% | 16.53% | +2.19% | 18.36% | 3,321,582 |
| Google | SARIMAX | 25.82% | 23.09% | +17.88% | 30.27% | 1,800,761 |
| Motorola | LightGBM | 17.09% | 18.29% | -1.78% | 16.82% | 207,938 |

Google is the fastest-moving brand: its annual units rose from 462,000 to 798,000 and then to 1.22 million over the last three years (December to November), so its history offers the least stable pattern and its holdout error is the highest. Its champion still beats the same-month-last-year forecast by 15%. Samsung's and Apple's champions beat it by 10% and 1%. Motorola's is within 2% of it on the holdout and clearly ahead in cross-validation (18.29% against 24.67% MAPE).

### What's new in this version

This release refines the pipeline. The moving-average features are strictly lagged, a seasonal naive baseline joins as the ninth candidate, cross-validation and holdout scoring follow the same recursive method as the 2026 forecast, and every result reproduces from a committed data snapshot. The champions and forecasts above come from a full retrain with these refinements and replace the earlier release's Gaussian Process selections.

---

## Data Sources

| Source | Usage |
|--------|-------|
| Statistics Canada | Monthly smartphone import volumes (HS 8517.12 / 8517.13) |
| StatCounter | Canadian brand-level market share (monthly) |
| SellCell | Annual sales figures for calibration (2011 to 2025) |
| Bank of Canada | Historical CPI |
| Google Trends | Brand search interest (Granger-validated) |

---

## Tech Stack

**Models:** Statsmodels (SARIMAX) · XGBoost · LightGBM · CatBoost · Scikit-learn (Gaussian Process) · Prophet · Ensemble

**Dashboard:** HTML, CSS and JavaScript on GitHub Pages; first version in Streamlit and Plotly

**Optimization:** Optuna · TPE Sampler

---

## Run It Locally

The live dashboard is a static site: open `docs/index.html` in a browser. The steps below run the first version, the Streamlit app. You need Python 3.12 and Git. No API keys or accounts are needed: it loads the trained models saved in `outputs/`.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026.git
cd Canadian-Smartphone-Demand-Forecasting-for-2026
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run streamlit_app.py
```

`py` is the Python launcher that comes with the [python.org installer](https://www.python.org/downloads/windows/). If PowerShell says `py` is not recognized, install Python 3.12 from there, or replace `py -3.12` with the full path to your Python 3.12 `python.exe`.

**macOS / Linux** (on macOS, run `brew install libomp` first; XGBoost and LightGBM need it)

```bash
git clone https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026.git
cd Canadian-Smartphone-Demand-Forecasting-for-2026
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

The dashboard opens at http://localhost:8501. On its first run Streamlit may ask for an email address in the terminal; press Enter to skip it. `requirements.txt` pins exact versions, including scikit-learn 1.7.2, the version the saved models were trained with. It also installs the libraries the backend notebook uses.

## Smoke Test

From the repo root, after the install step above:

```powershell
.venv\Scripts\python -m pytest -q      # Windows
```

```bash
.venv/bin/python -m pytest -q         # macOS / Linux
```

The test loads the saved models, checks that every brand's forecast comes from its trained model and not from the fallback simulation, and runs the dashboard headless in the Baseline and Custom Scenario views (with the inflation slider moved) to check that no error is shown. The CI workflow in `.github/workflows/ci.yml` runs the same test on Windows, macOS and Linux.

## Project Structure

```
docs/                      the live dashboard (static site for GitHub Pages)
streamlit_app.py           the first version of the dashboard
utils.py                   feature engineering and forecast engine (the notebook copies it into outputs/)
Backend Notebook.ipynb     data pipeline, model training and selection, 2026 forecasts
outputs/                   frozen models and data the dashboard loads
*_results.pkl              trained models per model type, reused by the notebook and the ensemble
model_selection.pkl, final_production_models.pkl, forecasts_2026_detailed.pkl
                           champion models, selections and forecasts from the last notebook run
data/raw/                  Statistics Canada import exports (2011 to Oct 2025) and monthly brand market shares
data/processed/            the validated monthly dataset and the final 2026 forecast table
images/                    charts written by the notebook, and dashboard pictures in dashboard/
tests/test_smoke.py        smoke test
```

## Notes

- The `.pkl` files are Python pickles (the ones in `outputs/` are written with dill). Loading a pickle can run code, so only load the files that come with this repo.
- The backend notebook (`Backend Notebook.ipynb`) trains the models and writes the files the app loads. When the `*_results.pkl` files from a previous run are present, as they are in this repo, it reuses those trained models instead of retraining. By default it trains on the committed data snapshot. Setting `REFRESH_DATA = True` in its first cell re-downloads every source and rebuilds the snapshot, which changes the results. A full run from scratch took 5 h 47 min on a 16-core Windows PC. The dashboard and the smoke test do not need the notebook.

## License

MIT. See [LICENSE](LICENSE).
