# Canadian Smartphone Market Demand Forecast 2026

[![CI](https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026/actions/workflows/ci.yml)

A machine learning forecasting system that predicts 2026 smartphone demand in Canada across Apple, Samsung, Google, and Motorola. Built with an 8-model evaluation pipeline and deployed as an interactive web dashboard.

**[🚀 Live Dashboard](https://canadian-smartphone-demand-forecasting-for-2026-gbq7kezxhapaad.streamlit.app/)**

The hosted app runs on Streamlit Community Cloud, which puts idle apps to sleep. If you see a "wake up" button, click it and wait for the app to restart.

![2026 monthly forecast with confidence intervals for Apple, Samsung, Google and Motorola](images/business_impact_monthly_risk.png)

*Monthly unit forecast per brand with confidence intervals, December 2025 (month 0) to November 2026 (month 11), produced by the backend notebook.*

---

## What It Does

The dashboard forecasts monthly smartphone unit demand for all four major Canadian brands across 2026. Users can view baseline AI forecasts, run custom scenarios by adjusting inflation rates and product launch calendars, and explore model performance, business risk metrics, and operational recommendations — all powered by live AI inference.

---

## Methodology

**Data Collection**
Monthly smartphone import volumes were sourced from Statistics Canada under HS codes 8517.12 and 8517.13, covering January 2011 through November 2025. A one-month supply chain lag was applied to convert import data into estimated retail sales. Google Trends data was also taken, Granger causality validated and incorporated with import data (with a statistically derived 1-month lag) to gain better seasonality signal. Finally, brand-level market share splits were applied using StatCounter monthly reports. Annual totals were cross-validated against SellCell industry figures using calibration.

**Feature Engineering**
Each model was trained on a feature set including lagged sales values (1-month, 12-month), moving averages (3-month, 6-month), CPI inflation from the Bank of Canada and OECD projections, product launch indicators by brand, and seasonal flags for holiday season, back-to-school, and Black Friday periods. Google Trends search interest was incorporated where Granger causality testing confirmed predictive significance.

**Model Training & Selection**
Eight model types were evaluated for each brand independently: SARIMAX, XGBoost, LightGBM, CatBoost, Gaussian Process, Prophet (multivariate), Prophet (univariate), and a Caruana-weighted Ensemble of all seven. Each model was tuned using Optuna with TPE sampling over 50–100 trials. Validation used 5-fold walk-forward cross-validation to respect time ordering, followed by a final holdout evaluation on the last 12 months of data. Champion models were selected using a weighted score: 60% holdout MAPE, 25% CV MAPE, 15% R².

**Forecast Generation**
2026 forecasts are generated iteratively — each month's prediction feeds into the next as a lagged feature, simulating real-world recursive forecasting. All models were trained on log-transformed targets and predictions are inverse-transformed back to unit scale.

---

## Model Performance

| Brand | Model | Holdout MAPE | Bias |
|-------|-------|-------------|------|
| Apple | GP | 15.34% | +5.93% |
| Samsung | GP | 17.19% | +7.48% |
| Google | GP | 20.41% | -5.39% |
| Motorola | GP | 15.43% | +0.37% |

---

## Data Sources

| Source | Usage |
|--------|-------|
| Statistics Canada | Monthly smartphone import volumes (HS 8517.12 / 8517.13) |
| StatCounter | Canadian brand-level market share (monthly) |
| SellCell | Annual sales figures for calibration (2011–2025) |
| Bank of Canada / OECD | Historical and projected CPI |
| Google Trends | Brand search interest (Granger-validated) |

---

## Tech Stack

**Models:** Statsmodels (SARIMAX) · XGBoost · LightGBM · CatBoost · Scikit-learn (Gaussian Process) · Prophet · Ensemble

**Dashboard:** Streamlit · Plotly

**Optimization:** Optuna · TPE Sampler

---

## Run It Locally

You need Python 3.12 and Git. No API keys or accounts are needed to run the dashboard: it loads the trained models saved in `outputs/`.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rrraiyan/Canadian-Smartphone-Demand-Forecasting-for-2026.git
cd Canadian-Smartphone-Demand-Forecasting-for-2026
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run streamlit_app.py
```

**macOS / Linux**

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
streamlit_app.py           the dashboard
utils.py                   feature engineering and forecast engine (the notebook copies it into outputs/)
Backend Notebook.ipynb     data pipeline, model training and selection, 2026 forecasts
outputs/                   frozen models and data the dashboard loads
*_results.pkl              trained models per model type, reused by the notebook and the ensemble
model_selection.pkl, final_production_models.pkl, forecasts_2026_detailed.pkl
                           champion models, selections and forecasts from the last notebook run
data/raw/                  Statistics Canada import exports (2011 to Oct 2025) and monthly brand market shares
data/processed/            the validated monthly dataset and the final 2026 forecast table
images/                    charts written by the notebook
tests/test_smoke.py        smoke test
```

## Notes

- The `.pkl` files are Python pickles (the ones in `outputs/` are written with dill). Loading a pickle can run code, so only load the files that come with this repo.
- The backend notebook (`Backend Notebook.ipynb`) trains the models and writes the files the app loads. When the `*_results.pkl` files from a previous run are present, as they are in this repo, it reuses those trained models instead of retraining. It downloads fresh data from the internet each time it runs, so its forecasts can differ from the committed ones; the dashboard and the smoke test do not need it.

## License

MIT. See [LICENSE](LICENSE).
