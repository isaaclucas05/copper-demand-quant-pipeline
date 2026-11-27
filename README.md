# Demand-Side COMEX Copper Quantitative Pipeline (`HG=F`)

An automated, leakage-free quantitative research pipeline and interactive dashboard modeling short- and medium-term directional demand regimes (5-day and 20-day horizons) for COMEX Copper futures.

---

## Architecture & Data Pillars

1. **Market & Cross-Asset Prices (`yfinance`):** COMEX Copper (`HG=F`), Copper Miners ETF (`COPX`), Gold (`GC=F`), Crude Oil (`CL=F`), US Dollar Index (`DX-Y.NYB`), and 10-Year Treasury Yields.
2. **Macroeconomic Liquidity (`FRED`):** US M2 Money Supply (`WM2NS`), Federal Reserve Total Assets (`WALCL`), and US Industrial Production (`INDPRO`).
3. **Institutional Positioning (`CFTC Socrata API`):** Disaggregated Commitments of Traders (Managed Money & Commercial net positioning).
4. **Physical Warehouse Supply (`LME Public Data`):** On-warrant copper stocks (MT) and Cash-to-3M spreads.

---

## Key Engineering Highlights

* **Leakage-Safe Harmonization (`Polars`):** Uses temporal `join_asof` with explicit publication lags (e.g., a 3-day lag on Tuesday CFTC data until Friday release) to eliminate lookahead bias.
* **Stationary Feature Engineering:** Computes Copper/Gold 60D Z-scores, Copper/Oil ratios, Miner lead-lag Z-scores, M2 liquidity growth, RSI-14, and 50D/200D SMA regime distances.
* **Purged Walk-Forward Validation (`LightGBM`):** Evaluates strictly out-of-sample folds with horizon-purged gaps and a 50-day SMA regime filter to block counter-trend signals.
* **Interactive Research Dashboard (`Streamlit`):** Includes live probability readouts with T+5 / T+20 volatility trajectory cones, upstream data lineage inspection, macro/positioning charts, and out-of-sample backtesting.

---

## Repository Structure

```text
copper-quant-pipeline/
├── config/
│   └── settings.py                 # Centralized paths, tickers, and API parameters
├── data/
│   └── processed/
│       └── features_engineered.parquet
├── models_saved/
│   ├── lgb_copper_5d.pkl           # Trained 5-day horizon LightGBM model
│   └── lgb_copper_20d.pkl          # Trained 20-day horizon LightGBM model
├── src/
│   ├── ingestion/                  # Modular feed collectors (yfinance, FRED, CFTC, LME)
│   ├── features/                   # Point-in-time harmonization & feature engineering
│   ├── models/                     # Purged walk-forward CV, training & backtesting
│   └── app.py                      # Streamlit interactive research dashboard
├── main.py                         # End-to-end CLI pipeline orchestrator
├── requirements.txt
└── .env.example
```
## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/isaaclucas05/copper-demand-quant-pipeline.git
cd copper-demand-quant-pipeline

python -m venv .venv

source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate

pip install -r requirements.txt
```
### 2. Configure Environment
```bash
cp .env.example .env
```
Open .env and add your FRED_API_KEY (free from the St. Louis Fed). Note: If left blank, the pipeline automatically falls back to FRED's public CSV endpoints so the codebase runs out-of-the-box without keys.

### 3. Launch the Interactive Dashboard
```bash
streamlit run src/app.py
```

### 4. Run full data ingestion
To pull fresh upstream data (Yahoo Finance, FRED, CFTC, LME), rebuild the harmonized Parquet dataset, and retrain both 5D and 20D walk-forward models from scratch:
```bash
python main.py --retrain
```
(To rebuild features from cached raw Parquet files without hitting external APIs, run python main.py --skip-ingestion)

### 5. Run Standalone Out-of-sample Backtest
To evaluate purged walk-forward directional accuracy and net win rates directly in the terminal:
```bash
python src/models/backtest.py
```