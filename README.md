# Regime Discovery and Next-Regime Classification in BTC/ETH Markets

Unsupervised market-regime discovery and supervised next-regime prediction on
daily BTC and ETH data, followed by a regime-conditioned strategy backtest.

## Overview

The pipeline runs in three stages:

1. **Regime Discovery (Unsupervised)** — latent market regimes are constructed
   from historical features using **K-Means** and a **Gaussian Hidden Markov
   Model (HMM)**, rather than hand-defined regimes.
2. **Next-Regime Classification (Supervised)** — given features at time *t*,
   predict the regime at *t+1* using **Logistic Regression**, **Random Forest**,
   **XGBoost**, and a **PyTorch neural network**, with time-series
   cross-validation.
3. **Regime-Conditioned Strategy Evaluation** — test whether simple momentum and
   mean-reversion strategies behave differently across regimes (using both true
   and predicted labels), including a Carver-style regime-weighted portfolio vs.
   buy-and-hold.

## Data

Daily OHLCV for **BTC-USD** and **ETH-USD** (2015-09-01 to 2026-03-31), sourced
from CryptoCompare's free public API with a `yfinance` fallback. The CSVs are
included in the repo so the notebook runs out of the box:

- `btc_usd_daily.csv`, `eth_usd_daily.csv` — daily data used by the notebook
- `btc_usd_hourly.csv` — higher-frequency BTC data

## Methods & Evaluation

- **Clustering:** K-Means, Gaussian HMM
- **Classification:** Logistic Regression, Random Forest, XGBoost, MLP (PyTorch)
- **Metrics:** balanced accuracy, macro-F1, confusion matrices

## Getting Started

```bash
# (recommended) create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook RAUFI_Amirhossein.ipynb
```

## Repository Structure

```
.
├── RAUFI_Amirhossein.ipynb   # main analysis notebook
├── btc_usd_daily.csv
├── btc_usd_hourly.csv
├── eth_usd_daily.csv
├── requirements.txt
└── README.md
```

## Author

Amirhossein Raufi
