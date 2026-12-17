# XRP Crypto Forecasting and Trading Strategy

Forecasting XRP/USD prices with Prophet and an LSTM, then using those forecasts to filter MACD and Bollinger-band trading signals in a backtest.

![Strategy comparison](figures/strategy_comparison_equity_curves.png)

## Overview

Crypto prices are noisy, trend hard and change regime often. Indicator-only rules such as MACD crossovers produce many false signals in that kind of market. This project asks a practical question:

> **Does adding a price forecast to a technical-indicator strategy improve risk-adjusted returns on XRP?**

The project has four steps:
1. **Data collection**: OHLCV candles from crypto exchanges (Bitstamp and Kraken through `ccxt`) and from Yahoo Finance (`yfinance`).
2. **Exploratory time-series analysis**: trend and seasonality decomposition, ACF/PACF, moving averages, volatility, and stationarity tests (ADF/KPSS).
3. **Forecasting**: a Prophet baseline and a stacked LSTM trained on hourly OHLC windows.
4. **Strategy backtest**: three long-only strategies, each starting with $10,000, compared on a held-out two-month hourly test window.

## Approach

```mermaid
flowchart LR
    A[ccxt: Bitstamp / Kraken<br/>yfinance: XRP-USD] --> B[Raw OHLCV CSVs]
    B --> C[EDA<br/>decomposition, ACF/PACF,<br/>ADF/KPSS, volatility]
    B --> D[Train/test split<br/>hourly 2024-26 vs Jan-Mar 2026]
    D --> E[Prophet baseline]
    D --> F[LSTM 15-hour window<br/>OHLC to next price]
    F --> G[Strategy layer]
    G --> H1[Standard MACD]
    G --> H2[MACD + LSTM forecast filter]
    G --> H3[Bollinger bands + LSTM gate]
    H1 & H2 & H3 --> I[Backtest: equity curve,<br/>total return, Sharpe, max drawdown]
```

| Strategy | Entry rule | Exit rule |
|---|---|---|
| **Standard MACD** | MACD(12,26) crosses above the 9-period signal line | MACD crosses below the signal line |
| **Integrated forecast (MACD + LSTM)** | Faster MACD(9,16) bullish cross **and** the LSTM forecast confirms upside | Bearish MACD cross |
| **Volatility gated (Bollinger + LSTM)** | Price at or below the lower 20-period Bollinger band **and** the LSTM forecast is bullish | Price above 1.1x the upper band **or** the forecast turns bearish |

## Repository structure

```
xrp-crypto-forecasting-strategy/
├── data/
│   ├── xrp_1h_train_2024_2026.csv      # hourly OHLCV, yfinance (training)
│   ├── xrp_1h_test_2026.csv            # hourly OHLCV, yfinance (backtest window)
│   ├── xrp_daily_2024_2026.csv         # daily OHLCV, yfinance (EDA)
│   ├── xrp_1h_kraken_feb_mar_2026.csv  # hourly OHLCV, Kraken via ccxt
│   └── xrp_15m_bitstamp_2017.csv       # 15-min OHLCV, Bitstamp via ccxt (EDA script input)
├── figures/                            # saved EDA and backtest plots
├── notebooks/
│   └── xrp_forecasting_strategy.ipynb  # end-to-end: data -> EDA -> models -> strategies
├── src/
│   └── timeseries_eda.py               # reusable CLI for time-series EDA and stationarity tests
├── requirements.txt
└── README.md
```

## Data

| File | Source | Interval | Period | Rows | Size |
|---|---|---|---|---|---|
| `xrp_1h_train_2024_2026.csv` | Yahoo Finance `XRP-USD` | 1 h | 2024-03-12 → 2026-03-12 | 17,489 | 1.9 MB |
| `xrp_1h_test_2026.csv` | Yahoo Finance `XRP-USD` | 1 h | 2026-01-12 → 2026-03-12 | 1,417 | 0.15 MB |
| `xrp_daily_2024_2026.csv` | Yahoo Finance `XRP-USD` | 1 d | 2024-03-08 → 2026-02-12 | 707 | 0.07 MB |
| `xrp_1h_kraken_feb_mar_2026.csv` | Kraken (`ccxt`) | 1 h | 2026-02-06 → 2026-03-08 | 721 | 0.05 MB |
| `xrp_15m_bitstamp_2017.csv` | Bitstamp (`ccxt`) | 15 min | 2017-01-01 → 2017-08-10 | 21,300 | 1.3 MB |
| *`xrp_15m_bitstamp_2017_2018.csv` (not committed)* | Bitstamp (`ccxt`) | 15 min | 2017-01-01 → 2019-01-10 | 71,000 | 4.6 MB |

**Schema:** `timestamp`/`Datetime`, `open`, `high`, `low`, `close`, `volume`. The yfinance files are timezone-aware UTC.

**Regenerating the data.** The notebook has the fetch code:
- *Connection to Bitstamp API*: paginates `exchange.fetch_ohlcv("XRP/USD", "15m", since=..., limit=1000)` from 2017-01-01 to 2018-12-31 and writes the full 15-minute history. The first 30% of that history is the committed `xrp_15m_bitstamp_2017.csv`.
- *Connection to Kraken API*: pulls the latest 1-hour candles.
- *Get training / testing data*: `yf.download("XRP-USD", period="2y" | "2mo", interval="1h")`.

Exchange and Yahoo endpoints return a rolling window, so a fresh download covers a later date range than the committed files.

> Note: the hourly train file covers the full two years up to 2026-03-12, so it overlaps the test window. The notebook trains the LSTM on `df[:-1500]`, which leaves out roughly the last two months, and holds out the last 2,000 rows for Prophet.

## Setup

```bash
git clone https://github.com/DhanushRamachandran/xrp-crypto-forecasting-strategy.git
cd xrp-crypto-forecasting-strategy
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Exploratory analysis (CLI):**
```bash
python src/timeseries_eda.py                                   # defaults to the 15-min Bitstamp sample
python src/timeseries_eda.py --file data/xrp_1h_train_2024_2026.csv \
       --timestamp-col Datetime --period 24 --output-dir outputs/eda_1h
```
This writes 14 diagnostic plots (price and moving averages, OHLC panels, distributions, missing-value map, returns and volatility, resampled views, hour/day/month seasonality, ACF/PACF, lag plots, Q-Q plot, additive decomposition, correlation heatmap, differencing views) plus a `summary.txt` with ADF and KPSS results.

**Full pipeline (notebook):** open `notebooks/xrp_forecasting_strategy.ipynb` and run the cells top to bottom. Paths are relative to the `notebooks/` folder.

## Results

### Forecasting models (hourly XRP close)

| Model | Split | MAE ($) | RMSE ($) | R² | MAPE |
|---|---|---|---|---|---|
| Prophet | in-sample | 0.0874 | 0.1282 | 0.983 | 4.98% |
| Prophet | test | 0.1466 | 0.1864 | 0.510 | – |
| LSTM (2×LSTM 35/25 + dropout) | train | 0.0206 | 0.0269 | 0.992 | – |
| LSTM | test | 0.0265 | 0.0335 | 0.982 | – |

Prophet captures the long-run trend but degrades sharply out of sample (test R² 0.51). The sliding-window LSTM tracks one-step-ahead prices much more closely. Out-of-sample and LSTM MAPE values are left out because the notebook's MAPE calculation used mismatched denominators (training targets or scaled targets).

### Strategy backtest (hourly test window, Jan 12 – Mar 12 2026, $10,000 start)

| Strategy | Final value | Total return | Sharpe (annualised) | Max drawdown |
|---|---|---|---|---|
| Standard MACD | $10,053.91 | +0.54% | 0.32 | −17.62% |
| **Integrated forecast (MACD + LSTM)** | **$12,679.95** | **+26.80%** | **4.49** | **−6.90%** |
| Volatility gated (Bollinger + LSTM) | $10,082.86 | +0.83% | 0.32 | −16.24% |

Over this window XRP fell from about $2.08 to about $1.37 per hourly close. Even so, all three strategies finished above starting capital. Using the LSTM forecast as a confirmation filter on MACD crossovers removed most whipsaw trades. The integrated strategy made only a few trades, but it had the best return and Sharpe ratio, and its drawdown was less than half that of the plain MACD strategy.

| | |
|---|---|
| ![Price and volume](figures/price_volume_history.png) | ![Decomposition](figures/time_series_decomposition.png) |
| ![ACF/PACF](figures/acf_pacf_analysis.png) | ![Return distribution](figures/strategy_returns_distribution.png) |

## Tech stack

Python · pandas · NumPy · statsmodels (ADF, KPSS, seasonal decomposition, ACF/PACF) · Prophet · TensorFlow/Keras (LSTM) · scikit-learn · ccxt · yfinance · matplotlib · seaborn

## Limitations and future work

- **Short, single-asset backtest.** The test window is about 1,400 hourly bars on one coin, and the integrated strategy made only a handful of trades. The Sharpe of 4.49 is not statistically robust, so walk-forward validation over several regimes is needed.
- **Scaling leakage and inconsistency.** On the test set the MinMax scaler is refit on test data, and prices are inverse-transformed with a separately fitted `StandardScaler`. Fitting a single scaler on training data only, then refitting, would make the LSTM metrics trustworthy.
- **No transaction costs or slippage.** Exchange fees (about 0.1–0.26% per side) and spread would reduce returns, especially for the higher-turnover MACD strategy.
- **Hand-tuned thresholds.** The forecast-confirmation threshold and the 1.1x upper-band exit were chosen manually. They should be tuned on a validation fold.
- **Next steps:** add exogenous features (BTC returns, volume, funding rates), try volatility models (GARCH) for position sizing, and compare against a buy-and-hold benchmark and probabilistic forecasts.

## Acknowledgements

Final project for **Time Series Analysis and Forecasting**, MS in Applied Data Science, The University of Chicago. Market data from Bitstamp and Kraken (through `ccxt`) and Yahoo Finance (through `yfinance`).
