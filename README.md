# PM Backtesting Framework

Backtesting and signal analysis framework for BTC prediction markets using multi-source oracle data.

## Overview

This framework tests trading strategies for 5-minute BTC Up/Down prediction markets by combining multiple data sources:

- **Chainlink/PTB Oracle** — market resolution price source
- **Aggregate Oracle** — median(Coinbase, Kraken, Bitstamp) USD spot price
- **Exchange Microstructure** — 1m candles, volume, trade flow

The core insight: the relationship between Chainlink's reported price and real-time spot prices from USD exchanges contains predictive signal for market outcomes.

## Components

| File | Purpose |
|------|---------|
| `backtester.py` | Base data loading, regime classification, fair value CDF model |
| `signal_analysis.py` | Comprehensive 37-variable signal ranking with quintile analysis |
| `momentum_continuation.py` | Intra-market price path analysis |
| `engine_showdown.py` | Head-to-head comparison of multiple trading engines |
| `real_engine_backtest.py` | Production engine simulation (V6D, V7.2, V8, V9) |
| `ml_engine_test.py` | Random Forest + Gradient Boosting ML classifiers |
| `engine_v10_ml.py` | Multi-source ML ensemble with walk-forward validation |
| `engine_v10_aggregate.py` | V10 retested with aggregate oracle (USD pairs) |
| `fetch_aggregate_data.py` | Historical data fetcher for Coinbase, Kraken, Bitstamp |

## Data Sources

- **PTB Data**: Google Sheets scraper capturing Chainlink resolution prices every 5 minutes
- **Binance**: 1m BTCUSDT klines from `data.binance.vision`
- **Aggregate**: Real-time median of Coinbase BTC-USD, Kraken XBTUSD, Bitstamp BTC/USD

## Key Findings

- PTB-vs-spot delta is the dominant predictive signal (correlation -0.331, p<0.0001)
- Aggregate oracle (USD pairs) outperforms Binance (USDT) as reference — removes USDT premium noise
- ML ensemble achieves 72.9% accuracy at standard tier, 81.3% at sniper tier (walk-forward validated)
- BTC 5-minute markets are slightly mean-reverting (44.5% autocorrelation)

## CRE Integration

This workflow is designed to leverage Chainlink Data Streams for:
1. Real-time Chainlink benchmark + bid/ask/LWBA data as primary signal source
2. Sub-second price updates for entry timing optimization
3. Volume and liquidity metrics from Chainlink's aggregated feed

## Requirements

```
python >= 3.10
scipy
scikit-learn
numpy
```

## Usage

```bash
# Run full backtest
python backtester.py

# Signal analysis
python signal_analysis.py

# ML engine test
python engine_v10_aggregate.py
```
