#!/usr/bin/env python3
"""
Fetch historical 1m candles from Coinbase + Kraken + Bitstamp (USD pairs)
to create aggregate oracle data matching the live bot's median(CB, KR, BS).
"""

import csv
import json
import os
import time
from datetime import datetime, timezone, timedelta
import urllib.request

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def fetch_coinbase_candles(start_ts, end_ts):
    """Fetch BTC-USD 1m candles from Coinbase."""
    candles = []
    current = start_ts
    
    while current < end_ts:
        chunk_end = min(current + 300 * 60, end_ts)  # max 300 candles per request
        start_iso = datetime.fromtimestamp(current, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = datetime.fromtimestamp(chunk_end, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        
        url = f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=60&start={start_iso}&end={end_iso}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PM-Backtester/1.0"})
            resp = urllib.request.urlopen(req, timeout=10)
            data = json.loads(resp.read())
            # Coinbase format: [timestamp, low, high, open, close, volume]
            for row in data:
                candles.append({
                    "ts": int(row[0]),
                    "open": float(row[3]),
                    "high": float(row[2]),
                    "low": float(row[1]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                })
        except Exception as e:
            print(f"  Coinbase error at {start_iso}: {e}")
        
        current = chunk_end
        time.sleep(0.3)  # rate limit
    
    return candles


def fetch_kraken_candles(start_ts, end_ts):
    """Fetch XBTUSD 1m candles from Kraken."""
    candles = []
    current = start_ts
    
    while current < end_ts:
        url = f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1&since={current}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PM-Backtester/1.0"})
            resp = urllib.request.urlopen(req, timeout=10)
            data = json.loads(resp.read())
            
            if "result" in data:
                for key in data["result"]:
                    if key == "last":
                        continue
                    for row in data["result"][key]:
                        ts = int(row[0])
                        if ts >= end_ts:
                            break
                        candles.append({
                            "ts": ts,
                            "open": float(row[1]),
                            "high": float(row[2]),
                            "low": float(row[3]),
                            "close": float(row[4]),
                            "volume": float(row[6]),
                        })
                    break
        except Exception as e:
            print(f"  Kraken error at {current}: {e}")
        
        if candles:
            current = candles[-1]["ts"] + 60
        else:
            current += 720 * 60
        
        time.sleep(0.5)  # rate limit
    
    return candles


def fetch_bitstamp_candles(start_ts, end_ts):
    """Fetch BTC/USD 1m candles from Bitstamp."""
    candles = []
    current = start_ts
    
    while current < end_ts:
        chunk_end = min(current + 1000 * 60, end_ts)
        url = f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=60&limit=1000&start={current}&end={chunk_end}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PM-Backtester/1.0"})
            resp = urllib.request.urlopen(req, timeout=10)
            data = json.loads(resp.read())
            
            if "data" in data and "ohlc" in data["data"]:
                for row in data["data"]["ohlc"]:
                    candles.append({
                        "ts": int(row["timestamp"]),
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": float(row["volume"]),
                    })
        except Exception as e:
            print(f"  Bitstamp error at {current}: {e}")
        
        current = chunk_end
        time.sleep(0.3)
    
    return candles


def build_aggregate(coinbase, kraken, bitstamp):
    """Build median aggregate from three sources, indexed by timestamp."""
    # Index each source by timestamp
    cb_idx = {c["ts"]: c["close"] for c in coinbase}
    kr_idx = {c["ts"]: c["close"] for c in kraken}
    bs_idx = {c["ts"]: c["close"] for c in bitstamp}
    
    # Get all timestamps
    all_ts = sorted(set(list(cb_idx.keys()) + list(kr_idx.keys()) + list(bs_idx.keys())))
    
    aggregate = {}
    for ts in all_ts:
        prices = []
        if ts in cb_idx:
            prices.append(cb_idx[ts])
        if ts in kr_idx:
            prices.append(kr_idx[ts])
        if ts in bs_idx:
            prices.append(bs_idx[ts])
        
        if len(prices) >= 2:
            # Median of available prices
            prices.sort()
            if len(prices) == 3:
                median = prices[1]
            else:
                median = sum(prices) / len(prices)
            aggregate[ts] = {
                "median": median,
                "sources": len(prices),
                "cb": cb_idx.get(ts),
                "kr": kr_idx.get(ts),
                "bs": bs_idx.get(ts),
            }
    
    return aggregate


def main():
    # Date range matching our PTB data: March 24-30
    start = int(datetime(2026, 3, 24, 0, 0, tzinfo=timezone.utc).timestamp())
    end = int(datetime(2026, 3, 30, 7, 0, tzinfo=timezone.utc).timestamp())
    
    print(f"Fetching 1m candles from {datetime.fromtimestamp(start, timezone.utc)} to {datetime.fromtimestamp(end, timezone.utc)}")
    
    print(f"\n📦 Fetching Coinbase BTC-USD...")
    cb = fetch_coinbase_candles(start, end)
    print(f"  Got {len(cb)} candles")
    
    print(f"\n📦 Fetching Kraken XBTUSD...")
    kr = fetch_kraken_candles(start, end)
    print(f"  Got {len(kr)} candles")
    
    print(f"\n📦 Fetching Bitstamp BTC/USD...")
    bs = fetch_bitstamp_candles(start, end)
    print(f"  Got {len(bs)} candles")
    
    print(f"\n📦 Building aggregate oracle...")
    agg = build_aggregate(cb, kr, bs)
    print(f"  Got {len(agg)} aggregate timestamps")
    
    # Save everything
    output = {
        "coinbase_count": len(cb),
        "kraken_count": len(kr),
        "bitstamp_count": len(bs),
        "aggregate_count": len(agg),
    }
    
    # Save aggregate as CSV for easy loading
    csv_path = os.path.join(OUTPUT_DIR, "aggregate_oracle_data.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "median_price", "sources", "coinbase", "kraken", "bitstamp"])
        for ts in sorted(agg.keys()):
            d = agg[ts]
            writer.writerow([ts, d["median"], d["sources"],
                           d.get("cb", ""), d.get("kr", ""), d.get("bs", "")])
    
    print(f"\n✅ Saved {len(agg)} rows to {csv_path}")
    
    # Quick comparison with Binance
    from backtester import load_binance_klines, build_candle_index
    binance = load_binance_klines(os.path.join(OUTPUT_DIR, "binance_data"))
    bin_idx = build_candle_index(binance)
    
    deltas = []
    for ts in sorted(agg.keys())[:100]:
        bc = bin_idx.get(ts)
        if bc:
            delta = agg[ts]["median"] - bc.close
            deltas.append(delta)
    
    if deltas:
        import statistics
        print(f"\n📊 Aggregate vs Binance comparison (first 100 timestamps):")
        print(f"  Mean delta: ${statistics.mean(deltas):.2f}")
        print(f"  Median delta: ${statistics.median(deltas):.2f}")
        print(f"  Stdev: ${statistics.stdev(deltas):.2f}")
        print(f"  Agg > Binance: {sum(1 for d in deltas if d > 0)}/{len(deltas)}")


if __name__ == "__main__":
    main()
