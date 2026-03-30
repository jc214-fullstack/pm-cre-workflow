#!/usr/bin/env python3
"""
V10 ML Engine — Retested with Aggregate Oracle (CB/KR/BS median)
instead of Binance USDT. This matches the live bot's actual data source.
"""

import csv
import math
import os
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict
import json
import numpy as np

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from backtester import load_ptb_data, load_binance_klines, build_candle_index, BinanceCandle

# Import the tracker and feature extraction
from engine_v10_ml import TradeTracker, compute_rsi


def load_aggregate_data(path: str) -> Dict[int, float]:
    """Load aggregate oracle median prices indexed by timestamp."""
    data = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row["timestamp"])
            price = float(row["median_price"])
            data[ts] = price
    return data


def extract_features_aggregate(market, agg_idx, binance_idx, prev_market=None, prev2_market=None, prev3_market=None):
    """Extract features using aggregate oracle instead of Binance for PTB delta."""
    if market.outcome == "FLAT":
        return None

    # We still use Binance candles for momentum/vol/structure features
    # But PTB delta uses aggregate oracle (matching live bot)
    candles = []
    for off in range(30, 0, -1):
        c = binance_idx.get(market.epoch - off * 60)
        if c:
            candles.append(c)

    if len(candles) < 15:
        return None

    intra = binance_idx.get(market.epoch)
    intra_2 = binance_idx.get(market.epoch + 60)
    if not intra:
        return None

    # Get aggregate price at market open
    agg_price = agg_idx.get(market.epoch)
    if not agg_price:
        # Try nearby timestamps
        for offset in [-60, 60, -120, 120]:
            agg_price = agg_idx.get(market.epoch + offset)
            if agg_price:
                break
    if not agg_price:
        return None

    closes = [c.close for c in candles]
    volumes = [c.volume for c in candles]
    trades_list = [c.trades for c in candles]
    returns = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]

    if len(returns) < 10:
        return None

    current = closes[-1]

    # ── PTB vs AGGREGATE (the key change) ──
    ptb_agg_delta = ((market.ptb_price - agg_price) / agg_price) * 10000
    ptb_agg_delta_abs = abs(ptb_agg_delta)

    # Also keep PTB vs Binance for comparison
    ptb_bin_delta = ((market.ptb_price - intra.close) / intra.close) * 10000

    # Aggregate vs Binance spread (USDT premium indicator)
    agg_bin_spread = ((agg_price - intra.close) / intra.close) * 10000

    # PTB quintile based on aggregate delta
    if ptb_agg_delta < -6.0:
        ptb_q = 1
    elif ptb_agg_delta < -3.5:
        ptb_q = 2
    elif ptb_agg_delta < -1.0:
        ptb_q = 3
    elif ptb_agg_delta < 2.0:
        ptb_q = 4
    else:
        ptb_q = 5

    # ── Early Microstructure ──
    early_move = (intra.close - intra.open) / intra.open * 10000
    early_abs = abs(early_move)
    entry_speed = early_abs / 60.0
    avg_vol_5 = np.mean(volumes[-5:])
    entry_vol_spike = intra.volume / avg_vol_5 if avg_vol_5 > 0 else 1.0

    intra_range = intra.high - intra.low
    entry_body = abs(intra.close - intra.open) / intra_range if intra_range > 0 else 0

    if intra_2:
        second_move = (intra_2.close - intra_2.open) / intra_2.open * 10000
        second_confirms = 1 if (early_move > 0 and second_move > 0) or (early_move < 0 and second_move < 0) else 0
        second_vol_spike = intra_2.volume / avg_vol_5 if avg_vol_5 > 0 else 1.0
    else:
        second_move = 0
        second_confirms = 0
        second_vol_spike = 1.0

    # ── Momentum ──
    def mom(n):
        if len(closes) >= n:
            return ((current - closes[-n]) / closes[-n]) * 100
        return 0.0

    mom_1m = mom(1)
    mom_5m = mom(5)
    mom_15m = mom(15)
    mom_30m = mom(30)

    if len(returns) >= 6:
        recent_3 = [abs(r) for r in returns[-3:]]
        prior_3 = [abs(r) for r in returns[-6:-3]]
        mom_accel = np.mean(recent_3) / np.mean(prior_3) if np.mean(prior_3) > 0 else 1.0
    else:
        mom_accel = 1.0

    sma5 = np.mean(closes[-5:])
    sma15 = np.mean(closes[-15:]) if len(closes) >= 15 else np.mean(closes)
    price_vs_sma5 = ((current - sma5) / sma5) * 10000
    price_vs_sma15 = ((current - sma15) / sma15) * 10000

    pos_returns = sum(1 for r in returns[-5:] if r > 0)
    direction_consistency = pos_returns / 5.0

    # ── Volatility ──
    vol_5m = np.std(returns[-5:]) * 100
    vol_15m = np.std(returns[-15:]) * 100 if len(returns) >= 15 else vol_5m

    recent_5 = candles[-5:]
    h5 = max(c.high for c in recent_5)
    l5 = min(c.low for c in recent_5)
    mid5 = (h5 + l5) / 2
    range_5m = ((h5 - l5) / mid5) * 10000 if mid5 > 0 else 0

    vol_ratio = vol_5m / vol_15m if vol_15m > 0 else 1.0

    trs = []
    for i, c in enumerate(recent_5):
        tr = c.high - c.low
        if i > 0:
            tr = max(tr, abs(c.high - recent_5[i-1].close), abs(c.low - recent_5[i-1].close))
        trs.append(tr)
    atr = np.mean(trs)

    # ── Microstructure ──
    vol_ratio_5 = volumes[-1] / avg_vol_5 if avg_vol_5 > 0 else 1
    avg_vol_15 = np.mean(volumes[-15:]) if len(volumes) >= 15 else np.mean(volumes)
    vol_ratio_15 = volumes[-1] / avg_vol_15 if avg_vol_15 > 0 else 1

    recent_vols = volumes[-5:]
    n_v = len(recent_vols)
    x_mean = (n_v - 1) / 2
    y_mean = np.mean(recent_vols)
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(recent_vols))
    den = sum((i - x_mean) ** 2 for i in range(n_v))
    vol_trend = (num / den / y_mean) if den > 0 and y_mean > 0 else 0

    buy_vol = sum(c.volume for c in recent_5 if c.close > c.open)
    total_vol = sum(c.volume for c in recent_5)
    buy_pressure = buy_vol / total_vol if total_vol > 0 else 0.5

    rsi_14 = compute_rsi(returns, 14)
    rsi_7 = compute_rsi(returns, 7)

    avg_trades_5 = np.mean(trades_list[-5:])
    trade_ratio = trades_list[-1] / avg_trades_5 if avg_trades_5 > 0 else 1

    dt = datetime.fromtimestamp(market.epoch, timezone.utc)
    hour = dt.hour
    is_us = 1 if 13 <= hour <= 21 else 0

    # Previous markets
    prev_outcome = 0
    prev_move = 0
    if prev_market and prev_market.outcome != "FLAT":
        prev_outcome = 1 if prev_market.outcome == "UP" else -1
        prev_move = prev_market.move_bps

    streak = 0
    if prev_market and prev2_market:
        if prev_market.outcome == prev2_market.outcome and prev_market.outcome != "FLAT":
            streak = 2
            if prev3_market and prev3_market.outcome == prev_market.outcome:
                streak = 3

    # Interactions using AGGREGATE delta
    ptb_early_agree = 1 if (ptb_agg_delta < -4 and early_move > 0) or (ptb_agg_delta > 0 and early_move < 0) else 0
    ptb_early_strength = ptb_agg_delta_abs * early_abs / 100
    speed_vol = entry_speed * entry_vol_spike

    features = {
        # Layer 1: PTB vs AGGREGATE (not Binance)
        "ptb_agg_delta": ptb_agg_delta,
        "ptb_agg_delta_abs": ptb_agg_delta_abs,
        "ptb_quintile": ptb_q,
        "agg_bin_spread": agg_bin_spread,
        # Layer 2: Early Microstructure
        "early_move": early_move,
        "early_abs": early_abs,
        "entry_speed": entry_speed,
        "entry_vol_spike": entry_vol_spike,
        "entry_body": entry_body,
        "second_confirms": second_confirms,
        "second_vol_spike": second_vol_spike,
        # Layer 3: Momentum
        "mom_1m": mom_1m,
        "mom_5m": mom_5m,
        "mom_15m": mom_15m,
        "mom_30m": mom_30m,
        "mom_accel": mom_accel,
        "price_vs_sma5": price_vs_sma5,
        "price_vs_sma15": price_vs_sma15,
        "direction_consistency": direction_consistency,
        # Layer 4: Volatility
        "vol_5m": vol_5m,
        "vol_15m": vol_15m,
        "range_5m": range_5m,
        "vol_ratio": vol_ratio,
        "atr": atr,
        # Layer 5: Microstructure
        "vol_ratio_5": vol_ratio_5,
        "vol_ratio_15": vol_ratio_15,
        "vol_trend": vol_trend,
        "buy_pressure": buy_pressure,
        "rsi_14": rsi_14,
        "rsi_7": rsi_7,
        "trade_ratio": trade_ratio,
        "hour": hour,
        # Context
        "prev_outcome": prev_outcome,
        "prev_move": prev_move,
        "streak": streak,
        "is_us": is_us,
        # Interactions (using aggregate delta)
        "ptb_early_agree": ptb_early_agree,
        "ptb_early_strength": ptb_early_strength,
        "speed_vol": speed_vol,
    }

    label = 1 if market.outcome == "UP" else 0
    return features, label, market


def run():
    print("=" * 80)
    print("V10 ML — AGGREGATE ORACLE (CB/KR/BS median) vs BINANCE")
    print("Testing if the signal survives when using USD pairs instead of USDT")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)
    agg_idx = load_aggregate_data(os.path.join(base_dir, "aggregate_oracle_data.csv"))

    print(f"\nLoaded: {len(markets)} markets, {len(candles)} Binance candles, {len(agg_idx)} aggregate prices")

    # ── First: compare PTB delta distributions ──
    print(f"\n{'='*80}")
    print("PTB DELTA COMPARISON: Aggregate vs Binance")
    print("=" * 80)

    agg_deltas = []
    bin_deltas = []
    for m in markets:
        agg_p = agg_idx.get(m.epoch)
        bin_c = candle_idx.get(m.epoch)
        if agg_p and bin_c:
            agg_d = ((m.ptb_price - agg_p) / agg_p) * 10000
            bin_d = ((m.ptb_price - bin_c.close) / bin_c.close) * 10000
            agg_deltas.append(agg_d)
            bin_deltas.append(bin_d)

    if agg_deltas:
        import statistics
        print(f"\n  PTB vs Aggregate (USD pairs):")
        print(f"    Mean delta: {statistics.mean(agg_deltas):.2f} bps")
        print(f"    Median: {statistics.median(agg_deltas):.2f} bps")
        print(f"    Stdev: {statistics.stdev(agg_deltas):.2f} bps")
        print(f"    PTB above agg: {sum(1 for d in agg_deltas if d > 0)/len(agg_deltas)*100:.1f}%")

        print(f"\n  PTB vs Binance (USDT pair):")
        print(f"    Mean delta: {statistics.mean(bin_deltas):.2f} bps")
        print(f"    Median: {statistics.median(bin_deltas):.2f} bps")
        print(f"    Stdev: {statistics.stdev(bin_deltas):.2f} bps")
        print(f"    PTB above bin: {sum(1 for d in bin_deltas if d > 0)/len(bin_deltas)*100:.1f}%")

        print(f"\n  Key insight: Binance delta is {statistics.mean(bin_deltas) - statistics.mean(agg_deltas):.2f} bps "
              f"more negative due to USDT premium")

    # ── Extract features with aggregate oracle ──
    print(f"\n{'='*80}")
    print("EXTRACTING FEATURES WITH AGGREGATE ORACLE")
    print("=" * 80)

    all_data = []
    for i, m in enumerate(markets):
        prev = markets[i-1] if i > 0 else None
        prev2 = markets[i-2] if i > 1 else None
        prev3 = markets[i-3] if i > 2 else None
        result = extract_features_aggregate(m, agg_idx, candle_idx, prev, prev2, prev3)
        if result:
            all_data.append(result)

    print(f"Extracted {len(all_data)} samples with {len(all_data[0][0])} features")

    feature_names = list(all_data[0][0].keys())
    X = np.array([[d[0][name] for name in feature_names] for d in all_data])
    y = np.array([d[1] for d in all_data])
    market_objs = [d[2] for d in all_data]

    # ── Walk-forward backtest ──
    day_indices = defaultdict(list)
    for i, d in enumerate(all_data):
        day = datetime.fromtimestamp(d[2].epoch, timezone.utc).strftime("%Y-%m-%d")
        day_indices[day].append(i)

    days = sorted(day_indices.keys())

    print(f"\n{'='*80}")
    print("WALK-FORWARD RESULTS")
    print("=" * 80)

    tiers = {
        "AGG STANDARD ≥62%": (0.62, TradeTracker()),
        "AGG SELECTIVE ≥70%": (0.70, TradeTracker()),
        "AGG SNIPER ≥78%": (0.78, TradeTracker()),
        "AGG PTB_ONLY": (0.00, TradeTracker()),
    }

    for test_day_idx in range(2, len(days)):
        test_day = days[test_day_idx]
        train_idx = []
        for d in days[:test_day_idx]:
            train_idx.extend(day_indices[d])
        test_idx = day_indices[test_day]

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        test_features = [all_data[i][0] for i in test_idx]
        test_markets_day = [market_objs[i] for i in test_idx]

        rf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=-1)
        gb = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, min_samples_leaf=15, random_state=42)

        rf.fit(X_train, y_train)
        gb.fit(X_train, y_train)

        rf_probs = rf.predict_proba(X_test)
        gb_probs = gb.predict_proba(X_test)
        ensemble_probs = (rf_probs + gb_probs) / 2.0

        std_trades = 0
        std_wins = 0

        for i in range(len(X_test)):
            ens_prob = ensemble_probs[i]
            ens_pred = np.argmax(ens_prob)
            ens_conf = np.max(ens_prob)
            outcome = "UP" if y_test[i] == 1 else "DOWN"
            epoch = test_markets_day[i].epoch
            ptb_agg_delta = test_features[i]["ptb_agg_delta"]

            ask = min(0.60, 0.50 + (ens_conf - 0.50) * 0.3) if ens_conf > 0.65 else 0.52

            for tier_name, (threshold, tracker) in tiers.items():
                if "PTB_ONLY" in tier_name:
                    # Adjusted thresholds for aggregate (smaller deltas than Binance)
                    if ptb_agg_delta < -4.0:
                        tracker.record(epoch, 1, 0.65, outcome, 0.52)
                    elif ptb_agg_delta > 1.0:
                        tracker.record(epoch, 0, 0.65, outcome, 0.52)
                    continue

                if ens_conf >= threshold:
                    tracker.record(epoch, ens_pred, ens_conf, outcome, ask)

            if ens_conf >= 0.62:
                std_trades += 1
                if ("UP" if ens_pred == 1 else "DOWN") == outcome:
                    std_wins += 1

        wr = std_wins / std_trades * 100 if std_trades > 0 else 0
        print(f"  Day {test_day}: train={len(X_train)}, test={len(X_test)}, trades={std_trades}, WR={wr:.1f}%")

        if test_day_idx == len(days) - 1:
            importances = rf.feature_importances_
            sorted_idx = np.argsort(importances)[::-1]
            print(f"\n  Feature importance (final model):")
            for rank in range(min(10, len(feature_names))):
                idx = sorted_idx[rank]
                print(f"    {rank+1}. {feature_names[idx]:<25} {importances[idx]:.4f}")

    # ── FINAL COMPARISON ──
    print(f"\n{'='*80}")
    print("FINAL RESULTS — AGGREGATE ORACLE")
    print("=" * 80)

    print(f"\n  {'Strategy':<25} {'Entries':>7} {'W':>4} {'L':>4} {'W/L':>10} {'WR%':>6} "
          f"{'PnL':>9} {'PF':>5} {'Sharpe':>7} {'MaxDD':>6} {'Return':>8}")
    print(f"  {'-'*98}")

    for tier_name in tiers:
        tracker = tiers[tier_name][1]
        s = tracker.summary()
        if s["total_entries"] == 0:
            print(f"  {tier_name:<25} — no trades —")
            continue
        print(f"  {tier_name:<25} {s['total_entries']:>7} {s['wins']:>4} {s['losses']:>4} "
              f"{s['wins']}/{s['losses']:<6} {s['win_rate']:>5.1f}% ${s['total_pnl']:>8.2f} "
              f"{s['profit_factor']:>4.2f} {s['sharpe']:>6.2f} {s['max_drawdown']:>5.1f}% "
              f"{s['return_pct']:>+7.1f}%")

    # Detailed for standard
    for tier_name in ["AGG STANDARD ≥62%", "AGG SNIPER ≥78%", "AGG PTB_ONLY"]:
        tiers[tier_name][1].print_summary(f"{tier_name}")

    # Save
    output = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "data_source": "aggregate_oracle_median(CB,KR,BS)",
        "results": {},
    }
    for tier_name in tiers:
        tracker = tiers[tier_name][1]
        if tracker.trades:
            output["results"][tier_name] = tracker.summary()

    with open(os.path.join(base_dir, "v10_aggregate_results.json"), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Results saved to v10_aggregate_results.json")
    print(f"\n{'='*80}")
    print("✅ Aggregate oracle backtest complete")
    print("=" * 80)


if __name__ == "__main__":
    run()
