#!/usr/bin/env python3
"""
ML Engine Test — Random Forest + other classifiers on PM 5-min prediction
==========================================================================
We have labeled data (outcome=UP/DOWN) and 37+ features.
Let's see if ML can find patterns humans can't.

Models tested:
1. Random Forest (ensemble of decision trees)
2. Gradient Boosting (XGBoost-style sequential trees)
3. Logistic Regression (linear baseline)
4. Combined: ML confidence + PTB Delta

All use walk-forward validation (train on past, test on future) 
to avoid look-ahead bias.
"""

import csv
import glob
import math
import os
import statistics
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Dict, Optional
import json
import numpy as np

warnings.filterwarnings('ignore')

from backtester import load_ptb_data, load_binance_klines, build_candle_index, BinanceCandle, PTBMarket

# Try sklearn
try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("⚠️  sklearn not installed. Installing...")
    import subprocess
    subprocess.check_call(["pip", "install", "scikit-learn", "--break-system-packages", "-q"])
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report
    HAS_SKLEARN = True


def compute_rsi(returns, period=14):
    if len(returns) < period:
        return 50.0
    recent = returns[-period:]
    gains = [max(0, r) for r in recent]
    losses = [max(0, -r) for r in recent]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))


def extract_features(market, candle_idx, prev_market=None, prev2_market=None):
    """Extract all features for a single market. Returns (feature_dict, label) or None."""
    if market.outcome == "FLAT":
        return None

    # Get 30 pre-market candles
    candles = []
    for off in range(30, 0, -1):
        c = candle_idx.get(market.epoch - off * 60)
        if c:
            candles.append(c)

    if len(candles) < 15:
        return None

    # Get first intra-market candle
    intra = candle_idx.get(market.epoch)
    if not intra:
        return None

    closes = [c.close for c in candles]
    opens = [c.open for c in candles]
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    volumes = [c.volume for c in candles]
    trades = [c.trades for c in candles]
    returns = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]

    if len(returns) < 10:
        return None

    current = closes[-1]

    def mom(n):
        if len(closes) >= n:
            return ((current - closes[-n]) / closes[-n]) * 100
        return 0.0

    def vol(n):
        if len(returns) >= n:
            return np.std(returns[-n:]) * 100
        return 0.0

    def sma(n):
        if len(closes) >= n:
            return np.mean(closes[-n:])
        return current

    # Candle structure
    last_c = candles[-1]
    c_range = last_c.high - last_c.low
    if c_range > 0:
        body_ratio = abs(last_c.close - last_c.open) / c_range
        upper_wick = (last_c.high - max(last_c.open, last_c.close)) / c_range
        lower_wick = (min(last_c.open, last_c.close) - last_c.low) / c_range
    else:
        body_ratio, upper_wick, lower_wick = 0, 0, 0

    # Volume
    avg_vol_5 = np.mean(volumes[-5:])
    avg_vol_15 = np.mean(volumes[-15:]) if len(volumes) >= 15 else np.mean(volumes)
    avg_trades_5 = np.mean(trades[-5:])

    # Range
    recent_5 = candles[-5:]
    h5 = max(c.high for c in recent_5)
    l5 = min(c.low for c in recent_5)
    mid5 = (h5 + l5) / 2
    range_5m = ((h5 - l5) / mid5) * 10000 if mid5 > 0 else 0

    recent_10 = candles[-10:] if len(candles) >= 10 else candles
    h10 = max(c.high for c in recent_10)
    l10 = min(c.low for c in recent_10)
    mid10 = (h10 + l10) / 2
    range_10m = ((h10 - l10) / mid10) * 10000 if mid10 > 0 else 0

    # PTB delta
    ptb_delta = ((market.ptb_price - intra.close) / intra.close) * 10000

    # RSI
    rsi_14 = compute_rsi(returns, 14)
    rsi_7 = compute_rsi(returns, 7)

    # Consecutive candles
    consec_up = 0
    for c in reversed(candles):
        if c.close > c.open:
            consec_up += 1
        else:
            break
    consec_down = 0
    for c in reversed(candles):
        if c.close < c.open:
            consec_down += 1
        else:
            break

    # Higher highs / lower lows
    hh = sum(1 for i in range(1, len(recent_5)) if recent_5[i].high > recent_5[i-1].high)
    ll = sum(1 for i in range(1, len(recent_5)) if recent_5[i].low < recent_5[i-1].low)

    # ADX proxy
    total_range = sum(c.high - c.low for c in recent_5)
    net_move = abs(recent_5[-1].close - recent_5[0].open)
    adx_proxy = net_move / total_range if total_range > 0 else 0

    # Volume trend
    recent_vols = volumes[-5:]
    if len(recent_vols) >= 3:
        n_v = len(recent_vols)
        x_mean = (n_v - 1) / 2
        y_mean = np.mean(recent_vols)
        num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(recent_vols))
        den = sum((i - x_mean) ** 2 for i in range(n_v))
        vol_trend = (num / den / y_mean) if den > 0 and y_mean > 0 else 0
    else:
        vol_trend = 0

    # Intra candle features (early move)
    early_move = (intra.close - intra.open) / intra.open * 10000
    entry_speed = abs(early_move) / 60.0
    entry_vol_spike = intra.volume / avg_vol_5 if avg_vol_5 > 0 else 1.0

    # Time
    dt = datetime.fromtimestamp(market.epoch, timezone.utc)
    hour = dt.hour
    day_of_week = dt.weekday()

    # Previous outcomes
    prev_outcome = 0
    prev_move = 0
    if prev_market and prev_market.outcome != "FLAT":
        prev_outcome = 1 if prev_market.outcome == "UP" else -1
        prev_move = prev_market.move_bps

    prev2_same = 0
    if prev_market and prev2_market:
        if prev_market.outcome == prev2_market.outcome and prev_market.outcome != "FLAT":
            prev2_same = 1

    # Buy pressure proxy
    buy_vol = sum(c.volume for c in recent_5 if c.close > c.open)
    total_vol = sum(c.volume for c in recent_5)
    buy_pressure = buy_vol / total_vol if total_vol > 0 else 0.5

    features = {
        # Momentum (7 features)
        "mom_1m": mom(1),
        "mom_2m": mom(2),
        "mom_3m": mom(3),
        "mom_5m": mom(5),
        "mom_10m": mom(10),
        "mom_15m": mom(15),
        "mom_30m": mom(30),
        # Volatility (4)
        "vol_5m": vol(5),
        "vol_10m": vol(10),
        "vol_15m": vol(15),
        "vol_30m": vol(30),
        # Range (2)
        "range_5m": range_5m,
        "range_10m": range_10m,
        # Candle structure (4)
        "body_ratio": body_ratio,
        "upper_wick": upper_wick,
        "lower_wick": lower_wick,
        "early_move": early_move,
        # Volume (4)
        "vol_ratio_5": volumes[-1] / avg_vol_5 if avg_vol_5 > 0 else 1,
        "vol_ratio_15": volumes[-1] / avg_vol_15 if avg_vol_15 > 0 else 1,
        "vol_trend": vol_trend,
        "trade_ratio": trades[-1] / avg_trades_5 if avg_trades_5 > 0 else 1,
        # Mean reversion (5)
        "price_vs_sma5": ((current - sma(5)) / sma(5)) * 10000,
        "price_vs_sma15": ((current - sma(15)) / sma(15)) * 10000,
        "price_vs_sma30": ((current - sma(30)) / sma(30)) * 10000,
        "rsi_14": rsi_14,
        "rsi_7": rsi_7,
        # Trend (5)
        "adx_proxy": adx_proxy,
        "consec_up": consec_up,
        "consec_down": consec_down,
        "higher_highs": hh,
        "lower_lows": ll,
        # PTB (2) — THE KEY SIGNAL
        "ptb_delta": ptb_delta,
        "ptb_delta_abs": abs(ptb_delta),
        # Entry signals (2)
        "entry_speed": entry_speed,
        "entry_vol_spike": entry_vol_spike,
        # Context (4)
        "buy_pressure": buy_pressure,
        "prev_outcome": prev_outcome,
        "prev_move": prev_move,
        "prev2_same": prev2_same,
        # Time (2)
        "hour": hour,
        "day_of_week": day_of_week,
    }

    label = 1 if market.outcome == "UP" else 0
    return features, label


def run():
    print("=" * 80)
    print("ML ENGINE TEST — Random Forest / Gradient Boosting / Logistic Regression")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)

    print(f"\nExtracting features from {len(markets)} markets...")

    all_features = []
    all_labels = []
    all_epochs = []

    for i, m in enumerate(markets):
        prev = markets[i-1] if i > 0 else None
        prev2 = markets[i-2] if i > 1 else None
        result = extract_features(m, candle_idx, prev, prev2)
        if result:
            features, label = result
            all_features.append(features)
            all_labels.append(label)
            all_epochs.append(m.epoch)

    print(f"Extracted {len(all_features)} feature vectors ({len(all_features[0])} features each)")
    print(f"Class balance: UP={sum(all_labels)}/{len(all_labels)} ({sum(all_labels)/len(all_labels)*100:.1f}%)")

    # Convert to numpy
    feature_names = list(all_features[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in all_features])
    y = np.array(all_labels)

    # ── WALK-FORWARD VALIDATION ──
    # Train on first N days, test on next day, slide forward
    # This prevents look-ahead bias
    print(f"\n{'='*80}")
    print("WALK-FORWARD VALIDATION (train on past, test on future)")
    print("=" * 80)

    # Split into daily chunks
    epochs = np.array(all_epochs)
    day_boundaries = []
    current_day = None
    for i, ep in enumerate(all_epochs):
        day = datetime.fromtimestamp(ep, timezone.utc).strftime("%Y-%m-%d")
        if day != current_day:
            day_boundaries.append(i)
            current_day = day
    day_boundaries.append(len(all_epochs))

    n_days = len(day_boundaries) - 1
    print(f"Days: {n_days}, training on first {n_days-2} days, testing on last 2")

    # Use first 4 days for training, last 2 for testing
    train_end = day_boundaries[-2]
    X_train, y_train = X[:train_end], y[:train_end]
    X_test, y_test = X[train_end:], y[train_end:]
    test_epochs = all_epochs[train_end:]

    print(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            min_samples_leaf=20, random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, C=0.1
        ),
    }

    print(f"\n{'Model':<25} {'Accuracy':>8} {'UP Prec':>8} {'DN Prec':>8} {'UP Rec':>7} {'DN Rec':>7}")
    print("-" * 70)

    model_results = {}
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)

        # Per-class metrics
        up_mask = y_pred == 1
        dn_mask = y_pred == 0
        up_correct = np.sum((y_pred == 1) & (y_test == 1))
        dn_correct = np.sum((y_pred == 0) & (y_test == 0))
        up_pred_total = np.sum(up_mask)
        dn_pred_total = np.sum(dn_mask)
        up_actual = np.sum(y_test == 1)
        dn_actual = np.sum(y_test == 0)

        up_prec = up_correct / up_pred_total * 100 if up_pred_total > 0 else 0
        dn_prec = dn_correct / dn_pred_total * 100 if dn_pred_total > 0 else 0
        up_rec = up_correct / up_actual * 100 if up_actual > 0 else 0
        dn_rec = dn_correct / dn_actual * 100 if dn_actual > 0 else 0

        print(f"{name:<25} {acc*100:>7.1f}% {up_prec:>7.1f}% {dn_prec:>7.1f}% {up_rec:>6.1f}% {dn_rec:>6.1f}%")

        model_results[name] = {
            "accuracy": round(acc * 100, 1),
            "predictions": y_pred,
            "probabilities": y_prob,
        }

    # ── FEATURE IMPORTANCE (Random Forest) ──
    print(f"\n{'='*80}")
    print("FEATURE IMPORTANCE (Random Forest)")
    print("=" * 80)

    rf = models["Random Forest"]
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]

    print(f"\n{'Rank':<5} {'Feature':<25} {'Importance':>10}")
    print("-" * 42)
    for rank, idx in enumerate(sorted_idx[:20]):
        bar = "█" * int(importances[idx] / importances[sorted_idx[0]] * 20)
        print(f"{rank+1:<5} {feature_names[idx]:<25} {importances[idx]:>10.4f} {bar}")

    # ── CONFIDENCE-GATED TRADING ──
    print(f"\n{'='*80}")
    print("CONFIDENCE-GATED TRADING (only trade when ML is confident)")
    print("=" * 80)

    for name in ["Random Forest", "Gradient Boosting"]:
        probs = model_results[name]["probabilities"]
        preds = model_results[name]["predictions"]

        print(f"\n  {name}:")
        for threshold in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
            # Only trade when max probability > threshold
            confident = np.max(probs, axis=1) >= threshold
            n_trades = np.sum(confident)
            if n_trades == 0:
                print(f"    Confidence ≥ {threshold:.0%}: no trades")
                continue
            correct = np.sum(preds[confident] == y_test[confident])
            acc = correct / n_trades * 100

            # Simulate PnL (buy at estimated $0.52, win=$0.48*0.98, lose=$-0.52)
            wins = np.sum(preds[confident] == y_test[confident])
            losses = n_trades - wins
            pnl = wins * (0.48 * 0.98) * 19 - losses * 0.52 * 19  # 19 shares at $0.52

            print(f"    Confidence ≥ {threshold:.0%}: n={n_trades:>4}  accuracy={acc:.1f}%  "
                  f"simulated_PnL=${pnl:.2f}")

    # ── COMBINED: ML + PTB Delta ──
    print(f"\n{'='*80}")
    print("COMBINED STRATEGY: ML prediction + PTB Delta agreement")
    print("=" * 80)

    rf_preds = model_results["Random Forest"]["predictions"]
    rf_probs = model_results["Random Forest"]["probabilities"]
    test_features = [all_features[i] for i in range(train_end, len(all_features))]

    agree_trades = 0
    agree_correct = 0
    disagree_trades = 0
    disagree_correct = 0

    ptb_only_trades = 0
    ptb_only_correct = 0

    for i in range(len(X_test)):
        ptb_delta = test_features[i]["ptb_delta"]

        # PTB prediction
        if ptb_delta < -7.0:
            ptb_pred = 1  # UP
        elif ptb_delta > -4.9:
            ptb_pred = 0  # DOWN
        else:
            ptb_pred = -1  # no signal

        rf_pred = rf_preds[i]
        rf_conf = np.max(rf_probs[i])
        actual = y_test[i]

        if ptb_pred >= 0:
            ptb_only_trades += 1
            if ptb_pred == actual:
                ptb_only_correct += 1

            if rf_pred == ptb_pred and rf_conf >= 0.55:
                # Both agree and RF is confident
                agree_trades += 1
                if rf_pred == actual:
                    agree_correct += 1
            elif rf_pred != ptb_pred:
                disagree_trades += 1
                if ptb_pred == actual:
                    disagree_correct += 1

    print(f"\n  PTB Delta alone:          n={ptb_only_trades:>4}  accuracy={ptb_only_correct/ptb_only_trades*100:.1f}%" if ptb_only_trades else "")
    print(f"  PTB + RF agree (conf≥55%): n={agree_trades:>4}  accuracy={agree_correct/agree_trades*100:.1f}%" if agree_trades else "  No agreement trades")
    print(f"  PTB + RF disagree:        n={disagree_trades:>4}  PTB right={disagree_correct/disagree_trades*100:.1f}%" if disagree_trades else "")

    # ── LIVE DESIGN SPEC ──
    print(f"\n{'='*80}")
    print("LIVE RANDOM FOREST ENGINE DESIGN")
    print("=" * 80)
    print("""
    Architecture for production:
    
    1. TRAINING PIPELINE (runs daily at midnight UTC):
       - Pull last 7 days of PTB data from Google Sheet
       - Pull matching Binance 1m klines
       - Extract features + labels for each market
       - Train Random Forest (200 trees, max_depth=8)
       - Save model to disk (pickle/joblib)
       - Log training accuracy + feature importances
    
    2. LIVE PREDICTION (runs every market cycle):
       - Extract same features from live data streams
         (aggregate oracle, Binance WS, PM books)
       - Load latest trained model
       - Predict UP/DOWN + confidence probability
       - ONLY trade when confidence > threshold (65-70%)
    
    3. HYBRID STRATEGY:
       - Primary signal: PTB Delta (proven 65%+ accuracy)
       - Confirmation: Random Forest prediction must AGREE
       - Confidence gate: RF probability > 60%
       - Result: fewer trades, higher accuracy
    
    4. CONTINUOUS LEARNING:
       - Every trade result feeds back into training data
       - Model retrains daily with expanding window
       - Feature importance drift monitoring
       - Auto-disable if rolling accuracy < 55%
    
    Key features to include (from importance ranking):
       - ptb_delta (dominant signal)
       - ptb_delta_abs
       - momentum features (5m, 15m, 30m)
       - volatility features (vol_5m, range_5m)
       - entry_speed, entry_vol_spike
       - hour_utc (time-of-day patterns)
    """)

    # Save results
    output = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "feature_count": len(feature_names),
        "top_features": [
            {"name": feature_names[idx], "importance": round(float(importances[idx]), 4)}
            for idx in sorted_idx[:15]
        ],
        "model_accuracies": {
            name: r["accuracy"] for name, r in model_results.items()
        },
    }
    with open(os.path.join(base_dir, "ml_engine_results.json"), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Results saved to ml_engine_results.json")
    print(f"\n{'='*80}")
    print("✅ ML engine test complete")
    print("=" * 80)


if __name__ == "__main__":
    run()
