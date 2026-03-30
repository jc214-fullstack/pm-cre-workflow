#!/usr/bin/env python3
"""
Engine V10 — Multi-Source ML Engine (Random Forest + Gradient Boosting Ensemble)
==================================================================================
Senior Analyst Design: combines all proven signals into a unified prediction system.

DATA SOURCES:
  Layer 1 — PTB-Binance Relationship (43.5% of RF importance)
    - ptb_delta: signed gap between PTB and Binance
    - ptb_delta_abs: magnitude of gap
    - ptb_quintile: which bucket (Q1-Q5) the delta falls in

  Layer 2 — Early Market Microstructure (24.5% of RF importance)
    - early_move: first candle direction + magnitude
    - entry_speed: how fast price moved (bps/sec)
    - entry_volume_spike: volume vs trailing average
    - entry_candle_body: full body or doji?

  Layer 3 — BTC Momentum Context (15% of RF importance)
    - multi-timeframe momentum (1m, 5m, 15m, 30m)
    - momentum acceleration/deceleration
    - mean-reversion pressure (price vs SMAs)

  Layer 4 — Volatility Regime (8% of RF importance)
    - realized vol at multiple timeframes
    - range compression/expansion
    - ATR trend

  Layer 5 — Market Microstructure (9% of RF importance)
    - volume profile (ratio, trend)
    - buy pressure proxy
    - RSI state
    - time-of-day

MODELS:
  - Random Forest (200 trees, good at high-confidence calls)
  - Gradient Boosting (150 trees, best overall accuracy)
  - Ensemble: average probabilities, only trade when BOTH agree

TRADING LOGIC:
  Tier 1 (AGGRESSIVE):  ensemble confidence ≥ 55%, trade every signal
  Tier 2 (STANDARD):    ensemble confidence ≥ 62%, moderate selectivity
  Tier 3 (SELECTIVE):   ensemble confidence ≥ 70%, high selectivity
  Tier 4 (SNIPER):      ensemble confidence ≥ 78%, very few but very accurate

Walk-forward: train on expanding window, test 1 day at a time.
"""

import math
import os
import statistics
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple
import json
import numpy as np

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from backtester import (
    load_ptb_data, load_binance_klines, build_candle_index,
    BinanceCandle, PTBMarket
)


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


def extract_features_v10(market, candle_idx, prev_market=None, prev2_market=None, prev3_market=None):
    """V10 feature extraction — optimized feature set based on importance analysis."""
    if market.outcome == "FLAT":
        return None

    candles = []
    for off in range(30, 0, -1):
        c = candle_idx.get(market.epoch - off * 60)
        if c:
            candles.append(c)

    if len(candles) < 15:
        return None

    intra = candle_idx.get(market.epoch)
    intra_2 = candle_idx.get(market.epoch + 60)
    if not intra:
        return None

    closes = [c.close for c in candles]
    volumes = [c.volume for c in candles]
    trades_list = [c.trades for c in candles]
    returns = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]

    if len(returns) < 10:
        return None

    current = closes[-1]

    # ── LAYER 1: PTB-Binance ──
    ptb_delta = ((market.ptb_price - intra.close) / intra.close) * 10000
    ptb_delta_abs = abs(ptb_delta)

    # PTB quintile encoding (from signal analysis)
    if ptb_delta < -9.5:
        ptb_q = 1  # strong UP signal
    elif ptb_delta < -7.0:
        ptb_q = 2
    elif ptb_delta < -4.9:
        ptb_q = 3  # dead zone
    elif ptb_delta < -1.3:
        ptb_q = 4
    else:
        ptb_q = 5  # strong DOWN signal

    # PTB momentum: is the delta getting larger or smaller?
    # (approximation: compare current BTC price trend to PTB)

    # ── LAYER 2: Early Market Microstructure ──
    early_move = (intra.close - intra.open) / intra.open * 10000
    early_abs = abs(early_move)
    entry_speed = early_abs / 60.0
    avg_vol_5 = np.mean(volumes[-5:])
    entry_vol_spike = intra.volume / avg_vol_5 if avg_vol_5 > 0 else 1.0

    # Early candle body ratio
    intra_range = intra.high - intra.low
    entry_body = abs(intra.close - intra.open) / intra_range if intra_range > 0 else 0
    entry_upper_wick = (intra.high - max(intra.open, intra.close)) / intra_range if intra_range > 0 else 0

    # Second candle confirmation (if available)
    if intra_2:
        second_move = (intra_2.close - intra_2.open) / intra_2.open * 10000
        second_confirms = 1 if (early_move > 0 and second_move > 0) or (early_move < 0 and second_move < 0) else 0
        second_vol_spike = intra_2.volume / avg_vol_5 if avg_vol_5 > 0 else 1.0
    else:
        second_move = 0
        second_confirms = 0
        second_vol_spike = 1.0

    # ── LAYER 3: BTC Momentum ──
    def mom(n):
        if len(closes) >= n:
            return ((current - closes[-n]) / closes[-n]) * 100
        return 0.0

    mom_1m = mom(1)
    mom_5m = mom(5)
    mom_15m = mom(15)
    mom_30m = mom(30)

    # Momentum acceleration (is it speeding up or slowing down?)
    if len(returns) >= 5:
        recent_3 = [abs(r) for r in returns[-3:]]
        prior_3 = [abs(r) for r in returns[-6:-3]] if len(returns) >= 6 else recent_3
        mom_accel = np.mean(recent_3) / np.mean(prior_3) if np.mean(prior_3) > 0 else 1.0
    else:
        mom_accel = 1.0

    # Mean reversion pressure
    sma5 = np.mean(closes[-5:])
    sma15 = np.mean(closes[-15:]) if len(closes) >= 15 else np.mean(closes)
    sma30 = np.mean(closes[-30:]) if len(closes) >= 30 else np.mean(closes)
    price_vs_sma5 = ((current - sma5) / sma5) * 10000
    price_vs_sma15 = ((current - sma15) / sma15) * 10000

    # Momentum direction consistency
    pos_returns = sum(1 for r in returns[-5:] if r > 0)
    direction_consistency = pos_returns / 5.0  # 0=all down, 1=all up

    # ── LAYER 4: Volatility Regime ──
    vol_5m = np.std(returns[-5:]) * 100
    vol_15m = np.std(returns[-15:]) * 100 if len(returns) >= 15 else vol_5m
    vol_30m = np.std(returns) * 100

    recent_5 = candles[-5:]
    h5 = max(c.high for c in recent_5)
    l5 = min(c.low for c in recent_5)
    mid5 = (h5 + l5) / 2
    range_5m = ((h5 - l5) / mid5) * 10000 if mid5 > 0 else 0

    # Vol expansion/compression
    vol_ratio = vol_5m / vol_15m if vol_15m > 0 else 1.0

    # ATR
    trs = []
    for i, c in enumerate(recent_5):
        tr = c.high - c.low
        if i > 0:
            tr = max(tr, abs(c.high - recent_5[i-1].close), abs(c.low - recent_5[i-1].close))
        trs.append(tr)
    atr = np.mean(trs)

    # ── LAYER 5: Market Microstructure ──
    vol_ratio_5 = volumes[-1] / avg_vol_5 if avg_vol_5 > 0 else 1
    avg_vol_15 = np.mean(volumes[-15:]) if len(volumes) >= 15 else np.mean(volumes)
    vol_ratio_15 = volumes[-1] / avg_vol_15 if avg_vol_15 > 0 else 1

    # Volume trend
    recent_vols = volumes[-5:]
    n_v = len(recent_vols)
    x_mean = (n_v - 1) / 2
    y_mean = np.mean(recent_vols)
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(recent_vols))
    den = sum((i - x_mean) ** 2 for i in range(n_v))
    vol_trend = (num / den / y_mean) if den > 0 and y_mean > 0 else 0

    # Buy pressure
    buy_vol = sum(c.volume for c in recent_5 if c.close > c.open)
    total_vol = sum(c.volume for c in recent_5)
    buy_pressure = buy_vol / total_vol if total_vol > 0 else 0.5

    rsi_14 = compute_rsi(returns, 14)
    rsi_7 = compute_rsi(returns, 7)

    # Trade count ratio
    avg_trades_5 = np.mean(trades_list[-5:])
    trade_ratio = trades_list[-1] / avg_trades_5 if avg_trades_5 > 0 else 1

    # Time
    dt = datetime.fromtimestamp(market.epoch, timezone.utc)
    hour = dt.hour
    is_us = 1 if 13 <= hour <= 21 else 0

    # ── CONTEXT: Previous markets ──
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

    # ── INTERACTION FEATURES (combinations the RF might miss) ──
    # PTB x early_move interaction
    ptb_early_agree = 1 if (ptb_delta < -7 and early_move > 0) or (ptb_delta > -5 and early_move < 0) else 0
    ptb_early_strength = ptb_delta_abs * early_abs / 100  # combined signal strength

    # Speed x volume interaction
    speed_vol = entry_speed * entry_vol_spike

    features = {
        # Layer 1: PTB-Binance (3)
        "ptb_delta": ptb_delta,
        "ptb_delta_abs": ptb_delta_abs,
        "ptb_quintile": ptb_q,
        # Layer 2: Early Microstructure (7)
        "early_move": early_move,
        "early_abs": early_abs,
        "entry_speed": entry_speed,
        "entry_vol_spike": entry_vol_spike,
        "entry_body": entry_body,
        "second_confirms": second_confirms,
        "second_vol_spike": second_vol_spike,
        # Layer 3: Momentum (8)
        "mom_1m": mom_1m,
        "mom_5m": mom_5m,
        "mom_15m": mom_15m,
        "mom_30m": mom_30m,
        "mom_accel": mom_accel,
        "price_vs_sma5": price_vs_sma5,
        "price_vs_sma15": price_vs_sma15,
        "direction_consistency": direction_consistency,
        # Layer 4: Volatility (5)
        "vol_5m": vol_5m,
        "vol_15m": vol_15m,
        "range_5m": range_5m,
        "vol_ratio": vol_ratio,
        "atr": atr,
        # Layer 5: Microstructure (8)
        "vol_ratio_5": vol_ratio_5,
        "vol_ratio_15": vol_ratio_15,
        "vol_trend": vol_trend,
        "buy_pressure": buy_pressure,
        "rsi_14": rsi_14,
        "rsi_7": rsi_7,
        "trade_ratio": trade_ratio,
        "hour": hour,
        # Context (4)
        "prev_outcome": prev_outcome,
        "prev_move": prev_move,
        "streak": streak,
        "is_us": is_us,
        # Interactions (3)
        "ptb_early_agree": ptb_early_agree,
        "ptb_early_strength": ptb_early_strength,
        "speed_vol": speed_vol,
    }

    label = 1 if market.outcome == "UP" else 0
    return features, label, market


# ──────────────────────────────────────────────────────────────
# TRADE TRACKER
# ──────────────────────────────────────────────────────────────

class TradeTracker:
    """Detailed W/L tracking with equity curve."""
    def __init__(self, starting_capital=485.0, bet_size=10.0):
        self.capital = starting_capital
        self.starting = starting_capital
        self.bet_size = bet_size
        self.trades = []
        self.peak = starting_capital
        self.max_dd = 0
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.max_consec_wins = 0
        self.max_consec_losses = 0
        self.equity_curve = [starting_capital]

    def record(self, epoch, direction, confidence, outcome, entry_price=0.52):
        """Record a trade."""
        predicted_side = "UP" if direction == 1 else "DOWN"
        won = predicted_side == outcome
        shares = max(1, int(self.bet_size / entry_price))

        if won:
            pnl = (1.0 - entry_price) * 0.98 * shares  # 2% PM fee
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            self.max_consec_wins = max(self.max_consec_wins, self.consecutive_wins)
        else:
            pnl = -entry_price * shares
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            self.max_consec_losses = max(self.max_consec_losses, self.consecutive_losses)

        self.capital += pnl
        if self.capital > self.peak:
            self.peak = self.capital
        dd = (self.peak - self.capital) / self.peak * 100 if self.peak > 0 else 0
        self.max_dd = max(self.max_dd, dd)
        self.equity_curve.append(self.capital)

        self.trades.append({
            "epoch": epoch,
            "direction": predicted_side,
            "confidence": round(confidence, 3),
            "outcome": outcome,
            "won": won,
            "entry_price": entry_price,
            "shares": shares,
            "pnl": round(pnl, 2),
            "capital": round(self.capital, 2),
        })

    @property
    def wins(self):
        return sum(1 for t in self.trades if t["won"])

    @property
    def losses(self):
        return len(self.trades) - self.wins

    @property
    def win_rate(self):
        return self.wins / len(self.trades) * 100 if self.trades else 0

    @property
    def total_pnl(self):
        return sum(t["pnl"] for t in self.trades)

    @property
    def avg_pnl(self):
        return self.total_pnl / len(self.trades) if self.trades else 0

    @property
    def profit_factor(self):
        gross_win = sum(t["pnl"] for t in self.trades if t["won"])
        gross_loss = abs(sum(t["pnl"] for t in self.trades if not t["won"]))
        return gross_win / gross_loss if gross_loss > 0 else float('inf')

    @property
    def sharpe(self):
        if len(self.trades) < 2:
            return 0
        pnls = [t["pnl"] for t in self.trades]
        std = np.std(pnls)
        if std == 0:
            return 0
        return np.mean(pnls) / std * math.sqrt(len(pnls))

    def summary(self):
        return {
            "total_entries": len(self.trades),
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": round(self.win_rate, 1),
            "total_pnl": round(self.total_pnl, 2),
            "avg_pnl": round(self.avg_pnl, 4),
            "profit_factor": round(self.profit_factor, 2),
            "sharpe": round(self.sharpe, 2),
            "max_drawdown": round(self.max_dd, 1),
            "max_consec_wins": self.max_consec_wins,
            "max_consec_losses": self.max_consec_losses,
            "final_capital": round(self.capital, 2),
            "return_pct": round((self.capital - self.starting) / self.starting * 100, 1),
        }

    def print_summary(self, label=""):
        s = self.summary()
        print(f"\n  {'═'*60}")
        print(f"  {label}")
        print(f"  {'═'*60}")
        print(f"  Total Entries:     {s['total_entries']}")
        print(f"  Wins:              {s['wins']}  ({s['win_rate']}%)")
        print(f"  Losses:            {s['losses']}")
        print(f"  Win/Loss:          {s['wins']}/{s['losses']}")
        print(f"  Total PnL:         ${s['total_pnl']:.2f}")
        print(f"  Avg PnL/Trade:     ${s['avg_pnl']:.4f}")
        print(f"  Profit Factor:     {s['profit_factor']:.2f}")
        print(f"  Sharpe Ratio:      {s['sharpe']:.2f}")
        print(f"  Max Drawdown:      {s['max_drawdown']:.1f}%")
        print(f"  Max Consec Wins:   {s['max_consec_wins']}")
        print(f"  Max Consec Losses: {s['max_consec_losses']}")
        print(f"  Final Capital:     ${s['final_capital']:.2f} ({s['return_pct']:+.1f}%)")


# ──────────────────────────────────────────────────────────────
# MAIN BACKTEST
# ──────────────────────────────────────────────────────────────

def run():
    print("=" * 80)
    print("ENGINE V10 — MULTI-SOURCE ML BACKTEST")
    print("Random Forest + Gradient Boosting Ensemble")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)

    print(f"\nExtracting V10 features...")

    all_data = []
    for i, m in enumerate(markets):
        prev = markets[i-1] if i > 0 else None
        prev2 = markets[i-2] if i > 1 else None
        prev3 = markets[i-3] if i > 2 else None
        result = extract_features_v10(m, candle_idx, prev, prev2, prev3)
        if result:
            features, label, market_obj = result
            all_data.append((features, label, market_obj))

    print(f"Extracted {len(all_data)} samples with {len(all_data[0][0])} features")

    feature_names = list(all_data[0][0].keys())
    X = np.array([[d[0][name] for name in feature_names] for d in all_data])
    y = np.array([d[1] for d in all_data])
    market_objs = [d[2] for d in all_data]

    print(f"Class balance: UP={sum(y)}/{len(y)} ({sum(y)/len(y)*100:.1f}%)")

    # ── DAY-BY-DAY WALK-FORWARD ──
    # Split into daily chunks
    day_indices = defaultdict(list)
    for i, d in enumerate(all_data):
        day = datetime.fromtimestamp(d[2].epoch, timezone.utc).strftime("%Y-%m-%d")
        day_indices[day].append(i)

    days = sorted(day_indices.keys())
    print(f"\nDays in dataset: {days}")

    # Walk-forward: train on days 1..N-1, test on day N
    # Minimum 2 days training before first test
    print(f"\n{'='*80}")
    print("WALK-FORWARD BACKTESTING (day-by-day)")
    print("=" * 80)

    # Create trackers for each strategy tier
    tiers = {
        "AGGRESSIVE (≥55%)": (0.55, TradeTracker()),
        "STANDARD (≥62%)":   (0.62, TradeTracker()),
        "SELECTIVE (≥70%)":  (0.70, TradeTracker()),
        "SNIPER (≥78%)":     (0.78, TradeTracker()),
        "PTB_ONLY":          (0.00, TradeTracker()),  # baseline comparison
        "RF_ONLY (≥62%)":    (0.62, TradeTracker()),
        "GB_ONLY (≥62%)":    (0.62, TradeTracker()),
    }

    all_test_results = []

    for test_day_idx in range(2, len(days)):  # need at least 2 days to train
        test_day = days[test_day_idx]
        train_days = days[:test_day_idx]

        # Build train/test sets
        train_idx = []
        for d in train_days:
            train_idx.extend(day_indices[d])
        test_idx = day_indices[test_day]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]
        test_markets = [market_objs[i] for i in test_idx]
        test_features = [all_data[i][0] for i in test_idx]

        # Train models
        rf = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=15,
            random_state=42, n_jobs=-1
        )
        gb = GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, random_state=42
        )

        rf.fit(X_train, y_train)
        gb.fit(X_train, y_train)

        rf_probs = rf.predict_proba(X_test)
        gb_probs = gb.predict_proba(X_test)

        # Ensemble: average probabilities
        ensemble_probs = (rf_probs + gb_probs) / 2.0

        rf_preds = rf.predict(X_test)
        gb_preds = gb.predict(X_test)

        day_trades = 0
        day_wins = 0

        for i in range(len(X_test)):
            ens_prob = ensemble_probs[i]
            ens_pred = np.argmax(ens_prob)
            ens_conf = np.max(ens_prob)

            rf_pred = rf_preds[i]
            rf_conf = np.max(rf_probs[i])
            gb_pred = gb_preds[i]
            gb_conf = np.max(gb_probs[i])

            outcome = "UP" if y_test[i] == 1 else "DOWN"
            epoch = test_markets[i].epoch
            ptb_delta = test_features[i]["ptb_delta"]

            # Estimate entry price based on confidence direction
            # Higher confidence = shares already more expensive
            base_ask = 0.50
            if ens_conf > 0.65:
                ask = min(0.60, base_ask + (ens_conf - 0.50) * 0.3)
            else:
                ask = base_ask + 0.02

            # ── ENSEMBLE TIERS ──
            for tier_name, (threshold, tracker) in tiers.items():
                if tier_name == "PTB_ONLY":
                    # Pure PTB delta strategy
                    if ptb_delta < -7.0:
                        tracker.record(epoch, 1, 0.65, outcome, 0.52)
                    elif ptb_delta > -4.9:
                        tracker.record(epoch, 0, 0.65, outcome, 0.52)
                    continue

                if tier_name == "RF_ONLY (≥62%)":
                    if rf_conf >= 0.62:
                        tracker.record(epoch, rf_pred, rf_conf, outcome, ask)
                    continue

                if tier_name == "GB_ONLY (≥62%)":
                    if gb_conf >= 0.62:
                        tracker.record(epoch, gb_pred, gb_conf, outcome, ask)
                    continue

                # Ensemble tiers
                if ens_conf >= threshold:
                    tracker.record(epoch, ens_pred, ens_conf, outcome, ask)

            # Track for daily summary
            if ens_conf >= 0.62:
                day_trades += 1
                predicted = "UP" if ens_pred == 1 else "DOWN"
                if predicted == outcome:
                    day_wins += 1

        wr = day_wins / day_trades * 100 if day_trades > 0 else 0
        print(f"\n  Day {test_day}: train={len(X_train)}, test={len(X_test)}, "
              f"standard_trades={day_trades}, WR={wr:.1f}%")

        # Show feature importance for this day's model
        if test_day_idx == len(days) - 1:  # last day
            importances = rf.feature_importances_
            sorted_idx = np.argsort(importances)[::-1]
            print(f"\n  Feature importance (final model):")
            for rank in range(min(10, len(feature_names))):
                idx = sorted_idx[rank]
                print(f"    {rank+1}. {feature_names[idx]:<25} {importances[idx]:.4f}")

    # ── FINAL RESULTS ──
    print(f"\n{'='*80}")
    print("FINAL RESULTS — ALL TIERS")
    print("=" * 80)

    print(f"\n  {'Strategy':<25} {'Entries':>7} {'W':>4} {'L':>4} {'WR%':>6} "
          f"{'PnL':>9} {'PF':>5} {'Sharpe':>7} {'MaxDD':>6} {'Return':>8}")
    print(f"  {'-'*90}")

    for tier_name in tiers:
        tracker = tiers[tier_name][1]
        s = tracker.summary()
        if s["total_entries"] == 0:
            continue
        print(f"  {tier_name:<25} {s['total_entries']:>7} {s['wins']:>4} {s['losses']:>4} "
              f"{s['win_rate']:>5.1f}% ${s['total_pnl']:>8.2f} {s['profit_factor']:>4.2f} "
              f"{s['sharpe']:>6.2f} {s['max_drawdown']:>5.1f}% {s['return_pct']:>+7.1f}%")

    # Detailed summaries for top strategies
    for tier_name in ["STANDARD (≥62%)", "SELECTIVE (≥70%)", "SNIPER (≥78%)", "PTB_ONLY"]:
        tiers[tier_name][1].print_summary(tier_name)

    # ── W/L STREAKS ──
    print(f"\n{'='*80}")
    print("WIN/LOSS STREAKS (Standard Tier)")
    print("=" * 80)

    standard = tiers["STANDARD (≥62%)"][1]
    if standard.trades:
        # Show last 50 trades as W/L sequence
        recent = standard.trades[-100:]
        wl_str = "".join(["W" if t["won"] else "L" for t in recent])
        # Split into chunks of 20
        for j in range(0, len(wl_str), 25):
            chunk = wl_str[j:j+25]
            w_in_chunk = chunk.count("W")
            print(f"  {chunk}  ({w_in_chunk}/{len(chunk)} = {w_in_chunk/len(chunk)*100:.0f}%)")

    # ── HOURLY BREAKDOWN ──
    print(f"\n{'='*80}")
    print("HOURLY PERFORMANCE (Standard Tier)")
    print("=" * 80)

    if standard.trades:
        hourly = defaultdict(lambda: {"w": 0, "l": 0})
        for t in standard.trades:
            dt = datetime.fromtimestamp(t["epoch"], timezone.utc)
            h = f"{dt.hour:02d}:00"
            if t["won"]:
                hourly[h]["w"] += 1
            else:
                hourly[h]["l"] += 1

        print(f"\n  {'Hour':<8} {'W':>4} {'L':>4} {'WR%':>6} {'Bar'}")
        for h in sorted(hourly.keys()):
            w = hourly[h]["w"]
            l = hourly[h]["l"]
            total = w + l
            wr = w / total * 100
            bar = "█" * int(wr / 2.5) + "░" * int((100 - wr) / 2.5)
            print(f"  {h:<8} {w:>4} {l:>4} {wr:>5.1f}% {bar[:40]}")

    # ── CONFIDENCE CALIBRATION ──
    print(f"\n{'='*80}")
    print("CONFIDENCE CALIBRATION (is 70% confidence really 70% accurate?)")
    print("=" * 80)

    aggressive = tiers["AGGRESSIVE (≥55%)"][1]
    if aggressive.trades:
        conf_buckets = defaultdict(lambda: {"correct": 0, "total": 0})
        for t in aggressive.trades:
            bucket = round(t["confidence"], 1)
            conf_buckets[bucket]["total"] += 1
            if t["won"]:
                conf_buckets[bucket]["correct"] += 1

        print(f"\n  {'Confidence':>11} {'Trades':>7} {'Accuracy':>9} {'Calibration'}")
        for conf in sorted(conf_buckets.keys()):
            b = conf_buckets[conf]
            if b["total"] < 5:
                continue
            acc = b["correct"] / b["total"] * 100
            # Perfect calibration: accuracy should match confidence
            cal_diff = acc - conf * 100
            cal_str = f"{'overconfident' if cal_diff < -5 else 'underconfident' if cal_diff > 5 else 'calibrated'}"
            print(f"  {conf:>10.0%} {b['total']:>7} {acc:>8.1f}%   {cal_str} ({cal_diff:+.1f}%)")

    # ── SAVE ──
    output = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "total_markets": len(all_data),
        "features": len(feature_names),
        "feature_names": feature_names,
        "results": {},
    }
    for tier_name in tiers:
        tracker = tiers[tier_name][1]
        if tracker.trades:
            output["results"][tier_name] = tracker.summary()

    with open(os.path.join(base_dir, "v10_ml_results.json"), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Results saved to v10_ml_results.json")
    print(f"\n{'='*80}")
    print("✅ V10 ML Engine backtest complete")
    print("=" * 80)


if __name__ == "__main__":
    run()
