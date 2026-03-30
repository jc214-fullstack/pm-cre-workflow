#!/usr/bin/env python3
"""
Signal Analysis — Test every BTC variable against PM 5-min outcomes.
Goal: find which signals actually predict UP/DOWN.

For each signal, we measure:
- Predictive accuracy (does high signal → UP or DOWN?)
- Quintile analysis (split into 5 buckets, measure win rate per bucket)
- Correlation with outcome
- Combined signal strength
"""

import csv
import glob
import math
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple
from scipy.stats import norm, pearsonr, spearmanr
import json

# Reuse data loading from backtester
from backtester import load_ptb_data, load_binance_klines, build_candle_index, BinanceCandle, PTBMarket


@dataclass
class MarketSignals:
    """All computable signals for a single 5-min market."""
    epoch: int
    outcome: str  # UP, DOWN, FLAT
    move_bps: float
    outcome_binary: int  # 1=UP, 0=DOWN, -1=FLAT

    # Price momentum signals
    mom_1m: float  # 1-min return before market open (%)
    mom_2m: float
    mom_3m: float
    mom_5m: float
    mom_10m: float
    mom_15m: float
    mom_30m: float

    # Volatility signals
    vol_5m: float  # stdev of 1m returns over last 5 min
    vol_10m: float
    vol_15m: float
    vol_30m: float
    atr_5m: float  # average true range last 5 candles
    range_5m_bps: float  # high-low range in bps
    range_10m_bps: float

    # Candle structure signals
    body_ratio_1m: float  # |close-open| / (high-low) of last candle — 1.0=full body, 0=doji
    upper_wick_1m: float  # upper wick as % of range
    lower_wick_1m: float  # lower wick as % of range
    body_ratio_avg_3m: float  # avg body ratio of last 3 candles

    # Volume signals
    volume_1m: float  # volume of last candle
    volume_ratio_1m_vs_5m: float  # last candle volume / avg of last 5
    volume_ratio_1m_vs_15m: float
    volume_trend: float  # slope of volume over last 5 candles (increasing/decreasing)
    trade_count_1m: int  # number of trades in last candle
    trade_count_ratio: float  # last candle trades / avg 5m trades

    # Mean reversion signals
    price_vs_sma5: float  # (price - SMA5) / SMA5 in bps — deviation from short MA
    price_vs_sma15: float
    price_vs_sma30: float
    rsi_14: float  # RSI(14) from 1m candles
    rsi_7: float

    # Trend strength signals
    adx_proxy: float  # directional movement proxy
    consecutive_up: int  # how many consecutive UP 1m candles
    consecutive_down: int
    higher_highs_5m: int  # count of higher highs in last 5 candles
    lower_lows_5m: int

    # Chainlink/PTB signals
    ptb_vs_binance_bps: float  # (PTB - Binance) / Binance in bps
    ptb_vs_binance_abs_bps: float

    # Time signals
    hour_utc: int
    is_us_hours: bool  # 13:00-21:00 UTC
    is_asia_hours: bool  # 00:00-08:00 UTC
    is_europe_hours: bool  # 07:00-15:00 UTC

    # Prior market outcome
    prev_outcome: int  # 1=UP, 0=DOWN
    prev_move_bps: float
    prev_2_same_direction: bool  # last 2 markets both UP or both DOWN


def compute_rsi(returns: List[float], period: int = 14) -> float:
    """Compute RSI from a list of returns."""
    if len(returns) < period:
        return 50.0
    recent = returns[-period:]
    gains = [max(0, r) for r in recent]
    losses = [max(0, -r) for r in recent]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_signals(
    market: PTBMarket,
    prev_market: Optional[PTBMarket],
    prev2_market: Optional[PTBMarket],
    candle_idx: Dict[int, BinanceCandle],
) -> Optional[MarketSignals]:
    """Compute all signals for a market from preceding Binance candles."""
    # Gather lookback candles (30 min before market open)
    candles_30m = []
    for offset in range(30, 0, -1):
        ts = market.epoch - (offset * 60)
        c = candle_idx.get(ts)
        if c:
            candles_30m.append(c)

    if len(candles_30m) < 15:
        return None

    closes = [c.close for c in candles_30m]
    opens = [c.open for c in candles_30m]
    highs = [c.high for c in candles_30m]
    lows = [c.low for c in candles_30m]
    volumes = [c.volume for c in candles_30m]
    trades = [c.trades for c in candles_30m]

    # Returns
    returns_1m = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]
    if len(returns_1m) < 5:
        return None

    current = closes[-1]

    # Momentum at different lookbacks
    def mom(n):
        if len(closes) >= n:
            return ((current - closes[-n]) / closes[-n]) * 100
        return 0.0

    # Volatility
    def vol(n):
        if len(returns_1m) >= n:
            return statistics.stdev(returns_1m[-n:]) * 100
        return 0.0

    # ATR
    def atr(n):
        recent = candles_30m[-n:] if len(candles_30m) >= n else candles_30m
        trs = []
        for i, c in enumerate(recent):
            tr = c.high - c.low
            if i > 0:
                tr = max(tr, abs(c.high - recent[i-1].close), abs(c.low - recent[i-1].close))
            trs.append(tr)
        return statistics.mean(trs) if trs else 0

    # Range
    def range_bps(n):
        recent = candles_30m[-n:] if len(candles_30m) >= n else candles_30m
        h = max(c.high for c in recent)
        l = min(c.low for c in recent)
        mid = (h + l) / 2
        return ((h - l) / mid) * 10000 if mid > 0 else 0

    # Last candle structure
    last_c = candles_30m[-1]
    candle_range = last_c.high - last_c.low
    if candle_range > 0:
        body = abs(last_c.close - last_c.open)
        body_ratio = body / candle_range
        upper_wick = (last_c.high - max(last_c.open, last_c.close)) / candle_range
        lower_wick = (min(last_c.open, last_c.close) - last_c.low) / candle_range
    else:
        body_ratio = 0.0
        upper_wick = 0.0
        lower_wick = 0.0

    # Avg body ratio last 3
    body_ratios_3 = []
    for c in candles_30m[-3:]:
        cr = c.high - c.low
        if cr > 0:
            body_ratios_3.append(abs(c.close - c.open) / cr)
    avg_body_3 = statistics.mean(body_ratios_3) if body_ratios_3 else 0

    # Volume signals
    avg_vol_5 = statistics.mean(volumes[-5:]) if len(volumes) >= 5 else volumes[-1]
    avg_vol_15 = statistics.mean(volumes[-15:]) if len(volumes) >= 15 else statistics.mean(volumes)
    vol_ratio_5 = volumes[-1] / avg_vol_5 if avg_vol_5 > 0 else 1.0
    vol_ratio_15 = volumes[-1] / avg_vol_15 if avg_vol_15 > 0 else 1.0

    # Volume trend (linear regression slope on last 5)
    recent_vols = volumes[-5:] if len(volumes) >= 5 else volumes
    if len(recent_vols) >= 3:
        n = len(recent_vols)
        x_mean = (n - 1) / 2
        y_mean = statistics.mean(recent_vols)
        numerator = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(recent_vols))
        denominator = sum((i - x_mean) ** 2 for i in range(n))
        vol_trend = numerator / denominator if denominator > 0 else 0
        vol_trend = vol_trend / y_mean if y_mean > 0 else 0  # normalize
    else:
        vol_trend = 0

    avg_trades_5 = statistics.mean(trades[-5:]) if len(trades) >= 5 else trades[-1]
    trade_ratio = trades[-1] / avg_trades_5 if avg_trades_5 > 0 else 1.0

    # SMAs
    def sma(n):
        if len(closes) >= n:
            return statistics.mean(closes[-n:])
        return current

    sma5 = sma(5)
    sma15 = sma(15)
    sma30 = sma(30)
    price_vs_sma5 = ((current - sma5) / sma5) * 10000
    price_vs_sma15 = ((current - sma15) / sma15) * 10000
    price_vs_sma30 = ((current - sma30) / sma30) * 10000

    # RSI
    rsi_14 = compute_rsi(returns_1m, 14)
    rsi_7 = compute_rsi(returns_1m, 7)

    # Consecutive direction candles
    consec_up = 0
    for c in reversed(candles_30m):
        if c.close > c.open:
            consec_up += 1
        else:
            break
    consec_down = 0
    for c in reversed(candles_30m):
        if c.close < c.open:
            consec_down += 1
        else:
            break

    # Higher highs / lower lows
    recent_5 = candles_30m[-5:]
    hh = sum(1 for i in range(1, len(recent_5)) if recent_5[i].high > recent_5[i-1].high)
    ll = sum(1 for i in range(1, len(recent_5)) if recent_5[i].low < recent_5[i-1].low)

    # ADX proxy: ratio of directional move to total range
    total_range = sum(c.high - c.low for c in recent_5)
    net_move = abs(recent_5[-1].close - recent_5[0].open)
    adx_proxy = net_move / total_range if total_range > 0 else 0

    # Chainlink lag
    binance_at_open = candle_idx.get(market.epoch)
    if binance_at_open:
        ptb_delta = market.ptb_price - binance_at_open.close
        ptb_delta_bps = (ptb_delta / binance_at_open.close) * 10000
    else:
        ptb_delta_bps = 0
        ptb_delta = 0

    # Time
    dt = datetime.fromtimestamp(market.epoch, timezone.utc)
    hour = dt.hour

    # Prior market
    prev_outcome = -1
    prev_move = 0.0
    prev2_same = False
    if prev_market:
        prev_outcome = 1 if prev_market.outcome == "UP" else 0
        prev_move = prev_market.move_bps
    if prev_market and prev2_market:
        prev2_same = (prev_market.outcome == prev2_market.outcome)

    outcome_binary = 1 if market.outcome == "UP" else (0 if market.outcome == "DOWN" else -1)

    return MarketSignals(
        epoch=market.epoch,
        outcome=market.outcome,
        move_bps=market.move_bps,
        outcome_binary=outcome_binary,
        mom_1m=mom(1), mom_2m=mom(2), mom_3m=mom(3), mom_5m=mom(5),
        mom_10m=mom(10), mom_15m=mom(15), mom_30m=mom(30),
        vol_5m=vol(5), vol_10m=vol(10), vol_15m=vol(15), vol_30m=vol(30),
        atr_5m=atr(5),
        range_5m_bps=range_bps(5), range_10m_bps=range_bps(10),
        body_ratio_1m=body_ratio, upper_wick_1m=upper_wick, lower_wick_1m=lower_wick,
        body_ratio_avg_3m=avg_body_3,
        volume_1m=volumes[-1], volume_ratio_1m_vs_5m=vol_ratio_5,
        volume_ratio_1m_vs_15m=vol_ratio_15, volume_trend=vol_trend,
        trade_count_1m=trades[-1], trade_count_ratio=trade_ratio,
        price_vs_sma5=price_vs_sma5, price_vs_sma15=price_vs_sma15,
        price_vs_sma30=price_vs_sma30,
        rsi_14=rsi_14, rsi_7=rsi_7,
        adx_proxy=adx_proxy,
        consecutive_up=consec_up, consecutive_down=consec_down,
        higher_highs_5m=hh, lower_lows_5m=ll,
        ptb_vs_binance_bps=ptb_delta_bps,
        ptb_vs_binance_abs_bps=abs(ptb_delta_bps),
        hour_utc=hour,
        is_us_hours=(13 <= hour <= 21),
        is_asia_hours=(0 <= hour <= 8),
        is_europe_hours=(7 <= hour <= 15),
        prev_outcome=prev_outcome,
        prev_move_bps=prev_move,
        prev_2_same_direction=prev2_same,
    )


def quintile_analysis(signals: List[MarketSignals], field_name: str) -> Dict:
    """Split signal into 5 buckets and measure UP% in each."""
    # Filter out FLAT outcomes
    valid = [(getattr(s, field_name), s.outcome_binary) for s in signals if s.outcome_binary >= 0]
    if len(valid) < 50:
        return {"skip": True, "reason": "too few samples"}

    valid.sort(key=lambda x: x[0])
    n = len(valid)
    bucket_size = n // 5

    quintiles = []
    for i in range(5):
        start = i * bucket_size
        end = start + bucket_size if i < 4 else n
        bucket = valid[start:end]
        ups = sum(1 for _, o in bucket if o == 1)
        total = len(bucket)
        vals = [v for v, _ in bucket]
        quintiles.append({
            "quintile": i + 1,
            "range": f"{min(vals):.4f} to {max(vals):.4f}",
            "n": total,
            "up_pct": round(ups / total * 100, 1) if total > 0 else 0,
            "down_pct": round((total - ups) / total * 100, 1) if total > 0 else 0,
        })

    # Correlation
    vals = [v for v, _ in valid]
    outcomes = [o for _, o in valid]
    try:
        corr, p_value = spearmanr(vals, outcomes)
    except Exception:
        corr, p_value = 0, 1

    # Spread: difference between Q5 and Q1 UP%
    spread = quintiles[4]["up_pct"] - quintiles[0]["up_pct"]

    return {
        "quintiles": quintiles,
        "correlation": round(corr, 4),
        "p_value": round(p_value, 4),
        "spread_q5_q1": round(spread, 1),
        "predictive": abs(spread) > 5 and p_value < 0.1,
    }


def analyze_boolean_signal(signals: List[MarketSignals], field_name: str) -> Dict:
    """Analyze a boolean signal's predictive power."""
    valid = [(getattr(s, field_name), s.outcome_binary) for s in signals if s.outcome_binary >= 0]
    true_group = [o for v, o in valid if v]
    false_group = [o for v, o in valid if not v]

    if not true_group or not false_group:
        return {"skip": True}

    true_up = sum(true_group) / len(true_group) * 100
    false_up = sum(false_group) / len(false_group) * 100

    return {
        "true_n": len(true_group),
        "true_up_pct": round(true_up, 1),
        "false_n": len(false_group),
        "false_up_pct": round(false_up, 1),
        "spread": round(true_up - false_up, 1),
    }


def run_signal_analysis():
    print("=" * 70)
    print("COMPREHENSIVE SIGNAL ANALYSIS")
    print("Which BTC variables predict PM 5-min outcomes?")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)

    print(f"\nComputing signals for {len(markets)} markets...")

    all_signals = []
    for i, m in enumerate(markets):
        prev = markets[i - 1] if i > 0 else None
        prev2 = markets[i - 2] if i > 1 else None
        sig = compute_signals(m, prev, prev2, candle_idx)
        if sig:
            all_signals.append(sig)

    print(f"Computed signals for {len(all_signals)} markets\n")

    # ── CONTINUOUS SIGNALS ──
    continuous_signals = [
        ("mom_1m", "Momentum 1min (%)"),
        ("mom_2m", "Momentum 2min (%)"),
        ("mom_3m", "Momentum 3min (%)"),
        ("mom_5m", "Momentum 5min (%)"),
        ("mom_10m", "Momentum 10min (%)"),
        ("mom_15m", "Momentum 15min (%)"),
        ("mom_30m", "Momentum 30min (%)"),
        ("vol_5m", "Volatility 5min"),
        ("vol_10m", "Volatility 10min"),
        ("vol_15m", "Volatility 15min"),
        ("vol_30m", "Volatility 30min"),
        ("atr_5m", "ATR 5 candles"),
        ("range_5m_bps", "Range 5min (bps)"),
        ("range_10m_bps", "Range 10min (bps)"),
        ("body_ratio_1m", "Candle body ratio"),
        ("upper_wick_1m", "Upper wick ratio"),
        ("lower_wick_1m", "Lower wick ratio"),
        ("body_ratio_avg_3m", "Avg body ratio 3m"),
        ("volume_ratio_1m_vs_5m", "Volume ratio 1m/5m"),
        ("volume_ratio_1m_vs_15m", "Volume ratio 1m/15m"),
        ("volume_trend", "Volume trend (slope)"),
        ("trade_count_ratio", "Trade count ratio"),
        ("price_vs_sma5", "Price vs SMA5 (bps)"),
        ("price_vs_sma15", "Price vs SMA15 (bps)"),
        ("price_vs_sma30", "Price vs SMA30 (bps)"),
        ("rsi_14", "RSI(14)"),
        ("rsi_7", "RSI(7)"),
        ("adx_proxy", "ADX proxy (trend strength)"),
        ("consecutive_up", "Consecutive UP candles"),
        ("consecutive_down", "Consecutive DOWN candles"),
        ("higher_highs_5m", "Higher highs (5m)"),
        ("lower_lows_5m", "Lower lows (5m)"),
        ("ptb_vs_binance_bps", "PTB vs Binance (bps)"),
        ("ptb_vs_binance_abs_bps", "PTB vs Binance ABS (bps)"),
        ("prev_outcome", "Previous outcome (1=UP)"),
        ("prev_move_bps", "Previous move (bps)"),
        ("hour_utc", "Hour of day (UTC)"),
    ]

    print("=" * 70)
    print("SIGNAL RANKING — sorted by predictive spread (Q5-Q1 UP%)")
    print("=" * 70)
    print(f"\n{'Signal':<30} {'Corr':>6} {'p-val':>7} {'Spread':>7} {'Q1 UP%':>7} {'Q5 UP%':>7} {'Useful':>7}")
    print("-" * 75)

    results = []
    for field, label in continuous_signals:
        analysis = quintile_analysis(all_signals, field)
        if analysis.get("skip"):
            continue
        results.append((label, field, analysis))

    # Sort by absolute spread
    results.sort(key=lambda x: abs(x[2]["spread_q5_q1"]), reverse=True)

    for label, field, analysis in results:
        q1_up = analysis["quintiles"][0]["up_pct"]
        q5_up = analysis["quintiles"][4]["up_pct"]
        spread = analysis["spread_q5_q1"]
        corr = analysis["correlation"]
        pval = analysis["p_value"]
        useful = "✅" if analysis["predictive"] else "  "
        print(f"{label:<30} {corr:>6.3f} {pval:>7.4f} {spread:>+6.1f}% {q1_up:>6.1f}% {q5_up:>6.1f}% {useful}")

    # ── BOOLEAN SIGNALS ──
    print(f"\n{'='*70}")
    print("BOOLEAN SIGNALS")
    print(f"{'='*70}")

    bool_signals = [
        ("is_us_hours", "US Market Hours (13-21 UTC)"),
        ("is_asia_hours", "Asia Hours (00-08 UTC)"),
        ("is_europe_hours", "Europe Hours (07-15 UTC)"),
        ("prev_2_same_direction", "Last 2 markets same dir"),
    ]

    for field, label in bool_signals:
        analysis = analyze_boolean_signal(all_signals, field)
        if analysis.get("skip"):
            continue
        print(f"\n{label}:")
        print(f"  True:  n={analysis['true_n']:>4}, UP={analysis['true_up_pct']:>5.1f}%")
        print(f"  False: n={analysis['false_n']:>4}, UP={analysis['false_up_pct']:>5.1f}%")
        print(f"  Spread: {analysis['spread']:>+5.1f}%")

    # ── TOP SIGNALS DEEP DIVE ──
    print(f"\n{'='*70}")
    print("TOP SIGNALS — QUINTILE DETAIL")
    print(f"{'='*70}")

    # Show quintile details for top 10 signals
    for label, field, analysis in results[:10]:
        print(f"\n📊 {label} (corr={analysis['correlation']:.3f}, p={analysis['p_value']:.4f})")
        for q in analysis["quintiles"]:
            bar_up = "█" * int(q["up_pct"] / 2)
            bar_dn = "░" * int(q["down_pct"] / 2)
            print(f"  Q{q['quintile']} [{q['range']:>25}] n={q['n']:>3}  UP={q['up_pct']:>5.1f}% {bar_up}")

    # ── COMBINED SIGNAL ANALYSIS ──
    print(f"\n{'='*70}")
    print("COMBINED SIGNAL ANALYSIS")
    print(f"{'='*70}")

    # Test simple combinations of top signals
    # For each market: combine the top contrarian signals
    print("\nTesting signal combinations...")

    for sig in all_signals:
        # Contrarian momentum score: negative momentum = UP predicted
        sig._mom_contrarian = -sig.mom_5m

    # Score each market by combined signal
    scored = []
    for sig in all_signals:
        if sig.outcome_binary < 0:
            continue

        # Build composite score from top signals (we'll see which matter)
        score = 0.0

        # Momentum reversal (if momentum was positive, predict DOWN)
        if sig.mom_5m > 0.05:
            score -= 1  # predict DOWN
        elif sig.mom_5m < -0.05:
            score += 1  # predict UP

        # Mean reversion from SMA
        if sig.price_vs_sma5 > 5:
            score -= 1  # extended above SMA → predict DOWN
        elif sig.price_vs_sma5 < -5:
            score += 1  # below SMA → predict UP

        # RSI
        if sig.rsi_14 > 65:
            score -= 1  # overbought → DOWN
        elif sig.rsi_14 < 35:
            score += 1  # oversold → UP

        # Previous outcome reversal
        if sig.prev_outcome == 1:
            score -= 0.5  # prev was UP → predict DOWN
        elif sig.prev_outcome == 0:
            score += 0.5

        # Volume spike (more volatile = bigger move either way)
        if sig.volume_ratio_1m_vs_5m > 1.5:
            score *= 1.2  # amplify conviction when volume confirms

        scored.append((score, sig.outcome_binary))

    # Analyze composite score
    scored.sort(key=lambda x: x[0])
    n = len(scored)
    bucket_size = n // 5

    print(f"\nComposite contrarian score (momentum + mean reversion + RSI + prev outcome):")
    print(f"{'Bucket':<10} {'Range':>15} {'N':>5} {'UP%':>7} {'Accuracy':>10}")
    for i in range(5):
        start = i * bucket_size
        end = start + bucket_size if i < 4 else n
        bucket = scored[start:end]
        ups = sum(1 for _, o in bucket if o == 1)
        scores = [s for s, _ in bucket]
        total = len(bucket)
        # For negative scores, we predicted DOWN, so accuracy = DOWN%
        # For positive scores, we predicted UP, so accuracy = UP%
        avg_score = statistics.mean(scores)
        if avg_score < 0:
            accuracy = (total - ups) / total * 100  # predicted DOWN
        else:
            accuracy = ups / total * 100  # predicted UP

        print(f"Q{i+1:<9} {min(scores):>+6.1f}..{max(scores):>+5.1f} {total:>5} {ups/total*100:>6.1f}% {accuracy:>9.1f}%")

    # Also test: what if we only trade high-confidence composite scores?
    print(f"\nSelective trading (only high-confidence composite scores):")
    for threshold in [1.5, 2.0, 2.5, 3.0]:
        strong_up = [(s, o) for s, o in scored if s >= threshold]
        strong_down = [(s, o) for s, o in scored if s <= -threshold]

        if strong_up:
            up_correct = sum(1 for _, o in strong_up if o == 1)
            print(f"  Score ≥ +{threshold}: {len(strong_up):>4} trades, predict UP,  accuracy={up_correct/len(strong_up)*100:.1f}%")
        if strong_down:
            dn_correct = sum(1 for _, o in strong_down if o == 0)
            print(f"  Score ≤ -{threshold}: {len(strong_down):>4} trades, predict DN,  accuracy={dn_correct/len(strong_down)*100:.1f}%")

    # ── VOLATILITY FILTER ──
    print(f"\n{'='*70}")
    print("VOLATILITY AS OPPORTUNITY FILTER")
    print(f"{'='*70}")
    print("\nDo bigger prior moves = bigger current moves? (opportunity detection)")

    vol_quintiles = quintile_analysis(all_signals, "vol_5m")
    if not vol_quintiles.get("skip"):
        for q in vol_quintiles["quintiles"]:
            # Get actual markets in this quintile
            vals_sorted = sorted([(s.vol_5m, abs(s.move_bps)) for s in all_signals if s.outcome_binary >= 0])
            bucket_size = len(vals_sorted) // 5
            start = (q["quintile"] - 1) * bucket_size
            end = start + bucket_size if q["quintile"] < 5 else len(vals_sorted)
            avg_outcome_move = statistics.mean([m for _, m in vals_sorted[start:end]]) if end > start else 0
            print(f"  Vol Q{q['quintile']}: avg outcome move = {avg_outcome_move:.2f} bps (more vol → bigger moves to capture)")

    # Save results
    results_file = os.path.join(base_dir, "signal_analysis_results.json")
    output = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "total_signals_computed": len(all_signals),
        "top_signals": [
            {"label": label, "field": field, "correlation": a["correlation"],
             "p_value": a["p_value"], "spread": a["spread_q5_q1"]}
            for label, field, a in results[:15]
        ],
    }
    with open(results_file, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Results saved to {results_file}")
    print(f"\n{'='*70}")
    print("✅ Signal analysis complete")
    print(f"{'='*70}")


if __name__ == "__main__":
    run_signal_analysis()
