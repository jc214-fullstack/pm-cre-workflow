#!/usr/bin/env python3
"""
Momentum Continuation Analysis
================================
Different question: NOT "will this market go UP or DOWN?"
Instead: "If I enter at T+30s in direction X, will BTC keep moving
in that direction through the remaining window?"

This matters because:
- We enter ~15-30s into a market
- We need BTC to CONTINUE moving in our entry direction for the hedge
  to become available at a good price
- Or at minimum, for our side to win

We test: what predicts that an early move SUSTAINS vs REVERSES?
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
from scipy.stats import spearmanr
import json

from backtester import load_ptb_data, load_binance_klines, build_candle_index, BinanceCandle, PTBMarket


@dataclass
class MomentumWindow:
    """Analysis of price action within a single 5-min market window."""
    epoch: int
    outcome: str  # UP or DOWN (final)
    move_bps: float  # total move open→close

    # Early move (first 1 minute of the market)
    early_direction: str  # UP or DOWN based on first 60s
    early_move_bps: float  # how much BTC moved in first 60s
    early_strong: bool  # was early move > 5 bps?

    # Did the early move CONTINUE or REVERSE?
    continued: bool  # final outcome matches early direction
    continuation_ratio: float  # final_move / early_move (>1 = accelerated, <1 = faded, <0 = reversed)

    # Mid-market action (minutes 1-3)
    mid_move_bps: float  # move from T+60s to T+180s
    mid_same_direction: bool  # did mid-market move in same direction as early?

    # Late market action (minutes 3-5)
    late_move_bps: float  # move from T+180s to close
    late_same_direction: bool

    # PRE-MARKET signals (what we can observe BEFORE entering)
    pre_mom_1m: float  # 1-min momentum before market open
    pre_mom_5m: float
    pre_mom_15m: float
    pre_vol_5m: float  # volatility before open
    pre_vol_15m: float
    pre_volume_ratio: float  # volume spike before open
    pre_trade_ratio: float
    pre_rsi_14: float
    pre_ptb_delta_bps: float  # PTB vs Binance
    pre_range_5m_bps: float
    pre_body_ratio: float  # last candle body ratio
    pre_consec_same: int  # consecutive candles in same direction as early move

    # INTRA-MARKET signals (what we observe in first 30-60s to decide entry)
    entry_speed_bps_per_sec: float  # how fast price moved in first 30s
    entry_acceleration: float  # is the move speeding up or slowing down?
    entry_volume_spike: float  # volume in first candle of market vs prior avg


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


def analyze_momentum_windows(
    markets: List[PTBMarket],
    candle_idx: Dict[int, BinanceCandle],
) -> List[MomentumWindow]:
    """For each market, analyze the intra-window price path."""
    windows = []

    for m in markets:
        if m.outcome == "FLAT":
            continue

        # Get candles WITHIN the market window (5 candles at T+0, T+60, T+120, T+180, T+240)
        intra_candles = []
        for offset in range(5):
            ts = m.epoch + (offset * 60)
            c = candle_idx.get(ts)
            if c:
                intra_candles.append(c)

        if len(intra_candles) < 4:
            continue

        # Get pre-market candles (30 min before)
        pre_candles = []
        for offset in range(30, 0, -1):
            ts = m.epoch - (offset * 60)
            c = candle_idx.get(ts)
            if c:
                pre_candles.append(c)

        if len(pre_candles) < 10:
            continue

        open_price = intra_candles[0].open
        # Price at T+60s (end of first minute)
        price_1m = intra_candles[0].close
        # Price at T+180s (end of minute 3)
        price_3m = intra_candles[2].close if len(intra_candles) > 2 else intra_candles[-1].close
        # Close price (from PTB data — this is the resolution price)
        close_price = m.close_price

        # Early move
        early_move = price_1m - open_price
        early_move_bps = (early_move / open_price) * 10000
        early_direction = "UP" if early_move > 0 else "DOWN"
        early_strong = abs(early_move_bps) > 5

        # Did it continue?
        total_move = close_price - open_price
        continued = (early_move > 0 and total_move > 0) or (early_move < 0 and total_move < 0)

        # Continuation ratio
        if abs(early_move) > 0:
            continuation_ratio = total_move / early_move
        else:
            continuation_ratio = 0

        # Mid-market (T+60 to T+180)
        mid_move = price_3m - price_1m
        mid_move_bps = (mid_move / price_1m) * 10000
        mid_same = (mid_move > 0 and early_move > 0) or (mid_move < 0 and early_move < 0)

        # Late market (T+180 to close)
        late_move = close_price - price_3m
        late_move_bps = (late_move / price_3m) * 10000
        late_same = (late_move > 0 and early_move > 0) or (late_move < 0 and early_move < 0)

        # Pre-market signals
        pre_closes = [c.close for c in pre_candles]
        pre_returns = [(pre_closes[i] - pre_closes[i-1]) / pre_closes[i-1] for i in range(1, len(pre_closes))]
        pre_volumes = [c.volume for c in pre_candles]
        pre_trades = [c.trades for c in pre_candles]

        def pre_mom(n):
            if len(pre_closes) >= n:
                return ((pre_closes[-1] - pre_closes[-n]) / pre_closes[-n]) * 100
            return 0.0

        def pre_vol(n):
            if len(pre_returns) >= n:
                return statistics.stdev(pre_returns[-n:]) * 100
            return 0.0

        avg_vol_5 = statistics.mean(pre_volumes[-5:]) if len(pre_volumes) >= 5 else pre_volumes[-1]
        avg_trades_5 = statistics.mean(pre_trades[-5:]) if len(pre_trades) >= 5 else pre_trades[-1]

        pre_rsi = compute_rsi(pre_returns, 14)

        # PTB vs Binance
        binance_at_open = candle_idx.get(m.epoch)
        ptb_delta = 0
        if binance_at_open:
            ptb_delta = ((m.ptb_price - binance_at_open.close) / binance_at_open.close) * 10000

        # Pre-market range
        recent_5 = pre_candles[-5:]
        h5 = max(c.high for c in recent_5)
        l5 = min(c.low for c in recent_5)
        range_5m = ((h5 - l5) / ((h5 + l5) / 2)) * 10000

        # Last pre-market candle body ratio
        last_pre = pre_candles[-1]
        pre_range = last_pre.high - last_pre.low
        pre_body = abs(last_pre.close - last_pre.open) / pre_range if pre_range > 0 else 0

        # Consecutive candles in same direction as early move
        consec = 0
        for c in reversed(pre_candles):
            c_dir = "UP" if c.close > c.open else "DOWN"
            if c_dir == early_direction:
                consec += 1
            else:
                break

        # Entry speed (first 30s approximation — use first candle's move rate)
        first_candle_secs = 60  # 1-min candle
        entry_speed = abs(early_move_bps) / first_candle_secs

        # Acceleration: compare first half vs second half of first candle
        # Approximate using open→mid vs mid→close
        first_mid = (intra_candles[0].open + intra_candles[0].close) / 2
        first_half_move = abs(first_mid - intra_candles[0].open)
        second_half_move = abs(intra_candles[0].close - first_mid)
        if first_half_move > 0:
            entry_accel = second_half_move / first_half_move
        else:
            entry_accel = 1.0

        # Entry volume spike
        entry_vol_spike = intra_candles[0].volume / avg_vol_5 if avg_vol_5 > 0 else 1.0

        windows.append(MomentumWindow(
            epoch=m.epoch,
            outcome=m.outcome,
            move_bps=m.move_bps,
            early_direction=early_direction,
            early_move_bps=early_move_bps,
            early_strong=early_strong,
            continued=continued,
            continuation_ratio=continuation_ratio,
            mid_move_bps=mid_move_bps,
            mid_same_direction=mid_same,
            late_move_bps=late_move_bps,
            late_same_direction=late_same,
            pre_mom_1m=pre_mom(1),
            pre_mom_5m=pre_mom(5),
            pre_mom_15m=pre_mom(15),
            pre_vol_5m=pre_vol(5),
            pre_vol_15m=pre_vol(15),
            pre_volume_ratio=pre_volumes[-1] / avg_vol_5 if avg_vol_5 > 0 else 1.0,
            pre_trade_ratio=pre_trades[-1] / avg_trades_5 if avg_trades_5 > 0 else 1.0,
            pre_rsi_14=pre_rsi,
            pre_ptb_delta_bps=ptb_delta,
            pre_range_5m_bps=range_5m,
            pre_body_ratio=pre_body,
            pre_consec_same=consec,
            entry_speed_bps_per_sec=entry_speed,
            entry_acceleration=entry_accel,
            entry_volume_spike=entry_vol_spike,
        ))

    return windows


def quintile_continuation(windows: List[MomentumWindow], field: str, label: str) -> Dict:
    """For a given signal, split into quintiles and measure continuation rate."""
    data = [(getattr(w, field), w.continued) for w in windows]
    data.sort(key=lambda x: x[0])
    n = len(data)
    bucket_size = n // 5

    quintiles = []
    for i in range(5):
        start = i * bucket_size
        end = start + bucket_size if i < 4 else n
        bucket = data[start:end]
        cont_rate = sum(1 for _, c in bucket if c) / len(bucket) * 100
        vals = [v for v, _ in bucket]
        quintiles.append({
            "q": i + 1,
            "range": f"{min(vals):.4f}..{max(vals):.4f}",
            "n": len(bucket),
            "continuation_pct": round(cont_rate, 1),
        })

    vals_all = [v for v, _ in data]
    conts_all = [1 if c else 0 for _, c in data]
    try:
        corr, pval = spearmanr(vals_all, conts_all)
    except Exception:
        corr, pval = 0, 1

    spread = quintiles[4]["continuation_pct"] - quintiles[0]["continuation_pct"]

    return {
        "label": label,
        "field": field,
        "correlation": round(corr, 4),
        "p_value": round(pval, 4),
        "spread": round(spread, 1),
        "quintiles": quintiles,
        "predictive": abs(spread) > 5 and pval < 0.1,
    }


def run_analysis():
    print("=" * 70)
    print("MOMENTUM CONTINUATION ANALYSIS")
    print("What predicts that an early move SUSTAINS through the market?")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)

    print(f"\nAnalyzing {len(markets)} markets...")
    windows = analyze_momentum_windows(markets, candle_idx)
    print(f"Computed {len(windows)} momentum windows\n")

    # ── SECTION 1: Baseline Continuation Stats ──
    print("=" * 70)
    print("SECTION 1: HOW OFTEN DOES THE EARLY MOVE CONTINUE?")
    print("=" * 70)

    total = len(windows)
    continued = sum(1 for w in windows if w.continued)
    reversed_w = total - continued
    print(f"\n  Total windows: {total}")
    print(f"  Early move continued to close: {continued} ({continued/total*100:.1f}%)")
    print(f"  Early move reversed by close:  {reversed_w} ({reversed_w/total*100:.1f}%)")

    # By strength of early move
    print(f"\n  Continuation by early move size:")
    for threshold_name, threshold in [("<3 bps (tiny)", 3), ("3-8 bps", None), ("8-15 bps", None), (">15 bps (strong)", 15)]:
        if threshold_name == "<3 bps (tiny)":
            subset = [w for w in windows if abs(w.early_move_bps) < 3]
        elif threshold_name == "3-8 bps":
            subset = [w for w in windows if 3 <= abs(w.early_move_bps) < 8]
        elif threshold_name == "8-15 bps":
            subset = [w for w in windows if 8 <= abs(w.early_move_bps) < 15]
        else:
            subset = [w for w in windows if abs(w.early_move_bps) >= 15]

        if subset:
            cont = sum(1 for w in subset if w.continued)
            print(f"    {threshold_name:<20} n={len(subset):>4}  continued={cont/len(subset)*100:.1f}%")

    # ── SECTION 2: Phase Analysis ──
    print(f"\n{'='*70}")
    print("SECTION 2: MARKET PHASES (when do reversals happen?)")
    print("=" * 70)

    mid_cont = sum(1 for w in windows if w.mid_same_direction)
    late_cont = sum(1 for w in windows if w.late_same_direction)
    both_cont = sum(1 for w in windows if w.mid_same_direction and w.late_same_direction)

    print(f"\n  Mid-market (T+60 to T+180) continues early direction: {mid_cont/total*100:.1f}%")
    print(f"  Late-market (T+180 to close) continues early direction: {late_cont/total*100:.1f}%")
    print(f"  Both mid+late continue: {both_cont/total*100:.1f}%")

    # If mid continues, does late also continue?
    mid_yes = [w for w in windows if w.mid_same_direction]
    if mid_yes:
        late_given_mid = sum(1 for w in mid_yes if w.late_same_direction) / len(mid_yes) * 100
        final_given_mid = sum(1 for w in mid_yes if w.continued) / len(mid_yes) * 100
        print(f"\n  If mid continues → late also continues: {late_given_mid:.1f}%")
        print(f"  If mid continues → final outcome matches: {final_given_mid:.1f}%")

    mid_no = [w for w in windows if not w.mid_same_direction]
    if mid_no:
        final_given_mid_rev = sum(1 for w in mid_no if w.continued) / len(mid_no) * 100
        print(f"  If mid reverses → final still matches early: {final_given_mid_rev:.1f}%")

    # ── SECTION 3: Signal Ranking for Continuation ──
    print(f"\n{'='*70}")
    print("SECTION 3: WHAT PREDICTS CONTINUATION? (signal ranking)")
    print("=" * 70)

    signals_to_test = [
        ("early_move_bps", "Early move size (bps) — signed"),
        ("pre_mom_1m", "Pre-market momentum 1min"),
        ("pre_mom_5m", "Pre-market momentum 5min"),
        ("pre_mom_15m", "Pre-market momentum 15min"),
        ("pre_vol_5m", "Pre-market volatility 5min"),
        ("pre_vol_15m", "Pre-market volatility 15min"),
        ("pre_volume_ratio", "Pre-market volume ratio"),
        ("pre_trade_ratio", "Pre-market trade count ratio"),
        ("pre_rsi_14", "Pre-market RSI(14)"),
        ("pre_ptb_delta_bps", "PTB vs Binance delta (bps)"),
        ("pre_range_5m_bps", "Pre-market range 5min (bps)"),
        ("pre_body_ratio", "Last candle body ratio"),
        ("pre_consec_same", "Consecutive candles same dir"),
        ("entry_speed_bps_per_sec", "Entry speed (bps/sec)"),
        ("entry_acceleration", "Entry acceleration"),
        ("entry_volume_spike", "Entry volume spike"),
        ("continuation_ratio", "Continuation ratio (for calibration)"),
    ]

    # Also test absolute early move
    results = []
    for field, label in signals_to_test:
        r = quintile_continuation(windows, field, label)
        results.append(r)

    # Sort by absolute spread
    results.sort(key=lambda x: abs(x["spread"]), reverse=True)

    print(f"\n{'Signal':<35} {'Corr':>6} {'p-val':>7} {'Spread':>7} {'Q1':>6} {'Q5':>6} {'?':>3}")
    print("-" * 75)

    for r in results:
        q1 = r["quintiles"][0]["continuation_pct"]
        q5 = r["quintiles"][4]["continuation_pct"]
        useful = "✅" if r["predictive"] else "  "
        print(f"{r['label']:<35} {r['correlation']:>6.3f} {r['p_value']:>7.4f} {r['spread']:>+6.1f}% {q1:>5.1f}% {q5:>5.1f}% {useful}")

    # ── SECTION 4: Deep Dive on Top Signals ──
    print(f"\n{'='*70}")
    print("SECTION 4: TOP CONTINUATION PREDICTORS — DETAIL")
    print("=" * 70)

    for r in results[:8]:
        print(f"\n📊 {r['label']} (corr={r['correlation']:.3f}, p={r['p_value']:.4f})")
        for q in r["quintiles"]:
            bar = "█" * int(q["continuation_pct"] / 2)
            print(f"  Q{q['q']} [{q['range']:>25}] n={q['n']:>3}  cont={q['continuation_pct']:>5.1f}% {bar}")

    # ── SECTION 5: Combined Entry Signal ──
    print(f"\n{'='*70}")
    print("SECTION 5: COMBINED ENTRY MOMENTUM SCORE")
    print("=" * 70)

    # Build a composite score that predicts continuation
    for w in windows:
        score = 0.0

        # Entry speed: faster moves continue more
        if w.entry_speed_bps_per_sec > 0.15:
            score += 1
        elif w.entry_speed_bps_per_sec > 0.08:
            score += 0.5

        # Early move size: bigger moves tend to continue (if they do at all)
        if abs(w.early_move_bps) > 10:
            score += 1
        elif abs(w.early_move_bps) > 5:
            score += 0.5

        # Pre-market momentum aligned with early move
        if (w.pre_mom_5m > 0 and w.early_direction == "UP") or \
           (w.pre_mom_5m < 0 and w.early_direction == "DOWN"):
            score += 0.5  # momentum aligned

        # Volume spike: institutional flow
        if w.entry_volume_spike > 1.5:
            score += 1
        elif w.entry_volume_spike > 1.2:
            score += 0.5

        # Consecutive pre-candles same direction
        if w.pre_consec_same >= 3:
            score += 0.5

        # Pre-market vol: higher vol = more likely to sustain
        if w.pre_vol_5m > 0.04:
            score += 0.5

        w._continuation_score = score

    # Quintile analysis on composite score
    scored = sorted(windows, key=lambda w: w._continuation_score)
    n = len(scored)
    bucket_size = n // 5

    print(f"\nComposite continuation score (speed + size + momentum align + volume + consec + vol):")
    print(f"{'Bucket':<10} {'Score Range':>15} {'N':>5} {'Cont%':>7} {'Avg Move':>10}")
    for i in range(5):
        start = i * bucket_size
        end = start + bucket_size if i < 4 else n
        bucket = scored[start:end]
        cont = sum(1 for w in bucket if w.continued) / len(bucket) * 100
        avg_move = statistics.mean([abs(w.move_bps) for w in bucket])
        scores = [w._continuation_score for w in bucket]
        print(f"Q{i+1:<9} {min(scores):>+6.1f}..{max(scores):>+5.1f} {len(bucket):>5} {cont:>6.1f}% {avg_move:>9.2f}bps")

    # Selective: only enter high-confidence continuation
    print(f"\nSelective entry (only high continuation scores):")
    for thresh in [2.0, 2.5, 3.0, 3.5, 4.0]:
        high = [w for w in windows if w._continuation_score >= thresh]
        if high:
            cont = sum(1 for w in high if w.continued) / len(high) * 100
            avg_move = statistics.mean([abs(w.move_bps) for w in high])
            avg_early = statistics.mean([abs(w.early_move_bps) for w in high])
            print(f"  Score ≥ {thresh}: n={len(high):>4}  continuation={cont:.1f}%  avg_move={avg_move:.1f}bps  avg_early={avg_early:.1f}bps")

    # ── SECTION 6: The Money Question ──
    print(f"\n{'='*70}")
    print("SECTION 6: PROFITABLE ENTRY WINDOWS")
    print("Which conditions give the best entry for riding momentum?")
    print("=" * 70)

    # For each window: if we entered at T+60s (after seeing early move),
    # buying in the early_direction, what's our expected PnL?
    print(f"\n  If we enter IN the early direction at T+60s:")
    for min_early, max_early, label in [
        (0, 3, "Tiny early move (<3bps)"),
        (3, 8, "Small early move (3-8bps)"),
        (8, 15, "Medium early move (8-15bps)"),
        (15, 50, "Large early move (15-50bps)"),
        (50, 1000, "Massive early move (>50bps)"),
    ]:
        subset = [w for w in windows if min_early <= abs(w.early_move_bps) < max_early]
        if not subset:
            continue

        # If we buy in early direction and it continues, we make money
        # Simplified: PnL = remaining_move after entry
        # remaining_move = total_move - early_move (in same direction)
        pnls = []
        for w in subset:
            if w.early_direction == "UP":
                remaining = w.move_bps - w.early_move_bps  # positive = continued up
            else:
                remaining = -(w.move_bps - w.early_move_bps)  # flip sign for DOWN entry
            # This is remaining move in our entry direction (positive = good)
            pnls.append(remaining)

        avg_remaining = statistics.mean(pnls)
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls) * 100
        print(f"    {label:<30} n={len(subset):>4}  cont={sum(1 for w in subset if w.continued)/len(subset)*100:.0f}%  remaining_move={avg_remaining:>+6.2f}bps  rides_further={win_rate:.0f}%")

    # What about COUNTER-TREND entry?
    print(f"\n  If we enter AGAINST the early direction at T+60s:")
    for min_early, max_early, label in [
        (0, 3, "Tiny early move (<3bps)"),
        (3, 8, "Small early move (3-8bps)"),
        (8, 15, "Medium early move (8-15bps)"),
        (15, 50, "Large early move (15-50bps)"),
        (50, 1000, "Massive early move (>50bps)"),
    ]:
        subset = [w for w in windows if min_early <= abs(w.early_move_bps) < max_early]
        if not subset:
            continue

        pnls = []
        for w in subset:
            if w.early_direction == "UP":
                # We entered DOWN, so we want price to fall
                remaining = -(w.move_bps - w.early_move_bps)
            else:
                remaining = (w.move_bps - w.early_move_bps)
            pnls.append(remaining)

        avg_remaining = statistics.mean(pnls)
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls) * 100
        print(f"    {label:<30} n={len(subset):>4}  remaining_move={avg_remaining:>+6.2f}bps  counter_wins={win_rate:.0f}%")

    # Save results
    results_file = os.path.join(base_dir, "momentum_continuation_results.json")
    output = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "total_windows": len(windows),
        "overall_continuation_rate": round(continued / total * 100, 1),
        "signal_ranking": [
            {"label": r["label"], "correlation": r["correlation"],
             "p_value": r["p_value"], "spread": r["spread"]}
            for r in results
        ],
    }
    with open(results_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n💾 Results saved to {results_file}")

    print(f"\n{'='*70}")
    print("✅ Momentum continuation analysis complete")
    print("=" * 70)


if __name__ == "__main__":
    run_analysis()
