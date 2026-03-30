#!/usr/bin/env python3
"""
Real Engine Backtest — Simulate V6D, V7.2, V8, V9 as they actually work
=========================================================================
Based on the actual source code from Mumbai VPS.

V6D: 3-vote directional (book pressure + flow acceleration + candle momentum)
V7.2: Scored system (edge + momentum + regime + flow) with t-distribution
V8/SlowDrift: PM lag detector — finds where PM is slow to reprice
V9/Reversion: Fades PM overreaction when exhaustion confirmed

All compared against PTB Delta strategy from signal analysis.
"""

import csv
import glob
import math
import os
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Dict, Optional
from scipy.stats import norm, t as t_dist
import json

from backtester import (
    load_ptb_data, load_binance_klines, build_candle_index,
    BinanceCandle, PTBMarket
)

# ──────────────────────────────────────────────────────────────
# SHARED HELPERS
# ──────────────────────────────────────────────────────────────

def fair_value_up_normal(gap: float, ttc: float, vol: float) -> float:
    """Normal CDF fair value. gap = btc_price - ptb, vol in dollars."""
    if vol <= 0 or ttc <= 0:
        return 0.5
    sigma = vol * math.sqrt(ttc / 300.0)
    if sigma <= 0:
        return 1.0 if gap > 0 else 0.0
    z = gap / sigma
    return norm.cdf(z)


def fair_value_up_tdist(gap: float, ttc: float, vol: float, df: float = 4.5) -> float:
    """t-distribution CDF fair value (V7.2 uses this for fat tails)."""
    if vol <= 0 or ttc <= 0:
        return 0.5
    sigma = vol * math.sqrt(ttc / 300.0)
    if sigma <= 0:
        return 1.0 if gap > 0 else 0.0
    z = gap / sigma
    return t_dist.cdf(z, df)


def estimate_vol_from_candles(candles: List[BinanceCandle], n: int = 30) -> float:
    """Estimate vol in dollar terms from recent candles (for fair value calc)."""
    recent = candles[-n:] if len(candles) >= n else candles
    if len(recent) < 5:
        return 40.0
    ranges = [c.high - c.low for c in recent]
    avg_range = statistics.mean(ranges)
    # Approximate: 1-min range → 5-min vol ≈ range * sqrt(5)
    return max(20.0, avg_range * math.sqrt(5))


# ──────────────────────────────────────────────────────────────
# MARKET CONTEXT FOR ALL ENGINES
# ──────────────────────────────────────────────────────────────

@dataclass
class EngineContext:
    epoch: int
    ptb_price: float
    outcome: str
    move_bps: float

    # Binance data
    btc_price: float  # current price at eval time
    gap: float  # btc_price - ptb_price
    vol_dollars: float  # estimated volatility in dollar terms
    ttc: float  # simulated time-to-close

    # Pre-market 1m candles
    pre_candles: List[BinanceCandle]
    intra_candles: List[BinanceCandle]  # candles within the market window

    # Derived signals
    returns_1m: List[float]
    mom_1m_pct: float
    mom_5m_pct: float
    mom_15m_pct: float

    # Order book proxy (from Binance volume asymmetry)
    buy_pressure: float  # 0-1, fraction of volume that's buying
    flow_ratio: float  # recent flow direction

    # Candle momentum
    candle_direction: str  # UP or DOWN based on last 3 candles
    candle_strength: float  # 0-1

    # Regime
    trend_direction: str  # UP or DOWN
    trend_strength: float  # 0-1
    momentum_building: bool
    momentum_dying: bool
    regime: str  # "trending", "ranging", "choppy"

    # PM pricing proxy
    fv_up: float
    fv_down: float
    est_up_ask: float
    est_down_ask: float

    # PTB-Binance
    ptb_delta_bps: float

    hour_utc: int


def build_engine_contexts(
    markets: List[PTBMarket],
    candle_idx: Dict[int, BinanceCandle],
) -> List[EngineContext]:
    contexts = []

    for m in markets:
        if m.outcome == "FLAT":
            continue

        # Get 30 pre-market candles
        pre_candles = []
        for off in range(30, 0, -1):
            c = candle_idx.get(m.epoch - off * 60)
            if c:
                pre_candles.append(c)

        if len(pre_candles) < 10:
            continue

        # Get intra-market candles (5 candles within the window)
        intra = []
        for off in range(5):
            c = candle_idx.get(m.epoch + off * 60)
            if c:
                intra.append(c)

        if not intra:
            continue

        closes = [c.close for c in pre_candles]
        returns = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]
        if len(returns) < 5:
            continue

        current = closes[-1]
        vol = estimate_vol_from_candles(pre_candles)

        # Simulate eval at ~30s into market (use first intra candle close as btc_price)
        btc_price = intra[0].close
        gap = btc_price - m.ptb_price
        ttc = 270.0  # 4.5 min remaining

        # Momentum
        def mom(n):
            if len(closes) >= n:
                return ((current - closes[-n]) / closes[-n]) * 100
            return 0.0

        # Buy pressure proxy (taker buy ratio from Binance klines)
        # Binance 1m klines don't have taker buy vol in our data, approximate from candle direction
        recent_3 = pre_candles[-3:]
        up_candles = sum(1 for c in recent_3 if c.close > c.open)
        candle_direction = "UP" if up_candles >= 2 else "DOWN"
        candle_strength = abs(up_candles - (3 - up_candles)) / 3.0

        # Buy pressure from recent 5 candles
        recent_5 = pre_candles[-5:]
        buy_vols = sum(c.volume for c in recent_5 if c.close > c.open)
        total_vol = sum(c.volume for c in recent_5)
        buy_pressure = buy_vols / total_vol if total_vol > 0 else 0.5

        flow_ratio = buy_pressure  # simplified

        # Trend analysis
        mom_5 = mom(5)
        mom_15 = mom(15)
        trend_direction = "UP" if mom_5 > 0 else "DOWN"

        # Trend strength: consistency of returns
        recent_returns = returns[-5:]
        if len(recent_returns) >= 3:
            same_dir = sum(1 for r in recent_returns if (r > 0) == (mom_5 > 0))
            trend_strength = same_dir / len(recent_returns)
        else:
            trend_strength = 0.5

        # Momentum building/dying
        abs_returns = [abs(r) for r in recent_returns[-3:]]
        momentum_building = len(abs_returns) >= 3 and abs_returns[-1] > abs_returns[-2] > abs_returns[-3]
        momentum_dying = len(abs_returns) >= 3 and abs_returns[-1] < abs_returns[-2] < abs_returns[-3]

        # Regime
        if trend_strength > 0.7 and abs(mom_5) > 0.05:
            regime = "trending"
        elif trend_strength < 0.4:
            regime = "choppy"
        else:
            regime = "ranging"

        # Fair values
        fv_up = fair_value_up_tdist(gap, ttc, vol)
        fv_down = 1.0 - fv_up

        # Estimated PM ask prices (fair value + spread)
        spread = 0.02
        est_up_ask = min(0.95, fv_up + spread)
        est_down_ask = min(0.95, fv_down + spread)

        ptb_delta = (m.ptb_price - btc_price) / btc_price * 10000

        dt = datetime.fromtimestamp(m.epoch, timezone.utc)

        contexts.append(EngineContext(
            epoch=m.epoch, ptb_price=m.ptb_price, outcome=m.outcome,
            move_bps=m.move_bps,
            btc_price=btc_price, gap=gap, vol_dollars=vol, ttc=ttc,
            pre_candles=pre_candles, intra_candles=intra,
            returns_1m=returns,
            mom_1m_pct=mom(1), mom_5m_pct=mom_5, mom_15m_pct=mom_15,
            buy_pressure=buy_pressure, flow_ratio=flow_ratio,
            candle_direction=candle_direction, candle_strength=candle_strength,
            trend_direction=trend_direction, trend_strength=trend_strength,
            momentum_building=momentum_building, momentum_dying=momentum_dying,
            regime=regime,
            fv_up=fv_up, fv_down=fv_down,
            est_up_ask=est_up_ask, est_down_ask=est_down_ask,
            ptb_delta_bps=ptb_delta, hour_utc=dt.hour,
        ))

    return contexts


# ──────────────────────────────────────────────────────────────
# ENGINE SIMULATIONS (matching real code logic)
# ──────────────────────────────────────────────────────────────

@dataclass
class Signal:
    engine: str
    fire: bool
    direction: str = ""  # "Up" or "Down"
    ask: float = 0.0
    edge: float = 0.0
    score: int = 0
    skip_reason: str = ""


def sim_v6d(ctx: EngineContext) -> Signal:
    """V6D: 3-vote directional (book + flow + candle). Needs 2/3 agreement."""
    # Vote 1: Book pressure (buy_pressure proxy)
    if ctx.buy_pressure > 0.6:
        v_book = "Up"
    elif ctx.buy_pressure < 0.4:
        v_book = "Down"
    else:
        v_book = "Neutral"

    # Vote 2: Flow acceleration (momentum of flow ratio)
    # Approximate with momentum direction
    if ctx.mom_1m_pct > 0.02:
        v_flow = "Up"
    elif ctx.mom_1m_pct < -0.02:
        v_flow = "Down"
    else:
        v_flow = "Neutral"

    # Vote 3: Candle momentum
    v_candle = ctx.candle_direction if ctx.candle_strength > 0.3 else "Neutral"

    votes = [v_book, v_flow, v_candle]
    up_v = sum(1 for v in votes if v == "Up")
    dn_v = sum(1 for v in votes if v == "Down")

    if up_v >= 2:
        direction = "Up"
    elif dn_v >= 2:
        direction = "Down"
    else:
        return Signal("V6D", False, skip_reason="no_consensus")

    ask = ctx.est_up_ask if direction == "Up" else ctx.est_down_ask
    if ask > 0.85 or ask < 0.15:
        return Signal("V6D", False, skip_reason="price_bounds")

    fv = ctx.fv_up if direction == "Up" else ctx.fv_down
    edge = fv - ask

    # Score: book + flow + candle + cheapness (simplified)
    score = 0
    if v_book == direction:
        score += int((abs(ctx.buy_pressure - 0.5) / 0.5) * 25)
    if v_flow == direction:
        score += int(min(abs(ctx.mom_1m_pct) / 0.10, 1.0) * 25)
    if v_candle == direction:
        score += int(ctx.candle_strength * 25)
    if ask < 0.50:
        score += 25
    elif ask < 0.65:
        score += 15

    if score < 50:
        return Signal("V6D", False, skip_reason=f"low_score_{score}")

    return Signal("V6D", True, direction, ask, edge, score)


def sim_v7_2(ctx: EngineContext) -> Signal:
    """V7.2: Scored entry (edge + momentum + regime + flow). Threshold=58."""
    THRESHOLD = 58

    # Edge score (0-30)
    fv_up = ctx.fv_up
    fv_down = ctx.fv_down

    # Determine direction: buy whichever side has positive edge
    edge_up = fv_up - ctx.est_up_ask
    edge_down = fv_down - ctx.est_down_ask

    if edge_up >= edge_down:
        direction = "Up"
        edge = edge_up
        ask = ctx.est_up_ask
    else:
        direction = "Down"
        edge = edge_down
        ask = ctx.est_down_ask

    min_edge = 0.02
    if edge < min_edge:
        return Signal("V7.2", False, skip_reason=f"low_edge_{edge:.3f}")

    if ask > 0.85 or ask < 0.15:
        return Signal("V7.2", False, skip_reason="price_bounds")

    # Edge score
    if edge >= 0.20:
        sc_edge = 30
    else:
        progress = (edge - min_edge) / (0.20 - min_edge)
        sc_edge = 5 + int(25 * progress)

    # Momentum score (0-25)
    if ctx.momentum_building:
        sc_momentum = 22
    elif ctx.momentum_dying:
        sc_momentum = 3
    else:
        sc_momentum = 10

    # Regime score (0-25)
    if ctx.regime == "trending":
        # Check if direction aligns with trend
        aligned = (direction == "Up" and ctx.trend_direction == "UP") or \
                  (direction == "Down" and ctx.trend_direction == "DOWN")
        if aligned:
            sc_regime = 22
        else:
            sc_regime = 5  # counter-trend penalty
    elif ctx.regime == "ranging":
        sc_regime = 12
    else:  # choppy
        if edge < 0.05:
            return Signal("V7.2", False, skip_reason="choppy_low_edge")
        sc_regime = 8

    # Flow score (0-20)
    flow_aligned = (direction == "Up" and ctx.flow_ratio > 0.55) or \
                   (direction == "Down" and ctx.flow_ratio < 0.45)
    if flow_aligned:
        sc_flow = 16
    elif abs(ctx.flow_ratio - 0.5) < 0.05:
        sc_flow = 10
    else:
        sc_flow = 5

    total = sc_edge + sc_momentum + sc_regime + sc_flow

    if total < THRESHOLD:
        return Signal("V7.2", False, skip_reason=f"below_threshold_{total}")

    return Signal("V7.2", True, direction, ask, edge, total)


def sim_v8_drift(ctx: EngineContext) -> Signal:
    """V8/SlowDrift: Detects PM lag — where PM is slow to reprice a BTC move."""
    # Core concept: if BTC moved and PM hasn't caught up, buy the lagging side

    gap = ctx.gap  # btc_price - ptb_price (positive = BTC above PTB)
    abs_gap = abs(gap)

    # Need a meaningful gap (PM lag)
    if abs_gap < 15:  # less than $15 gap
        return Signal("V8", False, skip_reason="no_lag")

    # Lag persistence: approximate by checking if momentum is sustained
    # (real V8 checks 10s windows — we use candle consistency)
    recent_5 = ctx.pre_candles[-5:]
    if gap > 0:
        # BTC above PTB → PM should price Up higher
        lag_persistent = sum(1 for c in recent_5 if c.close > c.open) >= 3
        direction = "Up"
    else:
        lag_persistent = sum(1 for c in recent_5 if c.close < c.open) >= 3
        direction = "Down"

    if not lag_persistent:
        return Signal("V8", False, skip_reason="lag_not_persistent")

    # Veto: BTC already reverting (momentum dying + wrong direction)
    if ctx.momentum_dying:
        if (direction == "Up" and ctx.trend_direction == "DOWN") or \
           (direction == "Down" and ctx.trend_direction == "UP"):
            return Signal("V8", False, skip_reason="btc_reverting")

    ask = ctx.est_up_ask if direction == "Up" else ctx.est_down_ask
    if ask > 0.75 or ask < 0.15:
        return Signal("V8", False, skip_reason="price_bounds")

    fv = ctx.fv_up if direction == "Up" else ctx.fv_down
    edge = fv - ask

    # Score: slope(lag_persistence) + pm_gap + flow + edge
    sc_slope = int(min(abs_gap / 50, 1.0) * 30)  # lag magnitude
    sc_pm = 15 if abs_gap > 30 else 10  # PM still lagging
    sc_flow = 15 if lag_persistent else 5
    sc_edge = int(min(edge / 0.20, 1.0) * 20) if edge > 0.03 else 0
    total = sc_slope + sc_pm + sc_flow + sc_edge

    if total < 65:
        return Signal("V8", False, skip_reason=f"low_score_{total}")

    return Signal("V8", True, direction, ask, edge, total)


def sim_v9_reversion(ctx: EngineContext) -> Signal:
    """V9/Reversion: Fades PM overreaction when BTC momentum is exhausted."""
    THRESHOLD = 70

    # Hard gate: trend too strong (don't fade a freight train)
    if ctx.trend_strength > 0.35:
        return Signal("V9", False, skip_reason="trend_too_strong")

    fv_up = ctx.fv_up
    fv_down = ctx.fv_down

    # Overreaction: which side did PM overshoot?
    up_overreact = ctx.est_up_ask - fv_up
    down_overreact = ctx.est_down_ask - fv_down

    if up_overreact > down_overreact:
        # Up overpriced → buy Down (cheap side)
        direction = "Down"
        overreaction = up_overreact
        edge = fv_down - ctx.est_down_ask
        ask = ctx.est_down_ask
    else:
        direction = "Up"
        overreaction = down_overreact
        edge = fv_up - ctx.est_up_ask
        ask = ctx.est_up_ask

    # PTB-aware minimum overreaction
    btc_move = abs(ctx.btc_price - ctx.ptb_price)
    if btc_move < 30:
        required = 0.12
    elif btc_move < 80:
        required = 0.07
    else:
        required = 0.05

    if overreaction < required:
        return Signal("V9", False, skip_reason="low_overreaction")

    if ask > 0.75 or ask < 0.15:
        return Signal("V9", False, skip_reason="price_bounds")

    # Exhaustion score
    # Momentum dying + flow flipping + book rebalancing
    exhaustion = 0.0
    if ctx.momentum_dying:
        exhaustion += 0.4
    if abs(ctx.flow_ratio - 0.5) < 0.1:
        exhaustion += 0.3  # flow neutralizing
    # Approximate book flip with candle direction opposing trend
    if ctx.candle_direction != ctx.trend_direction:
        exhaustion += 0.3

    min_exhaustion = 0.60
    if exhaustion < min_exhaustion:
        return Signal("V9", False, skip_reason=f"low_exhaustion_{exhaustion:.2f}")

    # Score
    sc_overreact = int(min(overreaction / 0.15, 1.0) * 30)
    sc_exhaust = int(min(exhaustion / 1.0, 1.0) * 30)
    sc_edge = int(min(max(edge, 0) / 0.20, 1.0) * 25)
    # Regime: safer in ranging
    sc_regime = 15 if ctx.regime == "ranging" else (10 if ctx.regime == "choppy" else 5)
    total = sc_overreact + sc_exhaust + sc_edge + sc_regime

    # Same-as-exhausted veto (from commit 8cb9093)
    if ctx.momentum_dying:
        dying_dir = ctx.trend_direction
        if (direction == "Up" and dying_dir == "UP") or \
           (direction == "Down" and dying_dir == "DOWN"):
            return Signal("V9", False, skip_reason="same_as_exhausted")

    if total < THRESHOLD:
        return Signal("V9", False, skip_reason=f"below_threshold_{total}")

    return Signal("V9", True, direction, ask, edge, total)


def sim_ptb_delta(ctx: EngineContext) -> Signal:
    """PTB Delta: data-driven from signal analysis."""
    delta = ctx.ptb_delta_bps

    if delta < -9.5:
        direction = "Up"
        confidence = 0.85
    elif delta < -7.0:
        direction = "Up"
        confidence = 0.70
    elif delta > -1.3:
        direction = "Down"
        confidence = 0.80
    elif delta > -4.9:
        direction = "Down"
        confidence = 0.65
    else:
        return Signal("PTB", False, skip_reason="dead_zone")

    ask = ctx.est_up_ask if direction == "Up" else ctx.est_down_ask
    if ask > 0.75:
        return Signal("PTB", False, skip_reason="too_expensive")

    fv = ctx.fv_up if direction == "Up" else ctx.fv_down
    edge = fv - ask

    return Signal("PTB", True, direction, ask, edge, int(confidence * 100))


# ──────────────────────────────────────────────────────────────
# MAIN BACKTEST
# ──────────────────────────────────────────────────────────────

def run():
    print("=" * 80)
    print("REAL ENGINE BACKTEST — V6D / V7.2 / V8 / V9 / PTB Delta")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)

    print(f"\nBuilding contexts for {len(markets)} markets...")
    contexts = build_engine_contexts(markets, candle_idx)
    print(f"Built {len(contexts)} contexts\n")

    engines = {
        "V6D": sim_v6d,
        "V7.2": sim_v7_2,
        "V8": sim_v8_drift,
        "V9": sim_v9_reversion,
        "PTB": sim_ptb_delta,
    }

    results = {name: {"trades": [], "skips": defaultdict(int)} for name in engines}

    for ctx in contexts:
        for name, func in engines.items():
            sig = func(ctx)
            if sig.fire:
                entry_side = sig.direction
                won = (entry_side == "Up" and ctx.outcome == "UP") or \
                      (entry_side == "Down" and ctx.outcome == "DOWN")
                pnl = ((1.0 - sig.ask) * 0.98) if won else (-sig.ask)
                shares = max(1, int(10.0 / sig.ask))
                results[name]["trades"].append({
                    "epoch": ctx.epoch,
                    "direction": sig.direction,
                    "ask": sig.ask,
                    "edge": sig.edge,
                    "score": sig.score,
                    "outcome": ctx.outcome,
                    "won": won,
                    "pnl_share": pnl,
                    "pnl_usd": pnl * shares,
                    "shares": shares,
                    "ptb_delta": ctx.ptb_delta_bps,
                    "regime": ctx.regime,
                })
            else:
                results[name]["skips"][sig.skip_reason] += 1

    # ── RESULTS TABLE ──
    total = len(contexts)

    print("=" * 80)
    print(f"{'Engine':<8} {'Trades':>6} {'Skip%':>6} {'Wins':>5} {'WR%':>6} "
          f"{'PnL':>9} {'$/Trade':>8} {'MaxDD':>7} {'Sharpe':>7}")
    print("-" * 75)

    for name in engines:
        trades = results[name]["trades"]
        n = len(trades)
        if n == 0:
            print(f"{name:<8} {'0':>6} {100.0:>5.1f}% — no trades —")
            continue

        wins = sum(1 for t in trades if t["won"])
        total_pnl = sum(t["pnl_usd"] for t in trades)
        avg_pnl = total_pnl / n
        skip_pct = (total - n) / total * 100

        # Max drawdown
        equity = 485.0
        peak = equity
        max_dd = 0
        for t in trades:
            equity += t["pnl_usd"]
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak * 100
            if dd > max_dd:
                max_dd = dd

        pnls = [t["pnl_usd"] for t in trades]
        if len(pnls) > 1 and statistics.stdev(pnls) > 0:
            sharpe = statistics.mean(pnls) / statistics.stdev(pnls) * math.sqrt(n)
        else:
            sharpe = 0

        print(f"{name:<8} {n:>6} {skip_pct:>5.1f}% {wins:>5} {wins/n*100:>5.1f}% "
              f"${total_pnl:>8.2f} ${avg_pnl:>7.4f} {max_dd:>6.1f}% {sharpe:>6.2f}")

    # ── SKIP REASON ANALYSIS ──
    print(f"\n{'='*80}")
    print("SKIP REASONS (why engines don't fire)")
    print("=" * 80)

    for name in engines:
        skips = results[name]["skips"]
        if not skips:
            continue
        total_skips = sum(skips.values())
        print(f"\n  {name} ({total_skips} skips):")
        for reason, count in sorted(skips.items(), key=lambda x: -x[1])[:8]:
            print(f"    {reason:<30} {count:>5} ({count/total_skips*100:.1f}%)")

    # ── DIRECTION BREAKDOWN ──
    print(f"\n{'='*80}")
    print("DIRECTION ACCURACY")
    print("=" * 80)

    for name in engines:
        trades = results[name]["trades"]
        if not trades:
            continue
        up_t = [t for t in trades if t["direction"] == "Up"]
        dn_t = [t for t in trades if t["direction"] == "Down"]
        up_w = sum(1 for t in up_t if t["won"])
        dn_w = sum(1 for t in dn_t if t["won"])
        print(f"\n  {name}:")
        if up_t:
            print(f"    Buy UP:   n={len(up_t):>4}  WR={up_w/len(up_t)*100:>5.1f}%  PnL=${sum(t['pnl_usd'] for t in up_t):>8.2f}")
        if dn_t:
            print(f"    Buy DOWN: n={len(dn_t):>4}  WR={dn_w/len(dn_t)*100:>5.1f}%  PnL=${sum(t['pnl_usd'] for t in dn_t):>8.2f}")

    # ── REGIME BREAKDOWN ──
    print(f"\n{'='*80}")
    print("PERFORMANCE BY REGIME")
    print("=" * 80)

    for name in engines:
        trades = results[name]["trades"]
        if not trades:
            continue
        print(f"\n  {name}:")
        for regime in ["trending", "ranging", "choppy"]:
            rt = [t for t in trades if t["regime"] == regime]
            if not rt:
                continue
            rw = sum(1 for t in rt if t["won"])
            rpnl = sum(t["pnl_usd"] for t in rt)
            print(f"    {regime:<10} n={len(rt):>4}  WR={rw/len(rt)*100:>5.1f}%  PnL=${rpnl:>8.2f}")

    # ── OVERLAP ANALYSIS ──
    print(f"\n{'='*80}")
    print("ENGINE CORRELATION (do they trade the same markets?)")
    print("=" * 80)

    engine_epochs = {}
    for name in engines:
        engine_epochs[name] = set(t["epoch"] for t in results[name]["trades"])

    for i, n1 in enumerate(engines):
        for n2 in list(engines)[i+1:]:
            overlap = engine_epochs[n1] & engine_epochs[n2]
            union = engine_epochs[n1] | engine_epochs[n2]
            if not union:
                continue
            # When both trade, do they agree on direction?
            agree = 0
            for e in overlap:
                t1 = next(t for t in results[n1]["trades"] if t["epoch"] == e)
                t2 = next(t for t in results[n2]["trades"] if t["epoch"] == e)
                if t1["direction"] == t2["direction"]:
                    agree += 1
            print(f"  {n1:<5} vs {n2:<5}: overlap={len(overlap):>4}/{len(union)} ({len(overlap)/len(union)*100:.0f}%)  "
                  f"agree={agree}/{len(overlap)} ({agree/len(overlap)*100:.0f}%)" if overlap else
                  f"  {n1:<5} vs {n2:<5}: no overlap")

    # Save
    output = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "total_markets": total,
        "summaries": {},
    }
    for name in engines:
        trades = results[name]["trades"]
        n = len(trades)
        if n:
            output["summaries"][name] = {
                "trades": n,
                "win_rate": round(sum(1 for t in trades if t["won"]) / n * 100, 1),
                "total_pnl": round(sum(t["pnl_usd"] for t in trades), 2),
                "avg_pnl": round(sum(t["pnl_usd"] for t in trades) / n, 4),
            }

    with open(os.path.join(base_dir, "real_engine_results.json"), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Results saved")
    print(f"\n{'='*80}")
    print("✅ Real engine backtest complete")
    print("=" * 80)


if __name__ == "__main__":
    run()
