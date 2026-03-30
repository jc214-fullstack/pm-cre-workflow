#!/usr/bin/env python3
"""
Engine Showdown — Full Backtest of All 4 Engines + PTB Delta Strategy
=====================================================================
Tests each engine with realistic PM share pricing and PnL simulation.

Engines:
  A: Ride the Wave (impulse/trend following)
  B: Buy the Discount (consolidation arb)
  C: Fade the Crowd (exhaustion/mean reversion)
  D: The Ambush (breakout pre-positioning)
  PTB: PTB-Binance Delta Strategy (data-driven from signal analysis)

Each engine gets the same data. We measure:
- When it would enter and in which direction
- Win rate, PnL, edge per trade
- Compared head-to-head
"""

import csv
import glob
import math
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple
from scipy.stats import norm
import json

from backtester import (
    load_ptb_data, load_binance_klines, build_candle_index,
    BinanceCandle, PTBMarket, fair_value_up, estimate_annual_vol
)


# ──────────────────────────────────────────────────────────────
# MARKET CONTEXT — everything computable before entry decision
# ──────────────────────────────────────────────────────────────

@dataclass
class MarketContext:
    """Full context for a single 5-min market."""
    market: PTBMarket
    epoch: int
    ptb_price: float
    outcome: str  # UP, DOWN

    # Binance prices
    binance_at_open: float  # Binance close at market open time
    binance_at_30s: float   # Binance close ~30s into market (entry point)
    binance_at_60s: float   # Binance close ~60s into market

    # PTB-Binance relationship
    ptb_delta_bps: float   # (ptb - binance) / binance * 10000
    ptb_delta_usd: float

    # Pre-market signals
    mom_1m: float
    mom_5m: float
    mom_15m: float
    mom_30m: float
    vol_5m: float
    vol_15m: float
    vol_annual: float  # for fair value calc
    range_5m_bps: float

    # Intra-market early signals (first 60s)
    early_move_bps: float
    early_direction: str  # UP or DOWN
    entry_speed: float  # bps/sec in first candle
    entry_volume_spike: float

    # Fair values at entry time (~30s in)
    fv_up_at_entry: float  # P(UP) from CDF model
    fv_down_at_entry: float

    # Time
    hour_utc: int
    is_us_hours: bool

    # Prior market
    prev_outcome: str
    prev_move_bps: float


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


def build_contexts(
    markets: List[PTBMarket],
    candle_idx: Dict[int, BinanceCandle],
) -> List[MarketContext]:
    """Build full context for each market."""
    contexts = []

    for i, m in enumerate(markets):
        if m.outcome == "FLAT":
            continue

        # Pre-market candles (30 min lookback)
        pre_candles = []
        for offset in range(30, 0, -1):
            ts = m.epoch - (offset * 60)
            c = candle_idx.get(ts)
            if c:
                pre_candles.append(c)

        if len(pre_candles) < 10:
            continue

        # Intra-market candles
        candle_at_open = candle_idx.get(m.epoch)
        candle_at_60s = candle_idx.get(m.epoch + 60)
        if not candle_at_open:
            continue

        pre_closes = [c.close for c in pre_candles]
        pre_returns = [(pre_closes[j] - pre_closes[j-1]) / pre_closes[j-1]
                       for j in range(1, len(pre_closes))]
        pre_volumes = [c.volume for c in pre_candles]

        # Momentum
        def mom(n):
            if len(pre_closes) >= n:
                return ((pre_closes[-1] - pre_closes[-n]) / pre_closes[-n]) * 100
            return 0.0

        # Volatility
        def vol(n):
            if len(pre_returns) >= n:
                return statistics.stdev(pre_returns[-n:]) * 100
            return 0.0

        vol_annual = estimate_annual_vol(pre_returns)

        # Range
        recent_5 = pre_candles[-5:]
        h5 = max(c.high for c in recent_5)
        l5 = min(c.low for c in recent_5)
        mid5 = (h5 + l5) / 2
        range_5m = ((h5 - l5) / mid5) * 10000 if mid5 > 0 else 0

        # PTB-Binance delta
        ptb_delta_usd = m.ptb_price - candle_at_open.close
        ptb_delta_bps = (ptb_delta_usd / candle_at_open.close) * 10000

        # Binance at 30s and 60s into market
        binance_30s = candle_at_open.close  # approximate: use open candle's close
        binance_60s = candle_at_60s.close if candle_at_60s else candle_at_open.close

        # Early move
        early_move = binance_60s - candle_at_open.open
        early_move_bps = (early_move / candle_at_open.open) * 10000
        early_direction = "UP" if early_move > 0 else "DOWN"
        entry_speed = abs(early_move_bps) / 60.0

        # Entry volume spike
        avg_vol_5 = statistics.mean(pre_volumes[-5:]) if len(pre_volumes) >= 5 else pre_volumes[-1]
        vol_spike = candle_at_open.volume / avg_vol_5 if avg_vol_5 > 0 else 1.0

        # Fair values at entry (~30s in, use binance price at that point)
        fv_up = fair_value_up(binance_30s, m.ptb_price, vol_annual, 270)  # 270s remaining
        fv_down = 1.0 - fv_up

        # Time
        dt = datetime.fromtimestamp(m.epoch, timezone.utc)
        hour = dt.hour

        # Previous market
        prev_outcome = markets[i-1].outcome if i > 0 else "FLAT"
        prev_move = markets[i-1].move_bps if i > 0 else 0

        contexts.append(MarketContext(
            market=m,
            epoch=m.epoch,
            ptb_price=m.ptb_price,
            outcome=m.outcome,
            binance_at_open=candle_at_open.close,
            binance_at_30s=binance_30s,
            binance_at_60s=binance_60s,
            ptb_delta_bps=ptb_delta_bps,
            ptb_delta_usd=ptb_delta_usd,
            mom_1m=mom(1), mom_5m=mom(5), mom_15m=mom(15), mom_30m=mom(30),
            vol_5m=vol(5), vol_15m=vol(15), vol_annual=vol_annual,
            range_5m_bps=range_5m,
            early_move_bps=early_move_bps,
            early_direction=early_direction,
            entry_speed=entry_speed,
            entry_volume_spike=vol_spike,
            fv_up_at_entry=fv_up,
            fv_down_at_entry=fv_down,
            hour_utc=hour,
            is_us_hours=(13 <= hour <= 21),
            prev_outcome=prev_outcome,
            prev_move_bps=prev_move,
        ))

    return contexts


# ──────────────────────────────────────────────────────────────
# ENGINE DEFINITIONS
# ──────────────────────────────────────────────────────────────

@dataclass
class TradeDecision:
    engine: str
    action: str  # "BUY_UP", "BUY_DOWN", "SKIP"
    entry_price: float  # estimated PM share price we'd pay
    confidence: float
    reason: str


def estimate_pm_ask(fv: float, side: str, regime: str, ptb_delta: float) -> float:
    """Estimate what PM would charge for a share based on fair value + market dynamics.
    
    Uses empirical observations:
    - PM shares typically trade within ±5 cents of fair value
    - During strong moves, the trending side gets overpriced by 3-8 cents
    - During consolidation, both sides trade near fair value ±2 cents
    - Thin books add 1-3 cents of slippage
    """
    # Base: fair value
    base = fv

    # Market efficiency noise: PM isn't perfectly priced
    # Shares tend to be slightly overpriced (ask > fair value) due to spread
    spread_premium = 0.02  # basic ask spread

    # During high confidence (strong moves), trending side gets bid up
    if regime == "impulse" and fv > 0.60:
        spread_premium = 0.04  # harder to buy cheap during impulse
    elif regime == "consolidation":
        spread_premium = 0.015  # tighter during boring markets
    elif regime == "exhaustion":
        spread_premium = 0.01  # counter-trend side is cheap (crowd ignoring it)

    estimated_ask = base + spread_premium

    # Clamp to realistic range
    return max(0.05, min(0.95, estimated_ask))


# ── ENGINE A: Ride the Wave ──
def engine_a_impulse(ctx: MarketContext) -> TradeDecision:
    """Trend-following during impulse moves. Enter in direction of strong momentum."""
    # Conditions: strong 5m momentum + speed confirms + volume present
    abs_mom_5m = abs(ctx.mom_5m)
    abs_early = abs(ctx.early_move_bps)

    if abs_mom_5m < 0.06:
        return TradeDecision("A_IMPULSE", "SKIP", 0, 0, "No momentum")
    if ctx.entry_speed < 0.05:
        return TradeDecision("A_IMPULSE", "SKIP", 0, 0, "Entry too slow")

    # Direction: follow the momentum
    if ctx.mom_5m > 0 and ctx.early_direction == "UP":
        direction = "BUY_UP"
        fv = ctx.fv_up_at_entry
    elif ctx.mom_5m < 0 and ctx.early_direction == "DOWN":
        direction = "BUY_DOWN"
        fv = ctx.fv_down_at_entry
    else:
        return TradeDecision("A_IMPULSE", "SKIP", 0, 0, "Mixed signals")

    entry_price = estimate_pm_ask(fv, direction, "impulse", ctx.ptb_delta_bps)

    # Skip if too expensive
    if entry_price > 0.70:
        return TradeDecision("A_IMPULSE", "SKIP", 0, 0, f"Too expensive ({entry_price:.2f})")

    confidence = min(0.9, 0.5 + abs_mom_5m * 2 + ctx.entry_speed * 3)
    return TradeDecision("A_IMPULSE", direction, entry_price, confidence,
                         f"Riding {ctx.early_direction} impulse, mom={ctx.mom_5m:.3f}%, speed={ctx.entry_speed:.3f}")


# ── ENGINE B: Buy the Discount ──
def engine_b_consolidation(ctx: MarketContext) -> TradeDecision:
    """Buy underpriced side during flat/consolidation markets."""
    abs_mom_5m = abs(ctx.mom_5m)

    # Only in low-momentum conditions
    if abs_mom_5m > 0.05:
        return TradeDecision("B_CONSOLIDATION", "SKIP", 0, 0, "Too much momentum")
    if ctx.range_5m_bps > 25:
        return TradeDecision("B_CONSOLIDATION", "SKIP", 0, 0, "Range too wide")

    # During consolidation, fair value should be near 0.50
    # Look for whichever side is cheaper
    fv_up = ctx.fv_up_at_entry
    fv_down = ctx.fv_down_at_entry
    ask_up = estimate_pm_ask(fv_up, "BUY_UP", "consolidation", ctx.ptb_delta_bps)
    ask_down = estimate_pm_ask(fv_down, "BUY_DOWN", "consolidation", ctx.ptb_delta_bps)

    # Buy the cheaper side
    if ask_up < ask_down and ask_up < 0.50:
        return TradeDecision("B_CONSOLIDATION", "BUY_UP", ask_up, 0.55,
                             f"Buying cheap UP at {ask_up:.2f} (fv={fv_up:.2f})")
    elif ask_down < ask_up and ask_down < 0.50:
        return TradeDecision("B_CONSOLIDATION", "BUY_DOWN", ask_down, 0.55,
                             f"Buying cheap DOWN at {ask_down:.2f} (fv={fv_down:.2f})")

    return TradeDecision("B_CONSOLIDATION", "SKIP", 0, 0, "No discount available")


# ── ENGINE C: Fade the Crowd ──
def engine_c_fader(ctx: MarketContext) -> TradeDecision:
    """Mean reversion — enter AGAINST exhausted moves."""
    abs_mom_5m = abs(ctx.mom_5m)

    # Need a prior move to fade
    if abs_mom_5m < 0.04:
        return TradeDecision("C_FADER", "SKIP", 0, 0, "No move to fade")

    # Exhaustion signals: momentum was strong but should be weakening
    # We use the mean-reversion finding: momentum is contrarian at 5m scale

    # Fade the 5m momentum direction
    if ctx.mom_5m > 0:
        # Price went up → fade → buy DOWN
        direction = "BUY_DOWN"
        fv = ctx.fv_down_at_entry
    else:
        direction = "BUY_UP"
        fv = ctx.fv_up_at_entry

    entry_price = estimate_pm_ask(fv, direction, "exhaustion", ctx.ptb_delta_bps)

    # Skip if counter-trend side is already expensive (market already priced reversal)
    if entry_price > 0.55:
        return TradeDecision("C_FADER", "SKIP", 0, 0, f"Counter-trend side too expensive ({entry_price:.2f})")

    # Higher confidence when momentum is stronger (bigger move to revert)
    confidence = min(0.8, 0.4 + abs_mom_5m * 3)
    return TradeDecision("C_FADER", direction, entry_price, confidence,
                         f"Fading {ctx.mom_5m:+.3f}% momentum")


# ── ENGINE D: The Ambush ──
def engine_d_ambush(ctx: MarketContext) -> TradeDecision:
    """Pre-position for breakout after consolidation."""
    abs_mom_5m = abs(ctx.mom_5m)

    # Need prior consolidation (low momentum) + sudden early move (breakout starting)
    if abs_mom_5m > 0.04:
        return TradeDecision("D_AMBUSH", "SKIP", 0, 0, "Already trending (not breakout)")
    if abs(ctx.early_move_bps) < 3:
        return TradeDecision("D_AMBUSH", "SKIP", 0, 0, "No early breakout signal")
    if ctx.entry_speed < 0.05:
        return TradeDecision("D_AMBUSH", "SKIP", 0, 0, "Breakout too slow")

    # Direction: follow the breakout
    if ctx.early_direction == "UP":
        direction = "BUY_UP"
        fv = ctx.fv_up_at_entry
    else:
        direction = "BUY_DOWN"
        fv = ctx.fv_down_at_entry

    # During breakout, shares should still be cheap (market was pricing consolidation)
    entry_price = estimate_pm_ask(fv, direction, "consolidation", ctx.ptb_delta_bps)

    if entry_price > 0.60:
        return TradeDecision("D_AMBUSH", "SKIP", 0, 0, f"Already repriced ({entry_price:.2f})")

    # Volume confirms breakout
    vol_bonus = 0.1 if ctx.entry_volume_spike > 1.5 else 0
    confidence = min(0.8, 0.45 + ctx.entry_speed * 3 + vol_bonus)
    return TradeDecision("D_AMBUSH", direction, entry_price, confidence,
                         f"Breakout {ctx.early_direction}, speed={ctx.entry_speed:.3f}")


# ── ENGINE PTB: PTB-Binance Delta Strategy ──
def engine_ptb_delta(ctx: MarketContext) -> TradeDecision:
    """Data-driven strategy based on PTB-Binance delta — the top signal from analysis."""
    delta = ctx.ptb_delta_bps

    # From signal analysis:
    # Q1 (delta < -9.6): 72% UP — buy UP
    # Q5 (delta > -1.3): 27% UP — buy DOWN
    # Q2 (delta -9.6 to -7.0): 62% UP — buy UP
    # Q4 (delta -4.9 to -1.3): 40% UP — buy DOWN

    if delta < -9.5:
        # Strong signal: Binance way above PTB → mean revert → UP
        direction = "BUY_UP"
        fv = max(ctx.fv_up_at_entry, 0.65)  # we know it should be ~72% UP
        confidence = 0.85
        reason = f"PTB delta={delta:.1f}bps (Q1 territory, 72% UP)"
    elif delta < -7.0:
        direction = "BUY_UP"
        fv = max(ctx.fv_up_at_entry, 0.58)
        confidence = 0.70
        reason = f"PTB delta={delta:.1f}bps (Q2 territory, 62% UP)"
    elif delta > -1.3:
        direction = "BUY_DOWN"
        fv = max(ctx.fv_down_at_entry, 0.65)
        confidence = 0.80
        reason = f"PTB delta={delta:.1f}bps (Q5 territory, 73% DOWN)"
    elif delta > -4.9:
        direction = "BUY_DOWN"
        fv = max(ctx.fv_down_at_entry, 0.55)
        confidence = 0.65
        reason = f"PTB delta={delta:.1f}bps (Q4 territory, 60% DOWN)"
    else:
        # Q3 (delta -7.0 to -4.9): 50/50, no edge
        return TradeDecision("PTB_DELTA", "SKIP", 0, 0,
                             f"PTB delta={delta:.1f}bps (Q3 territory, coin flip)")

    # Estimate PM ask — use fair value model since we don't have real PM book data
    entry_price = estimate_pm_ask(fv if direction == "BUY_UP" else (1 - fv),
                                  direction, "impulse" if abs(delta) > 9 else "consolidation",
                                  delta)

    # Continuation filters from momentum analysis:
    # Speed > 0.08 bps/sec and volume spike > 1.2 boost confidence
    if ctx.entry_speed > 0.10 and ctx.entry_volume_spike > 1.5:
        confidence = min(0.95, confidence + 0.10)
        reason += " + speed+volume confirmed"

    if entry_price > 0.75:
        return TradeDecision("PTB_DELTA", "SKIP", 0, 0, f"Too expensive ({entry_price:.2f})")

    return TradeDecision("PTB_DELTA", direction, entry_price, confidence, reason)


# ── ENGINE PTB+CONTINUATION: Combined strategy ──
def engine_ptb_continuation(ctx: MarketContext) -> TradeDecision:
    """PTB Delta + Continuation filters — most selective, highest confidence."""
    delta = ctx.ptb_delta_bps

    # Strong PTB signal required
    if -9.5 < delta < -1.3:
        if -7.0 < delta < -4.9:
            return TradeDecision("PTB_CONT", "SKIP", 0, 0, "PTB in dead zone")

    # PTB direction
    if delta < -7.0:
        ptb_direction = "UP"
    elif delta > -4.9:
        ptb_direction = "DOWN"
    else:
        return TradeDecision("PTB_CONT", "SKIP", 0, 0, "Weak PTB signal")

    # Continuation filters:
    # 1. Entry speed must be decent
    if ctx.entry_speed < 0.03:
        return TradeDecision("PTB_CONT", "SKIP", 0, 0, "Entry speed too low for confirmation")

    # 2. Early direction should align with PTB prediction (or at least not oppose it)
    if (ptb_direction == "UP" and ctx.early_move_bps < -5) or \
       (ptb_direction == "DOWN" and ctx.early_move_bps > 5):
        return TradeDecision("PTB_CONT", "SKIP", 0, 0, "Early move opposes PTB signal")

    # 3. Volume spike helps
    vol_confirmed = ctx.entry_volume_spike > 1.2

    direction = f"BUY_{ptb_direction}"
    fv = ctx.fv_up_at_entry if ptb_direction == "UP" else ctx.fv_down_at_entry

    # Use PTB-implied probability instead of CDF fair value
    if delta < -9.5:
        implied_prob = 0.72
    elif delta < -7.0:
        implied_prob = 0.62
    elif delta > -1.3:
        implied_prob = 0.73  # DOWN probability
    else:
        implied_prob = 0.60

    entry_price = estimate_pm_ask(max(fv, implied_prob - 0.10),
                                  direction, "impulse" if abs(delta) > 9 else "consolidation",
                                  delta)

    if entry_price > 0.70:
        return TradeDecision("PTB_CONT", "SKIP", 0, 0, f"Too expensive ({entry_price:.2f})")

    confidence = implied_prob
    if vol_confirmed:
        confidence = min(0.95, confidence + 0.05)

    return TradeDecision("PTB_CONT", direction, entry_price, confidence,
                         f"PTB delta={delta:.1f}bps → {ptb_direction}" +
                         (f" + vol confirmed" if vol_confirmed else ""))


# ──────────────────────────────────────────────────────────────
# SIMULATION
# ──────────────────────────────────────────────────────────────

@dataclass
class TradeResult:
    engine: str
    epoch: int
    action: str
    entry_price: float
    confidence: float
    outcome: str  # actual market outcome
    won: bool
    pnl_per_share: float
    shares: int
    pnl_usd: float
    reason: str


def simulate_pnl(decision: TradeDecision, ctx: MarketContext, bet_size: float = 10.0) -> Optional[TradeResult]:
    """Simulate trade PnL."""
    if decision.action == "SKIP":
        return None

    entry_side = decision.action.replace("BUY_", "")
    entry_price = decision.entry_price
    shares = max(1, int(bet_size / entry_price))

    won = (entry_side == ctx.outcome)
    pnl_per_share = (1.0 - entry_price) if won else (-entry_price)

    # Apply 2% PM fee on winnings
    if won:
        pnl_per_share *= 0.98

    pnl_usd = pnl_per_share * shares

    return TradeResult(
        engine=decision.engine,
        epoch=ctx.epoch,
        action=decision.action,
        entry_price=entry_price,
        confidence=decision.confidence,
        outcome=ctx.outcome,
        won=won,
        pnl_per_share=pnl_per_share,
        shares=shares,
        pnl_usd=pnl_usd,
        reason=decision.reason,
    )


def run_showdown():
    print("=" * 80)
    print("ENGINE SHOWDOWN — All Engines vs PTB Delta Strategy")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)

    print(f"\nBuilding market contexts...")
    contexts = build_contexts(markets, candle_idx)
    print(f"Built {len(contexts)} market contexts\n")

    # Run all engines
    engines = {
        "A_IMPULSE": engine_a_impulse,
        "B_CONSOLIDATION": engine_b_consolidation,
        "C_FADER": engine_c_fader,
        "D_AMBUSH": engine_d_ambush,
        "PTB_DELTA": engine_ptb_delta,
        "PTB_CONT": engine_ptb_continuation,
    }

    engine_results: Dict[str, List[TradeResult]] = {name: [] for name in engines}
    engine_skips: Dict[str, int] = {name: 0 for name in engines}

    for ctx in contexts:
        for name, func in engines.items():
            decision = func(ctx)
            trade = simulate_pnl(decision, ctx)
            if trade:
                engine_results[name].append(trade)
            else:
                engine_skips[name] += 1

    # ── RESULTS ──
    total_markets = len(contexts)

    print("=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    print(f"\nTotal markets: {total_markets}")
    print(f"\n{'Engine':<18} {'Trades':>6} {'Skip%':>6} {'Wins':>5} {'WR%':>6} "
          f"{'PnL':>9} {'Avg Win':>8} {'Avg Loss':>9} {'Edge/Trade':>10} {'Sharpe':>7}")
    print("-" * 100)

    engine_summaries = {}
    for name in engines:
        trades = engine_results[name]
        skips = engine_skips[name]
        n = len(trades)

        if n == 0:
            print(f"{name:<18} {'0':>6} {skips/total_markets*100:>5.1f}% — no trades —")
            continue

        wins = sum(1 for t in trades if t.won)
        losses = n - wins
        total_pnl = sum(t.pnl_usd for t in trades)
        win_pnls = [t.pnl_usd for t in trades if t.won]
        loss_pnls = [t.pnl_usd for t in trades if not t.won]
        avg_win = statistics.mean(win_pnls) if win_pnls else 0
        avg_loss = statistics.mean(loss_pnls) if loss_pnls else 0
        avg_pnl = total_pnl / n
        all_pnls = [t.pnl_usd for t in trades]
        sharpe = (statistics.mean(all_pnls) / statistics.stdev(all_pnls) * math.sqrt(n)) if len(all_pnls) > 1 and statistics.stdev(all_pnls) > 0 else 0

        skip_pct = skips / total_markets * 100
        wr = wins / n * 100

        print(f"{name:<18} {n:>6} {skip_pct:>5.1f}% {wins:>5} {wr:>5.1f}% "
              f"${total_pnl:>8.2f} ${avg_win:>7.2f} ${avg_loss:>8.2f} ${avg_pnl:>9.4f} {sharpe:>6.2f}")

        engine_summaries[name] = {
            "trades": n,
            "skip_pct": round(skip_pct, 1),
            "wins": wins,
            "win_rate": round(wr, 1),
            "total_pnl": round(total_pnl, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "edge_per_trade": round(avg_pnl, 4),
            "sharpe": round(sharpe, 2),
        }

    # ── EQUITY CURVES ──
    print(f"\n{'='*80}")
    print("EQUITY CURVES ($10/trade, $485 starting bankroll)")
    print("=" * 80)

    for name in engines:
        trades = engine_results[name]
        if not trades:
            continue
        equity = 485.0
        peak = equity
        max_dd = 0
        equity_points = [equity]
        for t in trades:
            equity += t.pnl_usd
            equity_points.append(equity)
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak * 100
            if dd > max_dd:
                max_dd = dd

        print(f"\n  {name}:")
        print(f"    Start: $485.00 → End: ${equity:.2f} ({(equity-485)/485*100:+.1f}%)")
        print(f"    Max drawdown: {max_dd:.1f}%")
        print(f"    Peak: ${peak:.2f}")

        # Mini equity curve visualization
        n_points = min(50, len(equity_points))
        step = max(1, len(equity_points) // n_points)
        sampled = equity_points[::step]
        min_eq = min(sampled)
        max_eq = max(sampled)
        range_eq = max_eq - min_eq if max_eq > min_eq else 1
        bars = []
        for v in sampled:
            bar_len = int((v - min_eq) / range_eq * 30)
            bars.append("█" * bar_len)
        print(f"    {'$'+str(int(min_eq)):>8} |{'|'.join([''] * 1)}{'$'+str(int(max_eq)):>8}")
        for j, bar in enumerate(bars[:20]):  # show first 20 points
            print(f"    {bar}")

    # ── HEAD-TO-HEAD COMPARISON ──
    print(f"\n{'='*80}")
    print("HEAD-TO-HEAD: On markets where MULTIPLE engines trade")
    print("=" * 80)

    # Find markets where both PTB_DELTA and each other engine traded
    ptb_by_epoch = {t.epoch: t for t in engine_results.get("PTB_DELTA", [])}

    for name in ["A_IMPULSE", "B_CONSOLIDATION", "C_FADER", "D_AMBUSH"]:
        trades = engine_results.get(name, [])
        overlap = [(t, ptb_by_epoch[t.epoch]) for t in trades if t.epoch in ptb_by_epoch]
        if not overlap:
            continue

        engine_wins = sum(1 for e, p in overlap if e.won and not p.won)
        ptb_wins = sum(1 for e, p in overlap if p.won and not e.won)
        both_win = sum(1 for e, p in overlap if e.won and p.won)
        both_lose = sum(1 for e, p in overlap if not e.won and not p.won)
        e_pnl = sum(e.pnl_usd for e, _ in overlap)
        p_pnl = sum(p.pnl_usd for _, p in overlap)

        print(f"\n  {name} vs PTB_DELTA ({len(overlap)} shared markets):")
        print(f"    {name} wins alone: {engine_wins}, PTB wins alone: {ptb_wins}")
        print(f"    Both win: {both_win}, Both lose: {both_lose}")
        print(f"    {name} PnL: ${e_pnl:.2f}, PTB PnL: ${p_pnl:.2f}")
        print(f"    Agreement rate: {(both_win+both_lose)/len(overlap)*100:.1f}%")

    # ── DIRECTION ANALYSIS ──
    print(f"\n{'='*80}")
    print("DIRECTION ACCURACY (did the engine pick the right side?)")
    print("=" * 80)

    for name in engines:
        trades = engine_results[name]
        if not trades:
            continue
        up_trades = [t for t in trades if t.action == "BUY_UP"]
        down_trades = [t for t in trades if t.action == "BUY_DOWN"]
        up_correct = sum(1 for t in up_trades if t.won)
        dn_correct = sum(1 for t in down_trades if t.won)

        print(f"\n  {name}:")
        if up_trades:
            print(f"    BUY_UP:   {len(up_trades):>4} trades, {up_correct/len(up_trades)*100:.1f}% correct")
        if down_trades:
            print(f"    BUY_DOWN: {len(down_trades):>4} trades, {dn_correct/len(down_trades)*100:.1f}% correct")

    # ── BEST COMBINATION ──
    print(f"\n{'='*80}")
    print("OPTIMAL STRATEGY: What if we use PTB_DELTA but filter with continuation signals?")
    print("=" * 80)

    ptb_cont_trades = engine_results.get("PTB_CONT", [])
    ptb_trades = engine_results.get("PTB_DELTA", [])

    if ptb_cont_trades and ptb_trades:
        print(f"\n  PTB_DELTA (broad):       {len(ptb_trades)} trades, "
              f"WR={sum(1 for t in ptb_trades if t.won)/len(ptb_trades)*100:.1f}%, "
              f"PnL=${sum(t.pnl_usd for t in ptb_trades):.2f}")
        print(f"  PTB+CONTINUATION (selective): {len(ptb_cont_trades)} trades, "
              f"WR={sum(1 for t in ptb_cont_trades if t.won)/len(ptb_cont_trades)*100:.1f}%, "
              f"PnL=${sum(t.pnl_usd for t in ptb_cont_trades):.2f}")
        print(f"  Edge improvement: "
              f"${sum(t.pnl_usd for t in ptb_cont_trades)/len(ptb_cont_trades):.4f}/trade "
              f"vs ${sum(t.pnl_usd for t in ptb_trades)/len(ptb_trades):.4f}/trade")

    # Save
    results_file = os.path.join(base_dir, "engine_showdown_results.json")
    with open(results_file, "w") as f:
        json.dump({
            "run_time": datetime.now(timezone.utc).isoformat(),
            "total_markets": total_markets,
            "engine_summaries": engine_summaries,
        }, f, indent=2)
    print(f"\n💾 Results saved to {results_file}")

    print(f"\n{'='*80}")
    print("✅ Engine showdown complete")
    print("=" * 80)


if __name__ == "__main__":
    run_showdown()
