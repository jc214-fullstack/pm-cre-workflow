#!/usr/bin/env python3
"""
PM 5-Min BTC Backtester
========================
Uses PTB scraper data (Google Sheet export) + Binance 1m klines
to backtest regime-based trading engines.

Data sources:
- ptb_data.csv: epoch, market_name, ptb_price, time_open, timestamp, url
- binance_data/BTCUSDT-1m-YYYY-MM-DD.csv: Binance 1m klines

Output: regime classification accuracy, engine simulation results, edge analysis.
"""

import csv
import glob
import json
import math
import os
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import List, Optional, Dict, Tuple
from scipy.stats import norm  # for CDF fair value

# ──────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────

@dataclass
class PTBMarket:
    epoch: int
    market_name: str
    ptb_price: float  # BTC price at market open (Chainlink/PTB)
    time_open: str
    close_price: float = 0.0  # filled from next market's open
    outcome: str = ""  # "UP" or "DOWN"
    move_bps: float = 0.0  # basis points of move

@dataclass
class BinanceCandle:
    open_time: int  # unix seconds
    open: float
    high: float
    low: float
    close: float
    volume: float
    trades: int


def load_ptb_data(path: str) -> List[PTBMarket]:
    """Load PTB data and compute outcomes from consecutive markets."""
    markets = []
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if not row or not row[0].strip():
                continue
            markets.append(PTBMarket(
                epoch=int(row[0]),
                market_name=row[1],
                ptb_price=float(row[2]),
                time_open=row[3],
            ))

    # Sort by epoch
    markets.sort(key=lambda m: m.epoch)

    # Compute outcomes: close = next market's open price
    for i in range(len(markets) - 1):
        markets[i].close_price = markets[i + 1].ptb_price
        diff = markets[i].close_price - markets[i].ptb_price
        markets[i].outcome = "UP" if diff > 0 else "DOWN" if diff < 0 else "FLAT"
        markets[i].move_bps = (diff / markets[i].ptb_price) * 10000

    # Last market has no close yet
    markets = markets[:-1]
    return markets


def load_binance_klines(data_dir: str) -> List[BinanceCandle]:
    """Load all Binance 1m klines from CSV files."""
    candles = []
    for fpath in sorted(glob.glob(os.path.join(data_dir, "BTCUSDT-1m-*.csv"))):
        with open(fpath) as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                # Binance format: open_time, open, high, low, close, volume,
                #                 close_time, quote_vol, trades, taker_buy_vol, taker_buy_quote, ignore
                # Timestamps may be milliseconds or microseconds
                ts = int(row[0])
                if ts > 1e15:  # microseconds
                    ts = ts // 1_000_000
                elif ts > 1e12:  # milliseconds
                    ts = ts // 1000

                candles.append(BinanceCandle(
                    open_time=ts,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]),
                    trades=int(row[8]),
                ))
    candles.sort(key=lambda c: c.open_time)
    return candles


def build_candle_index(candles: List[BinanceCandle]) -> Dict[int, BinanceCandle]:
    """Index candles by open_time for O(1) lookup."""
    return {c.open_time: c for c in candles}


# ──────────────────────────────────────────────────────────────
# REGIME CLASSIFIER
# ──────────────────────────────────────────────────────────────

@dataclass
class RegimeContext:
    """Context computed from BTC price action BEFORE a market opens."""
    regime: str  # IMPULSE, CONSOLIDATION, EXHAUSTION, BREAKOUT
    momentum_1m: float  # 1-min price change % leading into market
    momentum_5m: float  # 5-min price change %
    momentum_15m: float  # 15-min price change %
    vol_5m: float  # realized vol over last 5 min (stdev of 1m returns)
    vol_15m: float  # realized vol over last 15 min
    trend_direction: str  # "UP" or "DOWN" based on 15m momentum
    is_decelerating: bool  # momentum weakening
    range_5m_bps: float  # high-low range in last 5 min (bps)


def classify_regime(
    market_epoch: int,
    candle_idx: Dict[int, BinanceCandle],
) -> Optional[RegimeContext]:
    """Classify BTC regime from 1m candles before market opens."""
    # Get 15 candles before market open (15 minutes of history)
    lookback_candles = []
    for offset in range(15, 0, -1):
        ts = market_epoch - (offset * 60)
        c = candle_idx.get(ts)
        if c:
            lookback_candles.append(c)

    if len(lookback_candles) < 5:
        return None

    # Compute returns
    closes = [c.close for c in lookback_candles]
    returns_1m = []
    for i in range(1, len(closes)):
        ret = (closes[i] - closes[i - 1]) / closes[i - 1]
        returns_1m.append(ret)

    if len(returns_1m) < 4:
        return None

    # Momentum at different timeframes
    momentum_1m = returns_1m[-1] * 100  # last 1-min return as %
    momentum_5m = ((closes[-1] - closes[max(0, -6)]) / closes[max(0, -6)]) * 100 if len(closes) >= 5 else 0
    price_5m_ago = closes[-5] if len(closes) >= 5 else closes[0]
    price_15m_ago = closes[0]
    momentum_5m = ((closes[-1] - price_5m_ago) / price_5m_ago) * 100
    momentum_15m = ((closes[-1] - price_15m_ago) / price_15m_ago) * 100

    # Volatility (stdev of 1m returns)
    vol_5m = statistics.stdev(returns_1m[-5:]) * 100 if len(returns_1m) >= 5 else 0
    vol_15m = statistics.stdev(returns_1m) * 100

    # Range in last 5 min
    recent_candles = lookback_candles[-5:]
    high_5m = max(c.high for c in recent_candles)
    low_5m = min(c.low for c in recent_candles)
    mid_5m = (high_5m + low_5m) / 2
    range_5m_bps = ((high_5m - low_5m) / mid_5m) * 10000

    # Deceleration: is the most recent momentum smaller than prior?
    recent_abs = [abs(r) for r in returns_1m[-3:]]
    is_decelerating = len(recent_abs) >= 3 and recent_abs[-1] < recent_abs[-2] < recent_abs[-3]

    trend_direction = "UP" if momentum_5m > 0 else "DOWN"

    # ── Classification logic ──
    abs_mom_1m = abs(momentum_1m)
    abs_mom_5m = abs(momentum_5m)

    if abs_mom_5m > 0.10 and not is_decelerating:
        # Strong sustained move, not weakening
        regime = "IMPULSE"
    elif abs_mom_5m > 0.08 and is_decelerating:
        # Was moving but now slowing down
        regime = "EXHAUSTION"
    elif range_5m_bps < 15 and vol_5m < 0.02:
        # Very tight range, low vol
        if abs_mom_1m > 0.05:
            # Sudden spike after consolidation
            regime = "BREAKOUT"
        else:
            regime = "CONSOLIDATION"
    elif range_5m_bps < 25 and abs_mom_1m > 0.06:
        # Was tight, now breaking
        regime = "BREAKOUT"
    else:
        # Default: check if it's more impulse-like or consolidation-like
        if abs_mom_5m > 0.06:
            regime = "IMPULSE"
        elif range_5m_bps < 30:
            regime = "CONSOLIDATION"
        else:
            regime = "CONSOLIDATION"  # noisy but not trending

    return RegimeContext(
        regime=regime,
        momentum_1m=momentum_1m,
        momentum_5m=momentum_5m,
        momentum_15m=momentum_15m,
        vol_5m=vol_5m,
        vol_15m=vol_15m,
        trend_direction=trend_direction,
        is_decelerating=is_decelerating,
        range_5m_bps=range_5m_bps,
    )


# ──────────────────────────────────────────────────────────────
# FAIR VALUE MODEL
# ──────────────────────────────────────────────────────────────

def fair_value_up(current_price: float, strike: float, vol_annual: float, ttc_seconds: float) -> float:
    """Binary option fair value: P(price > strike at expiry).
    
    Uses normal CDF: Φ((current - strike) / (σ * √T))
    vol_annual: annualized BTC volatility (e.g., 0.50 = 50%)
    ttc_seconds: time to close in seconds
    """
    if ttc_seconds <= 0:
        return 1.0 if current_price > strike else 0.0

    # Convert annual vol to per-second vol
    seconds_per_year = 365.25 * 24 * 3600
    vol_per_second = vol_annual / math.sqrt(seconds_per_year)
    vol_window = vol_per_second * math.sqrt(ttc_seconds)

    if vol_window <= 0:
        return 1.0 if current_price > strike else 0.0

    d = (current_price - strike) / (strike * vol_window)
    return norm.cdf(d)


def estimate_annual_vol(returns_1m: List[float]) -> float:
    """Estimate annualized vol from 1-minute returns."""
    if len(returns_1m) < 5:
        return 0.50  # default 50%
    std_1m = statistics.stdev(returns_1m)
    # Annualize: multiply by sqrt(minutes_per_year)
    minutes_per_year = 365.25 * 24 * 60
    return std_1m * math.sqrt(minutes_per_year)


# ──────────────────────────────────────────────────────────────
# ENGINE SIMULATIONS
# ──────────────────────────────────────────────────────────────

@dataclass
class EngineDecision:
    engine: str
    action: str  # "ENTER_UP", "ENTER_DOWN", "SKIP"
    confidence: float
    fair_value_up: float
    estimated_ask: float
    theoretical_edge: float
    reason: str


def simulate_engine_a_impulse(
    ctx: RegimeContext,
    ptb_price: float,  # market open/strike
    binance_price: float,  # current Binance price at ~15s into market
    vol_annual: float,
    ttc: float = 270,  # seconds remaining when we'd enter
) -> EngineDecision:
    """Engine A: Ride the Wave — exploit Chainlink lag during impulse."""
    fv_up = fair_value_up(binance_price, ptb_price, vol_annual, ttc)
    fv_down = 1.0 - fv_up

    # Estimate what PM would charge (fair value + slight retail premium toward the trend)
    # During impulse, retail chases → trending side overpriced, counter-trend underpriced
    if ctx.trend_direction == "UP":
        # Up shares expensive, Down shares cheap
        est_ask_up = min(fv_up + 0.03, 0.95)
        est_ask_down = max(fv_down - 0.02, 0.05)
        # We want to buy the side that's underpriced
        edge_up = fv_up - est_ask_up
        edge_down = fv_down - est_ask_down
    else:
        est_ask_up = max(fv_up - 0.02, 0.05)
        est_ask_down = min(fv_down + 0.03, 0.95)
        edge_up = fv_up - est_ask_up
        edge_down = fv_down - est_ask_down

    # Enter the trending direction (riding the lag)
    if ctx.trend_direction == "UP" and fv_up > 0.55:
        # Chainlink lag: Binance already moved up, PM/Chainlink hasn't caught up
        # Buy Up shares — but only if they're not already overpriced
        if edge_up > 0.04:
            return EngineDecision("A_IMPULSE", "ENTER_UP", min(fv_up, 0.95), fv_up, est_ask_up, edge_up, "Riding UP impulse, Binance leading")
        elif edge_down > 0.06:
            return EngineDecision("A_IMPULSE", "ENTER_DOWN", 0.5, fv_up, est_ask_down, edge_down, "Impulse UP but Down underpriced")

    elif ctx.trend_direction == "DOWN" and fv_down > 0.55:
        if edge_down > 0.04:
            return EngineDecision("A_IMPULSE", "ENTER_DOWN", min(fv_down, 0.95), fv_up, est_ask_down, edge_down, "Riding DOWN impulse, Binance leading")
        elif edge_up > 0.06:
            return EngineDecision("A_IMPULSE", "ENTER_UP", 0.5, fv_up, est_ask_up, edge_up, "Impulse DOWN but Up underpriced")

    return EngineDecision("A_IMPULSE", "SKIP", 0.0, fv_up, 0.0, 0.0, "No impulse edge")


def simulate_engine_b_consolidation(
    ctx: RegimeContext,
    ptb_price: float,
    binance_price: float,
    vol_annual: float,
    ttc: float = 270,
) -> EngineDecision:
    """Engine B: Buy the Discount — arb mispricing in flat markets."""
    fv_up = fair_value_up(binance_price, ptb_price, vol_annual, ttc)
    fv_down = 1.0 - fv_up

    # In consolidation, fair value should be near 0.50
    # But retail mispricing creates discounts
    # Simulate: one side randomly underpriced by 3-8 cents
    # We model this conservatively — assume we can find shares at fair_value - 0.04

    # The edge in consolidation is buying below fair value
    # With BTC flat, fair_value ≈ 0.50, so anything < 0.46 is a buy
    cheap_side_price = min(fv_up, fv_down) - 0.04  # conservative discount estimate
    cheap_side = "UP" if fv_up < fv_down else "DOWN"
    cheap_fv = fv_up if cheap_side == "UP" else fv_down

    edge = cheap_fv - cheap_side_price
    if edge > 0.03 and cheap_side_price < 0.48:
        action = f"ENTER_{cheap_side}"
        return EngineDecision("B_CONSOLIDATION", action, 0.65, fv_up, cheap_side_price, edge, f"Flat market, {cheap_side} discounted")

    return EngineDecision("B_CONSOLIDATION", "SKIP", 0.0, fv_up, 0.0, 0.0, "No consolidation discount")


def simulate_engine_c_fader(
    ctx: RegimeContext,
    ptb_price: float,
    binance_price: float,
    vol_annual: float,
    ttc: float = 270,
) -> EngineDecision:
    """Engine C: Fade the Crowd — counter-trend on exhaustion."""
    fv_up = fair_value_up(binance_price, ptb_price, vol_annual, ttc)
    fv_down = 1.0 - fv_up

    # Exhaustion: trend was strong but weakening
    # The crowd is pricing continuation, but reversal is likely
    # Enter AGAINST the dying trend
    if ctx.trend_direction == "UP":
        # Crowd expects UP to continue → Down shares are cheap
        # But momentum is dying → Down has better odds than market thinks
        est_ask_down = max(fv_down - 0.05, 0.05)  # crowd underpricing reversal
        edge = 0.50 - est_ask_down  # mean-revert assumption: true odds closer to 50/50
        if edge > 0.05 and est_ask_down < 0.45:
            return EngineDecision("C_FADER", "ENTER_DOWN", 0.60, fv_up, est_ask_down, edge, "Fading exhausted UP trend")
    else:
        est_ask_up = max(fv_up - 0.05, 0.05)
        edge = 0.50 - est_ask_up
        if edge > 0.05 and est_ask_up < 0.45:
            return EngineDecision("C_FADER", "ENTER_UP", 0.60, fv_up, est_ask_up, edge, "Fading exhausted DOWN trend")

    return EngineDecision("C_FADER", "SKIP", 0.0, fv_up, 0.0, 0.0, "No exhaustion fade opportunity")


def simulate_engine_d_ambush(
    ctx: RegimeContext,
    ptb_price: float,
    binance_price: float,
    vol_annual: float,
    ttc: float = 270,
) -> EngineDecision:
    """Engine D: The Ambush — pre-position before breakout."""
    fv_up = fair_value_up(binance_price, ptb_price, vol_annual, ttc)

    # Breakout: was consolidating, now breaking
    # We can enter cheap because market hasn't repriced yet
    # Direction from the breakout direction (momentum_1m)
    if ctx.momentum_1m > 0:
        # Breaking upward
        est_ask = max(fv_up - 0.06, 0.05)  # still priced for consolidation
        edge = fv_up - est_ask
        if edge > 0.06:
            return EngineDecision("D_AMBUSH", "ENTER_UP", 0.55, fv_up, est_ask, edge, "Breakout UP, buying before reprice")
    else:
        fv_down = 1.0 - fv_up
        est_ask = max(fv_down - 0.06, 0.05)
        edge = fv_down - est_ask
        if edge > 0.06:
            return EngineDecision("D_AMBUSH", "ENTER_DOWN", 0.55, fv_up, est_ask, edge, "Breakout DOWN, buying before reprice")

    return EngineDecision("D_AMBUSH", "SKIP", 0.0, fv_up, 0.0, 0.0, "No breakout setup")


# ──────────────────────────────────────────────────────────────
# PnL SIMULATION
# ──────────────────────────────────────────────────────────────

@dataclass
class TradeResult:
    market_epoch: int
    regime: str
    engine: str
    action: str
    entry_price: float
    fair_value: float
    theoretical_edge: float
    outcome: str  # actual market outcome
    won: bool
    pnl_per_share: float  # if won: 1.0 - entry_price, if lost: -entry_price
    shares: int
    pnl_usd: float
    reason: str


def simulate_trade(decision: EngineDecision, market: PTBMarket, bankroll: float) -> Optional[TradeResult]:
    """Simulate trade outcome given engine decision and actual market result."""
    if decision.action == "SKIP":
        return None

    entry_side = decision.action.replace("ENTER_", "")
    entry_price = decision.estimated_ask

    # Fixed position sizing: $10 per trade (matching current bot behavior)
    # Kelly can be layered on later once we have calibrated win rates
    bet_size = 10.0
    shares = max(1, int(bet_size / entry_price))

    won = (entry_side == market.outcome)
    if won:
        pnl_per_share = 1.0 - entry_price
    else:
        pnl_per_share = -entry_price

    # Account for hedge possibility (simplified: if we got arb sum < 1.0, reduce loss)
    # For now, model without hedge — worst case scenario
    pnl_usd = pnl_per_share * shares

    return TradeResult(
        market_epoch=market.epoch,
        regime=decision.engine.split("_")[0] if "_" in decision.engine else decision.engine,
        engine=decision.engine,
        action=decision.action,
        entry_price=entry_price,
        fair_value=decision.fair_value_up,
        theoretical_edge=decision.theoretical_edge,
        outcome=market.outcome,
        won=won,
        pnl_per_share=pnl_per_share,
        shares=shares,
        pnl_usd=pnl_usd,
        reason=decision.reason,
    )


# ──────────────────────────────────────────────────────────────
# CHAINLINK LAG ANALYSIS
# ──────────────────────────────────────────────────────────────

def analyze_chainlink_lag(markets: List[PTBMarket], candle_idx: Dict[int, BinanceCandle]) -> Dict:
    """Compare PTB (Chainlink) prices to Binance prices at same timestamps."""
    deltas = []
    for m in markets:
        # Find Binance candle at market open time
        binance_c = candle_idx.get(m.epoch)
        if not binance_c:
            # Try nearby timestamps
            for offset in [-60, 60, -120, 120]:
                binance_c = candle_idx.get(m.epoch + offset)
                if binance_c:
                    break
        if binance_c:
            delta = m.ptb_price - binance_c.close
            delta_bps = (delta / binance_c.close) * 10000
            deltas.append({
                "epoch": m.epoch,
                "ptb": m.ptb_price,
                "binance": binance_c.close,
                "delta_usd": round(delta, 2),
                "delta_bps": round(delta_bps, 2),
            })

    if not deltas:
        return {"error": "No matching data"}

    abs_deltas_bps = [abs(d["delta_bps"]) for d in deltas]
    signed_deltas = [d["delta_usd"] for d in deltas]

    return {
        "sample_size": len(deltas),
        "mean_abs_delta_bps": round(statistics.mean(abs_deltas_bps), 2),
        "median_abs_delta_bps": round(statistics.median(abs_deltas_bps), 2),
        "max_abs_delta_bps": round(max(abs_deltas_bps), 2),
        "mean_signed_delta_usd": round(statistics.mean(signed_deltas), 2),
        "stdev_delta_usd": round(statistics.stdev(signed_deltas), 2) if len(signed_deltas) > 1 else 0,
        "pct_ptb_above_binance": round(sum(1 for d in deltas if d["delta_usd"] > 0) / len(deltas) * 100, 1),
    }


# ──────────────────────────────────────────────────────────────
# MAIN BACKTEST
# ──────────────────────────────────────────────────────────────

def run_backtest():
    print("=" * 70)
    print("PM 5-Min BTC Backtester")
    print("=" * 70)

    # Load data
    base_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n📦 Loading data...")
    markets = load_ptb_data(os.path.join(base_dir, "ptb_data.csv"))
    print(f"   PTB markets: {len(markets)}")

    candles = load_binance_klines(os.path.join(base_dir, "binance_data"))
    candle_idx = build_candle_index(candles)
    print(f"   Binance 1m candles: {len(candles)}")

    first_dt = datetime.fromtimestamp(markets[0].epoch, timezone.utc)
    last_dt = datetime.fromtimestamp(markets[-1].epoch, timezone.utc)
    print(f"   Date range: {first_dt.strftime('%Y-%m-%d %H:%M')} to {last_dt.strftime('%Y-%m-%d %H:%M')} UTC")

    # ── SECTION 1: Basic Market Stats ──
    print("\n" + "=" * 70)
    print("📊 SECTION 1: BASIC MARKET STATS")
    print("=" * 70)

    up_count = sum(1 for m in markets if m.outcome == "UP")
    down_count = sum(1 for m in markets if m.outcome == "DOWN")
    flat_count = sum(1 for m in markets if m.outcome == "FLAT")
    moves = [abs(m.move_bps) for m in markets]

    print(f"\n   Total markets: {len(markets)}")
    print(f"   UP: {up_count} ({up_count/len(markets)*100:.1f}%)")
    print(f"   DOWN: {down_count} ({down_count/len(markets)*100:.1f}%)")
    print(f"   FLAT: {flat_count}")
    print(f"\n   Move size (bps):")
    print(f"     Mean: {statistics.mean(moves):.2f}")
    print(f"     Median: {statistics.median(moves):.2f}")
    print(f"     Stdev: {statistics.stdev(moves):.2f}")
    print(f"     Max: {max(moves):.2f}")
    print(f"     <5 bps (tiny): {sum(1 for m in moves if m < 5)}/{len(moves)} ({sum(1 for m in moves if m < 5)/len(moves)*100:.1f}%)")
    print(f"     >20 bps (big): {sum(1 for m in moves if m > 20)}/{len(moves)} ({sum(1 for m in moves if m > 20)/len(moves)*100:.1f}%)")

    # Autocorrelation: does UP predict next UP?
    streak_same = sum(1 for i in range(1, len(markets)) if markets[i].outcome == markets[i-1].outcome)
    print(f"\n   Autocorrelation (same as prev): {streak_same}/{len(markets)-1} ({streak_same/(len(markets)-1)*100:.1f}%)")
    print(f"   (50% = random, >55% = trending, <45% = mean-reverting)")

    # ── SECTION 2: Chainlink Lag Analysis ──
    print("\n" + "=" * 70)
    print("📊 SECTION 2: CHAINLINK LAG ANALYSIS")
    print("=" * 70)

    lag = analyze_chainlink_lag(markets, candle_idx)
    for k, v in lag.items():
        print(f"   {k}: {v}")

    # ── SECTION 3: Regime Classification ──
    print("\n" + "=" * 70)
    print("📊 SECTION 3: REGIME CLASSIFICATION")
    print("=" * 70)

    regime_counts = {"IMPULSE": 0, "CONSOLIDATION": 0, "EXHAUSTION": 0, "BREAKOUT": 0, "UNKNOWN": 0}
    regime_outcomes = {r: {"UP": 0, "DOWN": 0, "FLAT": 0} for r in regime_counts}
    regime_move_sizes = {r: [] for r in regime_counts}
    classified_markets = []

    for m in markets:
        ctx = classify_regime(m.epoch, candle_idx)
        if ctx is None:
            regime_counts["UNKNOWN"] += 1
            continue

        regime_counts[ctx.regime] += 1
        regime_outcomes[ctx.regime][m.outcome] += 1
        regime_move_sizes[ctx.regime].append(abs(m.move_bps))
        classified_markets.append((m, ctx))

    print(f"\n   Classified: {len(classified_markets)}/{len(markets)}")
    print(f"\n   {'Regime':<16} {'Count':>6} {'%':>6}  {'UP%':>6} {'DOWN%':>6}  {'Avg Move':>9} {'Med Move':>9}")
    print(f"   {'-'*14}  {'-'*5}  {'-'*5}  {'-'*5}  {'-'*5}  {'-'*8}  {'-'*8}")

    for regime in ["IMPULSE", "CONSOLIDATION", "EXHAUSTION", "BREAKOUT"]:
        cnt = regime_counts[regime]
        if cnt == 0:
            continue
        pct = cnt / len(classified_markets) * 100
        up_pct = regime_outcomes[regime]["UP"] / cnt * 100
        dn_pct = regime_outcomes[regime]["DOWN"] / cnt * 100
        avg_mv = statistics.mean(regime_move_sizes[regime]) if regime_move_sizes[regime] else 0
        med_mv = statistics.median(regime_move_sizes[regime]) if regime_move_sizes[regime] else 0
        print(f"   {regime:<16} {cnt:>6} {pct:>5.1f}%  {up_pct:>5.1f}% {dn_pct:>5.1f}%  {avg_mv:>8.2f}  {med_mv:>8.2f}")

    # Predictability: does trend_direction predict outcome?
    correct_trend = sum(1 for m, ctx in classified_markets if ctx.trend_direction == m.outcome)
    print(f"\n   Trend→Outcome accuracy: {correct_trend}/{len(classified_markets)} ({correct_trend/len(classified_markets)*100:.1f}%)")
    print(f"   (>55% = momentum signal works, <48% = contrarian signal works)")

    # Per-regime trend accuracy
    for regime in ["IMPULSE", "CONSOLIDATION", "EXHAUSTION", "BREAKOUT"]:
        regime_mcts = [(m, ctx) for m, ctx in classified_markets if ctx.regime == regime]
        if not regime_mcts:
            continue
        correct = sum(1 for m, ctx in regime_mcts if ctx.trend_direction == m.outcome)
        anti = sum(1 for m, ctx in regime_mcts if ctx.trend_direction != m.outcome)
        print(f"   {regime:<16} trend→outcome: {correct}/{len(regime_mcts)} ({correct/len(regime_mcts)*100:.1f}%)")

    # ── SECTION 4: Engine Simulation ──
    print("\n" + "=" * 70)
    print("📊 SECTION 4: ENGINE SIMULATION")
    print("=" * 70)

    # Compute vol from recent returns for each market
    all_trades = []
    bankroll = 485.0

    for m, ctx in classified_markets:
        # Get Binance price ~15s into market (first candle within market window)
        binance_at_entry = candle_idx.get(m.epoch)
        if not binance_at_entry:
            continue
        binance_price = binance_at_entry.close

        # Estimate vol from preceding 30 candles
        lookback_returns = []
        for offset in range(30, 0, -1):
            c1 = candle_idx.get(m.epoch - offset * 60)
            c2 = candle_idx.get(m.epoch - (offset - 1) * 60)
            if c1 and c2:
                lookback_returns.append((c2.close - c1.close) / c1.close)

        vol_annual = estimate_annual_vol(lookback_returns)

        # Run the engine that matches the regime
        if ctx.regime == "IMPULSE":
            decision = simulate_engine_a_impulse(ctx, m.ptb_price, binance_price, vol_annual)
        elif ctx.regime == "CONSOLIDATION":
            decision = simulate_engine_b_consolidation(ctx, m.ptb_price, binance_price, vol_annual)
        elif ctx.regime == "EXHAUSTION":
            decision = simulate_engine_c_fader(ctx, m.ptb_price, binance_price, vol_annual)
        elif ctx.regime == "BREAKOUT":
            decision = simulate_engine_d_ambush(ctx, m.ptb_price, binance_price, vol_annual)
        else:
            continue

        trade = simulate_trade(decision, m, bankroll)
        if trade:
            all_trades.append(trade)
            bankroll += trade.pnl_usd

    # Results summary
    print(f"\n   Total markets analyzed: {len(classified_markets)}")
    print(f"   Trades taken: {len(all_trades)}")
    print(f"   Skip rate: {(1 - len(all_trades)/len(classified_markets))*100:.1f}%")

    if all_trades:
        wins = sum(1 for t in all_trades if t.won)
        losses = len(all_trades) - wins
        total_pnl = sum(t.pnl_usd for t in all_trades)
        avg_win = statistics.mean([t.pnl_usd for t in all_trades if t.won]) if wins else 0
        avg_loss = statistics.mean([t.pnl_usd for t in all_trades if not t.won]) if losses else 0

        print(f"\n   Win rate: {wins}/{len(all_trades)} ({wins/len(all_trades)*100:.1f}%)")
        print(f"   Total PnL: ${total_pnl:.2f}")
        print(f"   Avg win: ${avg_win:.2f}")
        print(f"   Avg loss: ${avg_loss:.2f}")
        print(f"   Final bankroll: ${bankroll:.2f} (started $485.00)")

        # Per-engine breakdown
        print(f"\n   {'Engine':<18} {'Trades':>6} {'Wins':>5} {'WR%':>5} {'PnL':>8} {'Avg Edge':>9}")
        print(f"   {'-'*16}  {'-'*5}  {'-'*4}  {'-'*4}  {'-'*7}  {'-'*8}")

        engines = set(t.engine for t in all_trades)
        for eng in sorted(engines):
            eng_trades = [t for t in all_trades if t.engine == eng]
            eng_wins = sum(1 for t in eng_trades if t.won)
            eng_pnl = sum(t.pnl_usd for t in eng_trades)
            eng_edge = statistics.mean([t.theoretical_edge for t in eng_trades])
            wr = eng_wins / len(eng_trades) * 100
            print(f"   {eng:<18} {len(eng_trades):>6} {eng_wins:>5} {wr:>4.1f}% {eng_pnl:>7.2f} {eng_edge:>8.4f}")

    # ── SECTION 5: What-If Analysis ──
    print("\n" + "=" * 70)
    print("📊 SECTION 5: KEY INSIGHTS")
    print("=" * 70)

    # Best entry timing: how does move size correlate with regime?
    print("\n   Move size by regime (where's the action?):")
    for regime in ["IMPULSE", "EXHAUSTION", "BREAKOUT", "CONSOLIDATION"]:
        mvs = regime_move_sizes[regime]
        if mvs:
            big_moves = sum(1 for m in mvs if m > 15)
            print(f"   {regime:<16} avg={statistics.mean(mvs):.1f}bps, >15bps={big_moves}/{len(mvs)} ({big_moves/len(mvs)*100:.0f}%)")

    # Time-of-day analysis
    print("\n   Time-of-day patterns:")
    hour_buckets = {}
    for m in markets:
        dt = datetime.fromtimestamp(m.epoch, timezone.utc)
        hour = dt.hour
        bucket = f"{hour:02d}:00"
        if bucket not in hour_buckets:
            hour_buckets[bucket] = {"total": 0, "up": 0, "moves": []}
        hour_buckets[bucket]["total"] += 1
        if m.outcome == "UP":
            hour_buckets[bucket]["up"] += 1
        hour_buckets[bucket]["moves"].append(abs(m.move_bps))

    for hour in sorted(hour_buckets.keys()):
        b = hour_buckets[hour]
        up_pct = b["up"] / b["total"] * 100 if b["total"] > 0 else 0
        avg_move = statistics.mean(b["moves"]) if b["moves"] else 0
        bar = "█" * int(avg_move / 2)
        print(f"   {hour} UTC  n={b['total']:>3}  UP={up_pct:>5.1f}%  avg_move={avg_move:>6.2f}bps {bar}")

    # Save detailed results
    results_file = os.path.join(base_dir, "backtest_results.json")
    results = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "markets_total": len(markets),
        "markets_classified": len(classified_markets),
        "regime_distribution": regime_counts,
        "trades_taken": len(all_trades),
        "chainlink_lag": lag,
        "trades": [asdict(t) for t in all_trades[:50]],  # first 50 for inspection
    }
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n   💾 Detailed results saved to {results_file}")

    print("\n" + "=" * 70)
    print("✅ Backtest complete")
    print("=" * 70)


if __name__ == "__main__":
    run_backtest()
