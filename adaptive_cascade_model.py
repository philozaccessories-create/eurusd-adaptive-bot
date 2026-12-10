#!/usr/bin/env python3
"""
adaptive_cascade_model.py (v2.1)
Institutional Fractal ICT/SMC Cascade Model:
1. Principle #0: Self-similar ERL -> Displacement/MSS -> Retracement to IRL -> Expansion across 1W..1m
2. Strict SL floors & ceilings by cascade (SCALP: 5-10p on 5m, INTRADAY: 8-22p on 15m, SWING: 15-45p on 1h)
3. Inversion FVG (IFVG) invalidation flip + hard middle-TF gatekeeper alignment
4. Session ERL pools (Asian/London/NY highs & lows) + retired mitigated pools + distinct TP1/TP2/TP3
5. Zero look-ahead completed-bar (.shift(1)) HTF resampling for strict backtest & live parity
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

PAIR_SPECS: Dict[str, Dict[str, float]] = {
    "EURUSD": {
        "pip_size": 0.0001,
        "default_spread_pips": 0.8,
        "scalp_min_sl_pips": 5.0,
        "scalp_max_sl_pips": 10.0,
        "intraday_min_sl_pips": 8.0,
        "intraday_max_sl_pips": 22.0,
        "swing_min_sl_pips": 15.0,
        "swing_max_sl_pips": 45.0,
        "sl_buffer_pips": 1.0,
    },
    "GBPUSD": {
        "pip_size": 0.0001,
        "default_spread_pips": 1.0,
        "scalp_min_sl_pips": 6.0,
        "scalp_max_sl_pips": 12.0,
        "intraday_min_sl_pips": 10.0,
        "intraday_max_sl_pips": 26.0,
        "swing_min_sl_pips": 18.0,
        "swing_max_sl_pips": 55.0,
        "sl_buffer_pips": 1.2,
    },
    "XAUUSD": {
        "pip_size": 0.10,
        "default_spread_pips": 2.5,
        "scalp_min_sl_pips": 12.0,
        "scalp_max_sl_pips": 25.0,
        "intraday_min_sl_pips": 20.0,
        "intraday_max_sl_pips": 45.0,
        "swing_min_sl_pips": 35.0,
        "swing_max_sl_pips": 80.0,
        "sl_buffer_pips": 2.0,
    },
}


def get_session_window(ts: pd.Timestamp) -> str:
    """Classify timestamp into NY EST killzones and session liquidity windows."""
    ts_est = ts.tz_convert("Etc/GMT+4") if ts.tzinfo is not None else ts
    mins = ts_est.hour * 60 + ts_est.minute
    if 2 * 60 <= mins < 5 * 60:
        return "London_Open"
    if 5 * 60 <= mins < 7 * 60:
        return "Pre_NY"
    if 7 * 60 <= mins < 10 * 60:
        return "NY_Open"
    if 10 * 60 <= mins < 12 * 60:
        return "London_Close"
    if 12 * 60 <= mins < 17 * 60:
        return "NY_PM_OffHours"
    return "Asian"


@dataclass
class TradeSignal:
    symbol: str
    trade_type: str
    cascade: str
    cycle_leg: str
    entry_model: str
    session_window: str
    direction: str
    entry_price: float
    stop_loss: float
    tp1_1r: float
    tp2_erl: float
    tp3_macro: float
    risk_reward: float
    confidence_prob: float
    risk_multiplier: float
    thought_process: str


class AdaptiveCascadeModel:
    def __init__(self, symbol: str = "EURUSD", min_rr: float = 1.5, min_confidence: float = 0.72):
        self.symbol = symbol.upper().replace("_", "").replace("/", "")
        self.spec = PAIR_SPECS.get(self.symbol, PAIR_SPECS["EURUSD"])
        self.decimals = 2 if self.symbol == "XAUUSD" else 5
        self.min_rr = min_rr
        self.min_confidence = min_confidence

    def _compute_tf_features(self, df_tf: pd.DataFrame, prefix: str, swing_lb: int = 4) -> pd.DataFrame:
        """Compute ICT program state, protected swings, FVGs, and IFVG flips on a timeframe."""
        out = pd.DataFrame(index=df_tf.index)
        hi = df_tf["high"]
        lo = df_tf["low"]
        cl = df_tf["close"]
        op = df_tf["open"]

        tr = pd.concat([hi - lo, (hi - cl.shift(1)).abs(), (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=1).mean()

        prot_high = hi.rolling(swing_lb, min_periods=1).max()
        prot_low = lo.rolling(swing_lb, min_periods=1).min()
        erl_high = hi.rolling(swing_lb * 4, min_periods=1).max()
        erl_low = lo.rolling(swing_lb * 4, min_periods=1).min()
