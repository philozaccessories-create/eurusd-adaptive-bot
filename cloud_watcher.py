#!/usr/bin/env python3
"""
adaptive_cascade_model.py (v2.0)
24/7 Self-Similar Fractal Market Program Engine:
- Core Principle #0: Unified Parent Program -> Child Retracement -> POI Handoff across 1W..1m
- POI Invalidation & Inversion FVG (IFVG) order-flow flip detection
- Strict Middle-Timeframe (15m/1h) Gatekeeper Veto + Calibrated Confidence Probability (P_cal)
- Concurrent independent programs (SWING, INTRADAY, SCALP) + Intraday-Expansion -> Scalp-Pullback
- Session ERL Pools (Asian, London, NY, PDH/PDL, PWH/PWL) with mitigation retirement & 3-Tier TPs
- Multi-pair support (EURUSD, GBPUSD, XAUUSD) with pair-specific pip multipliers & SL floors
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd


PAIR_SPECS: Dict[str, Dict[str, float]] = {
    "EURUSD": {"pip_size": 0.0001, "scalp_min_sl_pips": 6.0, "intraday_min_sl_pips": 8.0, "swing_min_sl_pips": 15.0, "sl_buffer_pips": 1.5, "default_spread_pips": 0.8},
    "GBPUSD": {"pip_size": 0.0001, "scalp_min_sl_pips": 7.0, "intraday_min_sl_pips": 10.0, "swing_min_sl_pips": 18.0, "sl_buffer_pips": 1.8, "default_spread_pips": 1.0},
    "XAUUSD": {"pip_size": 0.10,   "scalp_min_sl_pips": 15.0, "intraday_min_sl_pips": 25.0, "swing_min_sl_pips": 45.0, "sl_buffer_pips": 3.0, "default_spread_pips": 2.0},
}


@dataclass
class TradeSignal:
    timestamp_est: pd.Timestamp
    symbol: str
    confidence_prob: float   # Calibrated win probability [0.00 - 0.95] (replaces A+/A/B/C grades)
    risk_multiplier: float   # Position size multiplier based on confidence (0.75x - 1.25x)
    trade_type: str          # 'SWING' | 'INTRADAY' | 'SCALP'
    cascade: str             # 'W-H4-15m' | 'D-H1-5m' | 'H4-15m-1m' | 'H1-15m-1m_PB'
    cycle_leg: str           # 'ERL_TO_IRL' | 'IRL_TO_ERL' | 'EXPANSION_PULLBACK'
    entry_model: str         # 'Model_A_Sweep_MSS' | 'Model_B_BOS_Retest' | 'Model_C_Expansion_Pullback'
    session_window: str      # 'Asian' | 'Pre_London' | 'London_Open' | 'Pre_NY' | 'NY_Open' | 'London_Close' | 'NY_PM_OffHours'
    direction: str           # 'BUY' | 'SELL'
    entry_price: float
    stop_loss: float
    tp1_1r: float            # 40% partial + Break-Even lock
    tp2_erl: float           # 40% partial at Session/Intraday ERL
    tp3_macro: float         # 20% runner to PDH/PDL or PWH/PWL
    risk_reward: float       # Planned R:R to TP2
    htf_state: str
    mtf_state: str
    target_pool: str
    confluence_notes: str
    thought_process: str


CASCADES = [
    ("SWING", "W-H4-15m", "1W", "4h", "15min"),
    ("INTRADAY", "D-H1-5m", "1D", "1h", "5min"),
    ("SCALP", "H4-15m-1m", "4h", "15min", "1min"),
]

TF_FRACTAL_ORDER = {
    "1W": 2,
    "1D": 2,
    "4h": 2,
    "1h": 3,
    "15min": 3,
    "5min": 3,
    "1min": 3,
}


def get_session_window(ts_est: pd.Timestamp) -> str:
    """Classify every minute of the 24-hour trading day (UTC-4 / NY alignment)."""
    minutes = ts_est.hour * 60 + ts_est.minute
    if 20 * 60 <= minutes < 24 * 60:
        return "Asian"
    if 0 <= minutes < 2 * 60:
        return "Pre_London"
    if 2 * 60 <= minutes < 5 * 60:
        return "London_Open"
    if 5 * 60 <= minutes < 7 * 60:
        return "Pre_NY"
    if 7 * 60 <= minutes < 10 * 60:
        return "NY_Open"
    if 10 * 60 <= minutes < 12 * 60:
        return "London_Close"
    return "NY_PM_OffHours"


def resample_ohlc(df_m1: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "1min":
        return df_m1.copy()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df_m1.columns:
        agg["volume"] = "sum"
    return (
        df_m1.resample(rule, label="left", closed="left")
        .agg(agg)
        .dropna(subset=["open", "high", "low", "close"])
    )


def compute_timeframe_state(df: pd.DataFrame, swing_n: int = 2) -> pd.DataFrame:
    """
    Self-similar fractal program engine run identically across every timeframe (1W -> 1min):
    - Tracks active_program ('BUY' | 'SELL' | 'NEUTRAL')
    - Tracks delivery_phase ('EXPANSION' vs 'RETRACEMENT')
    - Tracks intact FVGs and converts broken FVGs into Inversion FVGs (IFVGs), immediately flipping order flow
    - Tracks unmitigated ERL swing highs/lows and retires them once swept
    """
    n = len(df)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()

    tr = np.maximum(
        highs - lows,
        np.maximum(
            np.abs(highs - np.roll(closes, 1)),
            np.abs(lows - np.roll(closes, 1)),
        ),
    )
    tr[0] = highs[0] - lows[0]
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()

    erl_high = np.full(n, np.nan)
    erl_low = np.full(n, np.nan)
    prot_high = np.full(n, np.nan)
    prot_low = np.full(n, np.nan)
    bull_irl_bot = np.full(n, np.nan)
    bull_irl_top = np.full(n, np.nan)
    bear_irl_bot = np.full(n, np.nan)
    bear_irl_top = np.full(n, np.nan)

    cycle_state = np.full(n, "NEUTRAL", dtype=object)
    active_program = np.full(n, "NEUTRAL", dtype=object)
    delivery_phase = np.full(n, "NEUTRAL", dtype=object)
    poi_tapped_bull = np.zeros(n, dtype=bool)
    poi_tapped_bear = np.zeros(n, dtype=bool)
    expansion_bull = np.zeros(n, dtype=bool)
    expansion_bear = np.zeros(n, dtype=bool)
    mss_bull = np.zeros(n, dtype=bool)
    mss_bear = np.zeros(n, dtype=bool)
    bos_bull = np.zeros(n, dtype=bool)
    bos_bear = np.zeros(n, dtype=bool)

    last_sh = np.nan
    last_sl = np.nan
    sh_swept = False
    sl_swept = False

    active_bull_fvgs: List[Tuple[float, float]] = []
    active_bear_fvgs: List[Tuple[float, float]] = []
    ifvg_bull_zones: List[Tuple[float, float]] = []
    ifvg_bear_zones: List[Tuple[float, float]] = []

    state = "NEUTRAL"
    program = "NEUTRAL"
    phase = "NEUTRAL"
    trend = 0

    for i in range(swing_n * 2, n):
        p = i - swing_n
        if highs[p] == np.max(highs[p - swing_n : p + swing_n + 1]):
            last_sh = highs[p]
            sh_swept = False
        if lows[p] == np.min(lows[p - swing_n : p + swing_n + 1]):
            last_sl = lows[p]
            sl_swept = False

        # Detect displacement candles (> 1.5x ATR) & Fair Value Gaps
        body = abs(closes[i] - opens[i])
        if body >= 1.5 * atr[i]:
            if closes[i] > opens[i]:
                expansion_bull[i] = True
            elif closes[i] < opens[i]:
                expansion_bear[i] = True

        if i >= 2:
            if lows[i] > highs[i - 2] and closes[i - 1] > opens[i - 1]:
                active_bull_fvgs.append((highs[i - 2], lows[i]))
                active_bull_fvgs = active_bull_fvgs[-4:]
            if highs[i] < lows[i - 2] and closes[i - 1] < opens[i - 1]:
                active_bear_fvgs.append((highs[i], lows[i - 2]))
                active_bear_fvgs = active_bear_fvgs[-4:]

        # External Range Liquidity (ERL) sweeps & structural shifts
        if not np.isnan(last_sh):
            if highs[i] > last_sh and closes[i] <= last_sh and not sh_swept:
                state = "ERL_SWEPT_BEARISH"
                program = "SELL"
                phase = "EXPANSION"
                sh_swept = True
            elif closes[i] > last_sh:
                if trend == -1:
                    mss_bull[i] = True
                else:
                    bos_bull[i] = True
                trend = 1
                program = "BUY"
                phase = "EXPANSION"
                state = "IRL_MITIGATED_BULLISH"
                last_sh = highs[i]
                sh_swept = False

        if not np.isnan(last_sl):
            if lows[i] < last_sl and closes[i] >= last_sl and not sl_swept:
                state = "ERL_SWEPT_BULLISH"
                program = "BUY"
                phase = "EXPANSION"
                sl_swept = True
            elif closes[i] < last_sl:
                if trend == 1:
                    mss_bear[i] = True
                else:
                    bos_bear[i] = True
                trend = -1
                program = "SELL"
                phase = "EXPANSION"
                state = "IRL_MITIGATED_BEARISH"
                last_sl = lows[i]
                sl_swept = False

        # Bullish FVG mitigation vs. POI invalidation -> Bearish IFVG flip
        rem_bull = []
        for bot, top in active_bull_fvgs:
            if closes[i] < bot:
                # Candle body closed below bullish POI -> invalidates BUY program, flips to Bearish IFVG
                ifvg_bear_zones.append((bot, top))
                ifvg_bear_zones = ifvg_bear_zones[-3:]
                if program == "BUY":
                    program = "SELL"
                    state = "IRL_MITIGATED_BEARISH"
                    phase = "EXPANSION"
            else:
                if lows[i] <= top:
                    poi_tapped_bull[i] = True
                    if program == "BUY":
                        phase = "RETRACEMENT"
                        state = "IRL_MITIGATED_BULLISH"
                rem_bull.append((bot, top))
        active_bull_fvgs = rem_bull

        # Bearish FVG mitigation vs. POI invalidation -> Bullish IFVG flip
        rem_bear = []
        for bot, top in active_bear_fvgs:
            if closes[i] > top:
                # Candle body closed above bearish POI -> invalidates SELL program, flips to Bullish IFVG
                ifvg_bull_zones.append((bot, top))
                ifvg_bull_zones = ifvg_bull_zones[-3:]
                if program == "SELL":
                    program = "BUY"
                    state = "IRL_MITIGATED_BULLISH"
                    phase = "EXPANSION"
            else:
                if highs[i] >= bot:
                    poi_tapped_bear[i] = True
                    if program == "SELL":
                        phase = "RETRACEMENT"
                        state = "IRL_MITIGATED_BEARISH"
                rem_bear.append((bot, top))
        active_bear_fvgs = rem_bear

        # Check Inversion FVG (IFVG) retests
        for bot, top in ifvg_bull_zones:
            if lows[i] <= top and closes[i] >= bot:
                poi_tapped_bull[i] = True
        for bot, top in ifvg_bear_zones:
            if highs[i] >= bot and closes[i] <= top:
                poi_tapped_bear[i] = True

        erl_high[i] = np.nan if sh_swept else last_sh
        erl_low[i] = np.nan if sl_swept else last_sl
        prot_high[i] = last_sh
        prot_low[i] = last_sl
        cycle_state[i] = state
        active_program[i] = program
        delivery_phase[i] = phase

        if active_bull_fvgs:
            bull_irl_bot[i], bull_irl_top[i] = active_bull_fvgs[-1]
        elif ifvg_bull_zones:
            bull_irl_bot[i], bull_irl_top[i] = ifvg_bull_zones[-1]

        if active_bear_fvgs:
            bear_irl_bot[i], bear_irl_top[i] = active_bear_fvgs[-1]
        elif ifvg_bear_zones:
            bear_irl_bot[i], bear_irl_top[i] = ifvg_bear_zones[-1]

    out = df.copy()
    out["atr"] = atr
    out["erl_high"] = erl_high
    out["erl_low"] = erl_low
    out["prot_high"] = prot_high
    out["prot_low"] = prot_low
    out["bull_irl_bot"] = bull_irl_bot
    out["bull_irl_top"] = bull_irl_top
    out["bear_irl_bot"] = bear_irl_bot
    out["bear_irl_top"] = bear_irl_top
    out["cycle_state"] = cycle_state
    out["active_program"] = active_program
    out["delivery_phase"] = delivery_phase
    out["poi_tapped_bull"] = poi_tapped_bull
    out["poi_tapped_bear"] = poi_tapped_bear
    out["expansion_bull"] = expansion_bull
    out["expansion_bear"] = expansion_bear
    out["mss_bull"] = mss_bull
    out["mss_bear"] = mss_bear
    out["bos_bull"] = bos_bull
    out["bos_bear"] = bos_bear
    return out


class AdaptiveCascadeModel:
    def __init__(
        self,
        symbol: str = "EURUSD",
        min_rr: float = 1.5,
        min_confidence: float = 0.72,
        blocked_buckets: Optional[Set[Tuple[str, str, str]]] = None,
    ):
        self.symbol = symbol.upper().replace("_", "")
        self.spec = PAIR_SPECS.get(self.symbol, PAIR_SPECS["EURUSD"])
        self.pip_size = self.spec["pip_size"]
        self.sl_buffer = self.spec["sl_buffer_pips"] * self.pip_size
        self.min_rr = min_rr
        self.min_confidence = min_confidence
        self.blocked_buckets: Set[Tuple[str, str, str]] = blocked_buckets or set()
        self.tf_frames: Dict[str, pd.DataFrame] = {}

    def prepare(self, df_m1_utc: pd.DataFrame) -> pd.DataFrame:
        df = df_m1_utc.copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df_est = df.tz_convert("Etc/GMT+4")

        rules = ["1min", "5min", "15min", "1h", "4h", "1D", "1W"]
        for rule in rules:
            tf_df = resample_ohlc(df_est, rule)
            state_df = compute_timeframe_state(tf_df, swing_n=TF_FRACTAL_ORDER[rule])
            if rule != "1min":
                state_df = state_df.shift(1)
            self.tf_frames[rule] = state_df

        aligned = self.tf_frames["1min"][["open", "high", "low", "close"]].copy()
        for rule in rules:
            st = self.tf_frames[rule].reindex(aligned.index, method="ffill")
            for col in [
                "atr", "erl_high", "erl_low", "prot_high", "prot_low",
                "bull_irl_bot", "bull_irl_top", "bear_irl_bot", "bear_irl_top",
                "cycle_state", "active_program", "delivery_phase",
                "poi_tapped_bull", "poi_tapped_bear", "expansion_bull", "expansion_bear",
                "mss_bull", "mss_bear", "bos_bull", "bos_bear",
            ]:
                aligned[f"{rule}_{col}"] = st[col]

        # Rolling 24h liquidity pools & sweeps
        aligned["prev_24h_high"] = aligned["high"].rolling(1440, min_periods=240).max().shift(1)
        aligned["prev_24h_low"] = aligned["low"].rolling(1440, min_periods=240).min().shift(1)
        aligned["swept_24h_low_recent"] = (aligned["low"].rolling(60).min() <= aligned["prev_24h_low"]).fillna(False)
        aligned["swept_24h_high_recent"] = (aligned["high"].rolling(60).max() >= aligned["prev_24h_high"]).fillna(False)

        # Session High/Low Liquidity Pools (Asian: 20-00, London: 02-05, NY: 07-10 EST)
        hrs = aligned.index.hour
        aligned["asian_high"] = aligned["high"].where((hrs >= 20) & (hrs < 24)).rolling(1440, min_periods=1).max()
        aligned["asian_low"] = aligned["low"].where((hrs >= 20) & (hrs < 24)).rolling(1440, min_periods=1).min()
        aligned["london_high"] = aligned["high"].where((hrs >= 2) & (hrs < 5)).rolling(1440, min_periods=1).max()
        aligned["london_low"] = aligned["low"].where((hrs >= 2) & (hrs < 5)).rolling(1440, min_periods=1).min()
        aligned["ny_high"] = aligned["high"].where((hrs >= 7) & (hrs < 10)).rolling(1440, min_periods=1).max()
        aligned["ny_low"] = aligned["low"].where((hrs >= 7) & (hrs < 10)).rolling(1440, min_periods=1).min()
        return aligned

    def _select_unmitigated_targets(
        self, row: pd.Series, direction: str, entry_px: float, risk_dist: float, htf: str
    ) -> Tuple[float, float, float, str]:
        """
        Build 3-tier TP stack using ONLY unmitigated liquidity pools beyond entry:
        - TP1: Exact 1.0R partial + Break-Even lock
        - TP2: Nearest unmitigated Session ERL (Asian/London/NY) or HTF IRL/ERL
        - TP3: Outer unmitigated macro draw (PDH/PDL or 1D/1W ERL)
        """
        dec = 2 if self.symbol == "XAUUSD" else 5
        tp1 = round(entry_px + risk_dist, dec) if direction == "BUY" else round(entry_px - risk_dist, dec)
        min_tp2_dist = risk_dist * self.min_rr

        if direction == "BUY":
            raw_pools = [
                (float(row.get(f"{htf}_bear_irl_bot", np.nan)), f"{htf}_IRL"),
                (float(row.get("asian_high", np.nan)), "Asian_High_ERL"),
                (float(row.get("london_high", np.nan)), "London_High_ERL"),
                (float(row.get("ny_high", np.nan)), "NY_High_ERL"),
                (float(row.get(f"{htf}_erl_high", np.nan)), f"{htf}_ERL_High"),
                (float(row.get("prev_24h_high", np.nan)), "PDH_ERL"),
                (float(row.get("1D_erl_high", np.nan)), "1D_ERL_High"),
            ]
            valid = sorted(
                [(px, lbl) for px, lbl in raw_pools if not np.isnan(px) and px >= entry_px + min_tp2_dist],
                key=lambda x: x[0],
            )
            if not valid:
                return tp1, np.nan, np.nan, "NONE"
            tp2_px, tp2_lbl = valid[0]
            tp3_px = valid[-1][0] if len(valid) > 1 else round(tp2_px + risk_dist * 1.5, dec)
            return tp1, round(tp2_px, dec), round(tp3_px, dec), tp2_lbl
        else:
            raw_pools = [
                (float(row.get(f"{htf}_bull_irl_top", np.nan)), f"{htf}_IRL"),
                (float(row.get("asian_low", np.nan)), "Asian_Low_ERL"),
                (float(row.get("london_low", np.nan)), "London_Low_ERL"),
                (float(row.get("ny_low", np.nan)), "NY_Low_ERL"),
                (float(row.get(f"{htf}_erl_low", np.nan)), f"{htf}_ERL_Low"),
                (float(row.get("prev_24h_low", np.nan)), "PDL_ERL"),
                (float(row.get("1D_erl_low", np.nan)), "1D_ERL_Low"),
            ]
            valid = sorted(
                [(px, lbl) for px, lbl in raw_pools if not np.isnan(px) and px <= entry_px - min_tp2_dist],
                key=lambda x: x[0],
                reverse=True,
            )
            if not valid:
                return tp1, np.nan, np.nan, "NONE"
            tp2_px, tp2_lbl = valid[0]
            tp3_px = valid[-1][0] if len(valid) > 1 else round(tp2_px - risk_dist * 1.5, dec)
            return tp1, round(tp2_px, dec), round(tp3_px, dec), tp2_lbl

    def _calibrate_confidence(
        self,
        row: pd.Series,
        htf: str,
        mtf: str,
        ltf: str,
        direction: str,
        session_win: str,
        entry_model: str,
        rr: float,
        target_pool: str,
        allow_counter_htf: bool = False,
    ) -> Tuple[float, float, str, str]:
        """
        Compute calibrated win probability P_cal in [0.00, 0.95].
        Hard-vetoes (returns 0.0) if Middle-Timeframe (MTF) gatekeeper is counter/neutral
        or if HTF parent program opposes the trade (except validated expansion pullbacks).
        """
        htf_prog = str(row.get(f"{htf}_active_program", "NEUTRAL"))
        htf_state = str(row.get(f"{htf}_cycle_state", "NEUTRAL"))
        mtf_prog = str(row.get(f"{mtf}_active_program", "NEUTRAL"))
        mtf_state = str(row.get(f"{mtf}_cycle_state", "NEUTRAL"))

        mtf_aligned = (direction == "BUY" and mtf_prog == "BUY") or (direction == "SELL" and mtf_prog == "SELL")
        htf_aligned = (direction == "BUY" and htf_prog == "BUY") or (direction == "SELL" and htf_prog == "SELL")

        # Hard Gatekeeper Veto: intermediate timeframe MUST confirm the program handoff
        if not mtf_aligned:
            return 0.0, 0.0, "VETO_MTF_CONFLICT", ""
        if not htf_aligned and not allow_counter_htf:
            return 0.0, 0.0, "VETO_HTF_PROGRAM_CONFLICT", ""

        # Base calibrated probability from validated OOS Model B / Model A edge
        prob = 0.64 if entry_model == "Model_B_BOS_Retest" else 0.60

        # Confluence 1: POI tap confirmed on HTF or MTF (+0.07)
        poi_tapped = (
            bool(row.get(f"{htf}_poi_tapped_bull", False)) or bool(row.get(f"{mtf}_poi_tapped_bull", False))
            if direction == "BUY"
            else bool(row.get(f"{htf}_poi_tapped_bear", False)) or bool(row.get(f"{mtf}_poi_tapped_bear", False))
        )
        if poi_tapped:
            prob += 0.07

        # Confluence 2: Premium/Discount alignment (+0.06)
        close_px = float(row["close"])
        h_hi = float(row.get(f"{htf}_prot_high", np.nan))
        h_lo = float(row.get(f"{htf}_prot_low", np.nan))
        eq = (h_hi + h_lo) / 2.0 if not (np.isnan(h_hi) or np.isnan(h_lo)) else np.nan
        in_pd = (
            (direction == "BUY" and not np.isnan(eq) and close_px <= eq)
            or (direction == "SELL" and not np.isnan(eq) and close_px >= eq)
        )
        pd_label = "Discount" if (not np.isnan(eq) and close_px <= eq) else "Premium"
        if in_pd:
            prob += 0.06

        # Confluence 3: Killzone liquidity delivery (+0.06 peak KZ, +0.02 secondary, -0.06 Asian trap)
        if session_win in ("London_Open", "NY_Open"):
            prob += 0.06
        elif session_win in ("Pre_London", "Pre_NY", "London_Close"):
            prob += 0.02
        else:
            prob -= 0.06

        # Confluence 4: Recent 24h liquidity sweep (+0.05) & clean >= 2.0R (+0.03)
        swept = (
            bool(row.get("swept_24h_low_recent", False))
            if direction == "BUY"
            else bool(row.get("swept_24h_high_recent", False))
        )
        if swept:
            prob += 0.05
        if rr >= 2.0:
            prob += 0.03

        prob = round(float(np.clip(prob, 0.0, 0.95)), 3)
        risk_mult = 1.25 if prob >= 0.85 else (1.0 if prob >= 0.80 else 0.75)

        notes = (
            f"P_cal={prob:.0%} | {htf}={htf_prog} + {mtf}={mtf_prog} + {pd_label}"
            f"{' + POI_Tap' if poi_tapped else ''}{' + 24h_Sweep' if swept else ''} ({rr:.2f}R)"
        )
        thought = (
            f"1) Parent Program ({htf}): {htf_prog} ({htf_state}) drawing to {target_pool}. "
            f"2) Gatekeeper ({mtf}): {mtf_prog} ({mtf_state} — aligned). "
            f"3) Handoff ({ltf}): {entry_model} inside {pd_label} during {session_win} "
            f"[Calibrated Win Prob: {prob:.1%} | Risk: {risk_mult}R]."
        )
        return prob, risk_mult, notes, thought

    def _compute_structural_sl(
        self, row: pd.Series, trade_type: str, mtf: str, ltf: str, direction: str, entry_px: float
    ) -> float:
        """
        Anchor SCALP stops behind intermediate (15m) swing invalidation rather than 1m micro-noise,
        enforcing pair-specific minimum SL floors (>= 6.0 pips for EURUSD Scalp).
        """
        dec = 2 if self.symbol == "XAUUSD" else 5
        anchor_tf = mtf if trade_type == "SCALP" else ltf
        min_sl_dist = self.spec[f"{trade_type.lower()}_min_sl_pips"] * self.pip_size

        if direction == "BUY":
            raw_swing = float(row.get(f"{anchor_tf}_prot_low", np.nan))
            if np.isnan(raw_swing):
                raw_swing = float(row.get(f"{ltf}_prot_low", entry_px - min_sl_dist))
            struct_sl = raw_swing - self.sl_buffer
            final_sl = min(struct_sl, entry_px - min_sl_dist)
        else:
            raw_swing = float(row.get(f"{anchor_tf}_prot_high", np.nan))
            if np.isnan(raw_swing):
                raw_swing = float(row.get(f"{ltf}_prot_high", entry_px + min_sl_dist))
            struct_sl = raw_swing + self.sl_buffer
            final_sl = max(struct_sl, entry_px + min_sl_dist)

        return round(final_sl, dec)

    def generate_liquidity_map(self, aligned: pd.DataFrame) -> Dict[str, object]:
        latest_ts = aligned.index[-1]
        row = aligned.iloc[-1]
        dec = 2 if self.symbol == "XAUUSD" else 5

        def _fmt(val: object) -> float:
            v = float(val)
            return round(v, dec) if not np.isnan(v) else np.nan

        def _fvg(b_col: str, t_col: str) -> str:
            b, t = _fmt(row.get(b_col, np.nan)), _fmt(row.get(t_col, np.nan))
            return "None (Mitigated)" if (np.isnan(b) or np.isnan(t)) else f"{b}-{t}"

        return {
            "symbol": self.symbol,
            "timestamp_est": str(latest_ts),
            "session_date": latest_ts.strftime("%Y-%m-%d"),
            "current_price": _fmt(row["close"]),
            "pdh": _fmt(row.get("prev_24h_high", np.nan)),
            "pdl": _fmt(row.get("prev_24h_low", np.nan)),
            "asian_high": _fmt(row.get("asian_high", np.nan)),
            "asian_low": _fmt(row.get("asian_low", np.nan)),
            "london_high": _fmt(row.get("london_high", np.nan)),
            "london_low": _fmt(row.get("london_low", np.nan)),
            "ny_high": _fmt(row.get("ny_high", np.nan)),
            "ny_low": _fmt(row.get("ny_low", np.nan)),
            "w1_program": str(row.get("1W_active_program", "NEUTRAL")),
            "d1_program": str(row.get("1D_active_program", "NEUTRAL")),
            "h4_program": str(row.get("4h_active_program", "NEUTRAL")),
            "h1_program": str(row.get("1h_active_program", "NEUTRAL")),
            "m15_program": str(row.get("15min_active_program", "NEUTRAL")),
            "w1_cycle_state": str(row.get("1W_cycle_state", "NEUTRAL")),
            "d1_cycle_state": str(row.get("1D_cycle_state", "NEUTRAL")),
            "h4_cycle_state": str(row.get("4h_cycle_state", "NEUTRAL")),
            "h1_cycle_state": str(row.get("1h_cycle_state", "NEUTRAL")),
            "h4_erl_high": _fmt(row.get("4h_erl_high", np.nan)),
            "h4_erl_low": _fmt(row.get("4h_erl_low", np.nan)),
            "h1_bull_fvg": _fvg("1h_bull_irl_bot", "1h_bull_irl_top"),
            "h1_bear_fvg": _fvg("1h_bear_irl_bot", "1h_bear_irl_top"),
        }

    def generate_weekly_analysis(self, aligned: pd.DataFrame) -> Dict[str, object]:
        latest_ts = aligned.index[-1]
        row = aligned.iloc[-1]
        dec = 2 if self.symbol == "XAUUSD" else 5
        close_px = round(float(row["close"]), dec)

        iso_cal = aligned.index.isocalendar()
        cur_yr, cur_wk = int(iso_cal.year.iloc[-1]), int(iso_cal.week.iloc[-1])
        prev_wk_bars = aligned[(iso_cal.year < cur_yr) | ((iso_cal.year == cur_yr) & (iso_cal.week < cur_wk))]
        if not prev_wk_bars.empty:
            last_wk_num = int(prev_wk_bars.index.isocalendar().week.iloc[-1])
            last_wk_slice = prev_wk_bars[prev_wk_bars.index.isocalendar().week == last_wk_num]
            pwh = round(float(last_wk_slice["high"].max()), dec)
            pwl = round(float(last_wk_slice["low"].min()), dec)
        else:
            pwh = round(float(aligned["high"].max()), dec)
            pwl = round(float(aligned["low"].min()), dec)

        w1_hi = round(float(row.get("1W_prot_high", np.nan)), dec)
        w1_lo = round(float(row.get("1W_prot_low", np.nan)), dec)
        w1_eq = round((w1_hi + w1_lo) / 2.0, dec) if not (np.isnan(w1_hi) or np.isnan(w1_lo)) else np.nan
        zone = "PREMIUM" if (not np.isnan(w1_eq) and close_px >= w1_eq) else "DISCOUNT"

        w1_prog = str(row.get("1W_active_program", "NEUTRAL"))
        d1_prog = str(row.get("1D_active_program", "NEUTRAL"))
        h4_prog = str(row.get("4h_active_program", "NEUTRAL"))

        if w1_prog == "BUY" or d1_prog == "BUY":
            weekly_bias = f"BULLISH PROGRAM ({w1_prog}/{d1_prog} -> Draw on PWH {pwh})"
            watch_plan = f"Wait for 4H/1H Discount FVG taps followed by 15m/5m BOS + Retest longs toward {pwh}."
        elif w1_prog == "SELL" or d1_prog == "SELL":
            weekly_bias = f"BEARISH PROGRAM ({w1_prog}/{d1_prog} -> Draw on PWL {pwl})"
            watch_plan = f"Wait for 4H/1H Premium FVG taps followed by 15m/5m BOS + Retest shorts toward {pwl}."
        else:
            weekly_bias = "RANGE ROTATION (Sweep PWH/PWL -> Internal Equilibrium)"
            watch_plan = f"Monitor liquidity sweeps of PWH ({pwh}) or PWL ({pwl}) + 15m MSS before committing."

        return {
            "symbol": self.symbol,
            "week_label": f"{cur_yr}-W{cur_wk:02d}",
            "timestamp_est": str(latest_ts),
            "current_price": close_px,
            "pwh": pwh,
            "pwl": pwl,
            "w1_erl_high": w1_hi,
            "w1_erl_low": w1_lo,
            "w1_equilibrium": w1_eq,
            "current_zone": zone,
            "w1_state": f"{w1_prog} ({row.get('1W_cycle_state', 'NEUTRAL')})",
            "d1_state": f"{d1_prog} ({row.get('1D_cycle_state', 'NEUTRAL')})",
            "h4_state": f"{h4_prog} ({row.get('4h_cycle_state', 'NEUTRAL')})",
            "d1_bull_fvg": f"{round(float(row.get('1D_bull_irl_bot', np.nan)), dec)}-{round(float(row.get('1D_bull_irl_top', np.nan)), dec)}",
            "d1_bear_fvg": f"{round(float(row.get('1D_bear_irl_bot', np.nan)), dec)}-{round(float(row.get('1D_bear_irl_top', np.nan)), dec)}",
            "weekly_bias": weekly_bias,
            "watch_plan": watch_plan,
        }

    def evaluate_bar_all(self, ts_est: pd.Timestamp, row: pd.Series) -> List[TradeSignal]:
        """
        Evaluate independent fractal programs concurrently (SWING, INTRADAY, SCALP) plus
        Parent-to-Child Intraday-Expansion -> Scalp-Pullback opportunities.
        """
        session_win = get_session_window(ts_est)
        dec = 2 if self.symbol == "XAUUSD" else 5
        close_px = round(float(row["close"]), dec)
        signals: List[TradeSignal] = []

        # 1. Core Independent Fractal Cascades (SWING, INTRADAY, SCALP)
        for trade_type, cascade_label, htf, mtf, ltf in CASCADES:
            htf_prog = str(row.get(f"{htf}_active_program", "NEUTRAL"))
            htf_state = str(row.get(f"{htf}_cycle_state", "NEUTRAL"))
            mtf_state = str(row.get(f"{mtf}_cycle_state", "NEUTRAL"))
            if htf_prog == "NEUTRAL":
                continue

            # Model A: ERL Sweep -> LTF MSS Handoff
            if htf_state == "ERL_SWEPT_BULLISH" and bool(row.get(f"{ltf}_mss_bull", False)):
                if (trade_type, "ERL_TO_IRL", "Model_A_Sweep_MSS") in self.blocked_buckets:
                    continue
                sl = self._compute_structural_sl(row, trade_type, mtf, ltf, "BUY", close_px)
                risk_dist = close_px - sl
                tp1, tp2, tp3, target_pool = self._select_unmitigated_targets(row, "BUY", close_px, risk_dist, htf)
                if risk_dist > 0 and not np.isnan(tp2):
                    rr = (tp2 - close_px) / risk_dist
                    prob, risk_mult, notes, thought = self._calibrate_confidence(
                        row, htf, mtf, ltf, "BUY", session_win, "Model_A_Sweep_MSS", rr, target_pool
                    )
                    if prob >= self.min_confidence:
                        signals.append(TradeSignal(
                            ts_est, self.symbol, prob, risk_mult, trade_type, cascade_label,
                            "ERL_TO_IRL", "Model_A_Sweep_MSS", session_win, "BUY",
                            close_px, sl, tp1, tp2, tp3, round(rr, 2),
                            htf_state, mtf_state, target_pool, notes, thought
                        ))

            elif htf_state == "ERL_SWEPT_BEARISH" and bool(row.get(f"{ltf}_mss_bear", False)):
                if (trade_type, "ERL_TO_IRL", "Model_A_Sweep_MSS") in self.blocked_buckets:
                    continue
                sl = self._compute_structural_sl(row, trade_type, mtf, ltf, "SELL", close_px)
                risk_dist = sl - close_px
                tp1, tp2, tp3, target_pool = self._select_unmitigated_targets(row, "SELL", close_px, risk_dist, htf)
                if risk_dist > 0 and not np.isnan(tp2):
                    rr = (close_px - tp2) / risk_dist
                    prob, risk_mult, notes, thought = self._calibrate_confidence(
                        row, htf, mtf, ltf, "SELL", session_win, "Model_A_Sweep_MSS", rr, target_pool
                    )
                    if prob >= self.min_confidence:
                        signals.append(TradeSignal(
                            ts_est, self.symbol, prob, risk_mult, trade_type, cascade_label,
                            "ERL_TO_IRL", "Model_A_Sweep_MSS", session_win, "SELL",
                            close_px, sl, tp1, tp2, tp3, round(rr, 2),
                            htf_state, mtf_state, target_pool, notes, thought
                        ))

            # Model B: IRL POI Tap -> LTF BOS Retest Continuation
            elif htf_prog == "BUY" and bool(row.get(f"{ltf}_bos_bull", False)):
                if (trade_type, "IRL_TO_ERL", "Model_B_BOS_Retest") in self.blocked_buckets:
                    continue
                ltf_fvg_top = float(row.get(f"{ltf}_bull_irl_top", np.nan))
                if np.isnan(ltf_fvg_top) or close_px > ltf_fvg_top + (5 * self.pip_size):
                    continue
                sl = self._compute_structural_sl(row, trade_type, mtf, ltf, "BUY", close_px)
                risk_dist = close_px - sl
                tp1, tp2, tp3, target_pool = self._select_unmitigated_targets(row, "BUY", close_px, risk_dist, htf)
                if risk_dist > 0 and not np.isnan(tp2):
                    rr = (tp2 - close_px) / risk_dist
                    prob, risk_mult, notes, thought = self._calibrate_confidence(
                        row, htf, mtf, ltf, "BUY", session_win, "Model_B_BOS_Retest", rr, target_pool
                    )
                    if prob >= self.min_confidence:
                        signals.append(TradeSignal(
                            ts_est, self.symbol, prob, risk_mult, trade_type, cascade_label,
                            "IRL_TO_ERL", "Model_B_BOS_Retest", session_win, "BUY",
                            close_px, sl, tp1, tp2, tp3, round(rr, 2),
                            htf_state, mtf_state, target_pool, notes, thought
                        ))

            elif htf_prog == "SELL" and bool(row.get(f"{ltf}_bos_bear", False)):
                if (trade_type, "IRL_TO_ERL", "Model_B_BOS_Retest") in self.blocked_buckets:
                    continue
                ltf_fvg_bot = float(row.get(f"{ltf}_bear_irl_bot", np.nan))
                if np.isnan(ltf_fvg_bot) or close_px < ltf_fvg_bot - (5 * self.pip_size):
                    continue
                sl = self._compute_structural_sl(row, trade_type, mtf, ltf, "SELL", close_px)
                risk_dist = sl - close_px
                tp1, tp2, tp3, target_pool = self._select_unmitigated_targets(row, "SELL", close_px, risk_dist, htf)
                if risk_dist > 0 and not np.isnan(tp2):
                    rr = (close_px - tp2) / risk_dist
                    prob, risk_mult, notes, thought = self._calibrate_confidence(
                        row, htf, mtf, ltf, "SELL", session_win, "Model_B_BOS_Retest", rr, target_pool
                    )
                    if prob >= self.min_confidence:
                        signals.append(TradeSignal(
                            ts_est, self.symbol, prob, risk_mult, trade_type, cascade_label,
                            "IRL_TO_ERL", "Model_B_BOS_Retest", session_win, "SELL",
                            close_px, sl, tp1, tp2, tp3, round(rr, 2),
                            htf_state, mtf_state, target_pool, notes, thought
                        ))

        # 2. Parent-to-Child Generator: Large Intraday (1h) Expansion -> Pullback SCALP into H1 FVG
        if bool(row.get("1h_expansion_bull", False)) and bool(row.get("1min_mss_bear", False)):
            h1_fvg_top = float(row.get("1h_bull_irl_top", np.nan))
            if not np.isnan(h1_fvg_top) and close_px > h1_fvg_top:
                sl = self._compute_structural_sl(row, "SCALP", "15min", "1min", "SELL", close_px)
                risk_dist = sl - close_px
                if risk_dist > 0 and (close_px - h1_fvg_top) / risk_dist >= self.min_rr:
                    tp1 = round(close_px - risk_dist, dec)
                    tp2 = round(h1_fvg_top, dec)
                    tp3 = round(float(row.get("1h_bull_irl_bot", h1_fvg_top)), dec)
                    rr = (close_px - tp2) / risk_dist
                    prob, risk_mult, notes, thought = self._calibrate_confidence(
                        row, "1h", "15min", "1min", "SELL", session_win,
                        "Model_C_Expansion_Pullback", rr, "1h_Bull_FVG_Rebalance", allow_counter_htf=True
                    )
                    if prob >= self.min_confidence:
                        signals.append(TradeSignal(
                            ts_est, self.symbol, prob, risk_mult, "SCALP", "H1-15m-1m_PB",
                            "EXPANSION_PULLBACK", "Model_C_Expansion_Pullback", session_win, "SELL",
                            close_px, sl, tp1, tp2, tp3, round(rr, 2),
                            str(row.get("1h_cycle_state", "NEUTRAL")),
                            str(row.get("15min_cycle_state", "NEUTRAL")),
                            "1h_Bull_FVG_Rebalance", notes, thought
                        ))

        elif bool(row.get("1h_expansion_bear", False)) and bool(row.get("1min_mss_bull", False)):
            h1_fvg_bot = float(row.get("1h_bear_irl_bot", np.nan))
            if not np.isnan(h1_fvg_bot) and close_px < h1_fvg_bot:
                sl = self._compute_structural_sl(row, "SCALP", "15min", "1min", "BUY", close_px)
                risk_dist = close_px - sl
                if risk_dist > 0 and (h1_fvg_bot - close_px) / risk_dist >= self.min_rr:
                    tp1 = round(close_px + risk_dist, dec)
                    tp2 = round(h1_fvg_bot, dec)
                    tp3 = round(float(row.get("1h_bear_irl_top", h1_fvg_bot)), dec)
                    rr = (tp2 - close_px) / risk_dist
                    prob, risk_mult, notes, thought = self._calibrate_confidence(
                        row, "1h", "15min", "1min", "BUY", session_win,
                        "Model_C_Expansion_Pullback", rr, "1h_Bear_FVG_Rebalance", allow_counter_htf=True
                    )
                    if prob >= self.min_confidence:
                        signals.append(TradeSignal(
                            ts_est, self.symbol, prob, risk_mult, "SCALP", "H1-15m-1m_PB",
                            "EXPANSION_PULLBACK", "Model_C_Expansion_Pullback", session_win, "BUY",
                            close_px, sl, tp1, tp2, tp3, round(rr, 2),
                            str(row.get("1h_cycle_state", "NEUTRAL")),
                            str(row.get("15min_cycle_state", "NEUTRAL")),
                            "1h_Bear_FVG_Rebalance", notes, thought
                        ))

        return signals

    def evaluate_bar(self, ts_est: pd.Timestamp, row: pd.Series) -> Optional[TradeSignal]:
        sigs = self.evaluate_bar_all(ts_est, row)
        return sigs[0] if sigs else None
