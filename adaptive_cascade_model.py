#!/usr/bin/env python3
"""
adaptive_cascade_model.py
24/7 Self-Similar Fractal IRL <-> ERL Market Cycle Engine:
  - Evaluates ALL sessions 24/5 (Asian, Pre-London, London Open, NY Open, London Close, NY PM/Off-Hours)
  - Scans ALL styles & timeframes simultaneously: SWING (W-H4-15m), INTRADAY (D-H1-5m),
    SCALP (H4-15m-1m), and MICRO_SCALP (H1-5m-1m)
  - Generates Weekly Timeframe Analysis & Liquidity Maps + Session Liquidity Maps
  - Includes full Thought-Process & Reactive Execution Rationale on every signal
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd


@dataclass
class TradeSignal:
    timestamp_est: pd.Timestamp
    symbol: str
    grade: str               # 'A+' | 'A' | 'B' | 'C'
    trade_type: str          # 'SWING' | 'INTRADAY' | 'SCALP' | 'MICRO_SCALP'
    cascade: str             # 'W-H4-15m' | 'D-H1-5m' | 'H4-15m-1m' | 'H1-5m-1m'
    cycle_leg: str           # 'ERL_TO_IRL' | 'IRL_TO_ERL'
    entry_model: str         # 'Model_A_Sweep_MSS' | 'Model_B_BOS_Retest'
    session_window: str      # 'Asian' | 'Pre_London' | 'London_Open' | 'NY_Open' | 'London_Close' | 'NY_PM_OffHours'
    direction: str           # 'BUY' | 'SELL'
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    htf_state: str
    target_pool: str
    confluence_notes: str
    thought_process: str


CASCADES = [
    ("SWING", "W-H4-15m", "1W", "4h", "15min", 1),
    ("INTRADAY", "D-H1-5m", "1D", "1h", "5min", 2),
    ("SCALP", "H4-15m-1m", "4h", "15min", "1min", 3),
    ("MICRO_SCALP", "H1-5m-1m", "1h", "5min", "1min", 4),
]

TF_FRACTAL_ORDER = {
    "1W": 1,
    "1D": 1,
    "4h": 2,
    "1h": 2,
    "15min": 2,
    "5min": 2,
    "1min": 2,
}


def get_session_window(ts_est: pd.Timestamp) -> str:
    """Classify every minute of the 24-hour trading day (UTC-4 / EST) so no session is ever skipped."""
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
    n = len(df)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()

    erl_high = np.full(n, np.nan)
    erl_low = np.full(n, np.nan)
    bull_irl_top = np.full(n, np.nan)
    bull_irl_bot = np.full(n, np.nan)
    bear_irl_top = np.full(n, np.nan)
    bear_irl_bot = np.full(n, np.nan)

    cycle_state = np.full(n, "NEUTRAL", dtype=object)
    mss_bull = np.zeros(n, dtype=bool)
    mss_bear = np.zeros(n, dtype=bool)
    bos_bull = np.zeros(n, dtype=bool)
    bos_bear = np.zeros(n, dtype=bool)
    prot_high = np.full(n, np.nan)
    prot_low = np.full(n, np.nan)

    last_sh = np.nan
    last_sl = np.nan
    active_bull_fvgs: List[Tuple[float, float]] = []
    active_bear_fvgs: List[Tuple[float, float]] = []
    state = "NEUTRAL"
    trend = 0

    for i in range(swing_n * 2, n):
        p = i - swing_n
        if highs[p] == np.max(highs[p - swing_n : p + swing_n + 1]):
            last_sh = highs[p]
        if lows[p] == np.min(lows[p - swing_n : p + swing_n + 1]):
            last_sl = lows[p]

        if i >= 2:
            if lows[i] > highs[i - 2] and closes[i - 1] > opens[i - 1]:
                active_bull_fvgs.append((highs[i - 2], lows[i]))
                active_bull_fvgs = active_bull_fvgs[-5:]
            if highs[i] < lows[i - 2] and closes[i - 1] < opens[i - 1]:
                active_bear_fvgs.append((highs[i], lows[i - 2]))
                active_bear_fvgs = active_bear_fvgs[-5:]

        if not np.isnan(last_sh):
            if highs[i] > last_sh and closes[i] <= last_sh:
                state = "ERL_SWEPT_BEARISH"
            elif closes[i] > last_sh:
                if trend == -1:
                    mss_bull[i] = True
                else:
                    bos_bull[i] = True
                trend = 1
                last_sh = highs[i]

        if not np.isnan(last_sl):
            if lows[i] < last_sl and closes[i] >= last_sl:
                state = "ERL_SWEPT_BULLISH"
            elif closes[i] < last_sl:
                if trend == 1:
                    mss_bear[i] = True
                else:
                    bos_bear[i] = True
                trend = -1
                last_sl = lows[i]

        rem_bull = []
        for bot, top in active_bull_fvgs:
            if lows[i] <= top and closes[i] >= bot:
                if trend >= 0 and state != "ERL_SWEPT_BEARISH":
                    state = "IRL_MITIGATED_BULLISH"
            if closes[i] >= bot:
                rem_bull.append((bot, top))
        active_bull_fvgs = rem_bull

        rem_bear = []
        for bot, top in active_bear_fvgs:
            if highs[i] >= bot and closes[i] <= top:
                if trend <= 0 and state != "ERL_SWEPT_BULLISH":
                    state = "IRL_MITIGATED_BEARISH"
            if closes[i] <= top:
                rem_bear.append((bot, top))
        active_bear_fvgs = rem_bear

        erl_high[i] = last_sh
        erl_low[i] = last_sl
        prot_high[i] = last_sh
        prot_low[i] = last_sl
        cycle_state[i] = state

        if active_bull_fvgs:
            bull_irl_bot[i], bull_irl_top[i] = active_bull_fvgs[-1]
        if active_bear_fvgs:
            bear_irl_bot[i], bear_irl_top[i] = active_bear_fvgs[-1]

    out = df.copy()
    out["erl_high"] = erl_high
    out["erl_low"] = erl_low
    out["prot_high"] = prot_high
    out["prot_low"] = prot_low
    out["bull_irl_bot"] = bull_irl_bot
    out["bull_irl_top"] = bull_irl_top
    out["bear_irl_bot"] = bear_irl_bot
    out["bear_irl_top"] = bear_irl_top
    out["cycle_state"] = cycle_state
    out["mss_bull"] = mss_bull
    out["mss_bear"] = mss_bear
    out["bos_bull"] = bos_bull
    out["bos_bear"] = bos_bear
    return out


class AdaptiveCascadeModel:
    def __init__(
        self,
        min_rr: float = 1.0,
        sl_buffer_pips: float = 1.5,
        blocked_buckets: Optional[Set[Tuple[str, str, str]]] = None,
    ):
        self.min_rr = min_rr
        self.sl_buffer = sl_buffer_pips * 0.0001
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
                "erl_high", "erl_low", "prot_high", "prot_low",
                "bull_irl_bot", "bull_irl_top", "bear_irl_bot", "bear_irl_top",
                "cycle_state", "mss_bull", "mss_bear", "bos_bull", "bos_bear",
            ]:
                aligned[f"{rule}_{col}"] = st[col]

        aligned["prev_24h_high"] = aligned["high"].rolling(1440, min_periods=300).max().shift(1)
        aligned["prev_24h_low"] = aligned["low"].rolling(1440, min_periods=300).min().shift(1)
        aligned["swept_24h_low_recent"] = (aligned["low"].rolling(60).min() <= aligned["prev_24h_low"]).fillna(False)
        aligned["swept_24h_high_recent"] = (aligned["high"].rolling(60).max() >= aligned["prev_24h_high"]).fillna(False)
        return aligned

    def _grade_and_reason(
        self,
        row: pd.Series,
        htf: str,
        mtf: str,
        ltf: str,
        direction: str,
        session_win: str,
        cycle_leg: str,
        entry_model: str,
        rr: float,
        target_pool: str,
    ) -> Tuple[str, str, str]:
        htf_state = str(row.get(f"{htf}_cycle_state", "NEUTRAL"))
        mtf_state = str(row.get(f"{mtf}_cycle_state", "NEUTRAL"))
        mtf_aligned = (
            (direction == "BUY" and "BULLISH" in mtf_state)
            or (direction == "SELL" and "BEARISH" in mtf_state)
        )
        peak_kz = session_win in ("London_Open", "NY_Open")

        close_px = float(row["close"])
        h_hi = float(row.get(f"{htf}_erl_high", np.nan))
        h_lo = float(row.get(f"{htf}_erl_low", np.nan))
        eq = (h_hi + h_lo) / 2.0 if not (np.isnan(h_hi) or np.isnan(h_lo)) else np.nan

        in_pd = (
            (direction == "BUY" and not np.isnan(eq) and close_px <= eq)
            or (direction == "SELL" and not np.isnan(eq) and close_px >= eq)
        )
        pd_label = "Discount" if (not np.isnan(eq) and close_px <= eq) else "Premium"
        swept = (
            bool(row.get("swept_24h_low_recent", False))
            if direction == "BUY"
            else bool(row.get("swept_24h_high_recent", False))
        )

        if mtf_aligned and peak_kz and in_pd and swept:
            grade = "A+"
            notes = "C8_Sniper (MTF + PeakKZ + Prem/Disc + 24h_Sweep)"
        elif mtf_aligned and peak_kz:
            grade = "A"
            parts = ["C1_Core (MTF + PeakKZ)"]
            if in_pd:
                parts.append("Prem/Disc")
            if swept:
                parts.append("24h_Sweep")
            notes = " + ".join(parts)
        elif mtf_aligned or rr >= 2.0:
            grade = "B"
            notes = f"Runner_Tier ({session_win}, MTF={'Aligned' if mtf_aligned else 'Neutral'}, {rr:.1f}R)"
        else:
            grade = "C"
            notes = f"OffHours_Watch ({session_win}, {rr:.1f}R)"

        thought = (
            f"1) Macro ({htf}): {htf_state} drawing toward {target_pool}. "
            f"2) Structure ({mtf}): {mtf_state} ({'aligned' if mtf_aligned else 'counter/neutral'}). "
            f"3) Trigger ({ltf}): {entry_model} inside {pd_label} zone during {session_win}"
            f"{' after 24h liquidity sweep' if swept else ''}."
        )
        return grade, notes, thought

    def generate_liquidity_map(self, aligned: pd.DataFrame) -> Dict[str, object]:
        latest_ts = aligned.index[-1]
        row = aligned.iloc[-1]
        session_date = latest_ts.strftime("%Y-%m-%d")

        prev_days = aligned[aligned.index.date < latest_ts.date()]
        if not prev_days.empty:
            last_day = prev_days.index[-1].date()
            prev_day_bars = prev_days[prev_days.index.date == last_day]
            pdh = round(float(prev_day_bars["high"].max()), 5)
            pdl = round(float(prev_day_bars["low"].min()), 5)
        else:
            pdh, pdl = np.nan, np.nan

        asian_bars = aligned[
            (aligned.index >= latest_ts - pd.Timedelta(hours=14))
            & (aligned.index.hour >= 20)
        ]
        asian_high = round(float(asian_bars["high"].max()), 5) if not asian_bars.empty else np.nan
        asian_low = round(float(asian_bars["low"].min()), 5) if not asian_bars.empty else np.nan

        return {
            "timestamp_est": str(latest_ts),
            "session_date": session_date,
            "current_price": round(float(row["close"]), 5),
            "pdh": pdh,
            "pdl": pdl,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "w1_cycle_state": str(row.get("1W_cycle_state", "NEUTRAL")),
            "d1_cycle_state": str(row.get("1D_cycle_state", "NEUTRAL")),
            "h4_cycle_state": str(row.get("4h_cycle_state", "NEUTRAL")),
            "h1_cycle_state": str(row.get("1h_cycle_state", "NEUTRAL")),
            "h4_erl_high": round(float(row.get("4h_erl_high", np.nan)), 5),
            "h4_erl_low": round(float(row.get("4h_erl_low", np.nan)), 5),
            "h1_bull_fvg": f"{round(float(row.get('1h_bull_irl_bot', np.nan)), 5)}-{round(float(row.get('1h_bull_irl_top', np.nan)), 5)}",
            "h1_bear_fvg": f"{round(float(row.get('1h_bear_irl_bot', np.nan)), 5)}-{round(float(row.get('1h_bear_irl_top', np.nan)), 5)}",
        }

    def generate_weekly_analysis(self, aligned: pd.DataFrame) -> Dict[str, object]:
        """Generate macro weekly timeframe analysis, liquidity pools, and scenarios to watch."""
        latest_ts = aligned.index[-1]
        row = aligned.iloc[-1]
        close_px = round(float(row["close"]), 5)

        # Previous calendar week high/low (PWH / PWL)
        iso_cal = aligned.index.isocalendar()
        cur_yr, cur_wk = int(iso_cal.year.iloc[-1]), int(iso_cal.week.iloc[-1])
        prev_wk_bars = aligned[(iso_cal.year < cur_yr) | ((iso_cal.year == cur_yr) & (iso_cal.week < cur_wk))]
        if not prev_wk_bars.empty:
            last_wk_num = int(prev_wk_bars.index.isocalendar().week.iloc[-1])
            last_wk_slice = prev_wk_bars[prev_wk_bars.index.isocalendar().week == last_wk_num]
            pwh = round(float(last_wk_slice["high"].max()), 5)
            pwl = round(float(last_wk_slice["low"].min()), 5)
        else:
            pwh = round(float(aligned["high"].max()), 5)
            pwl = round(float(aligned["low"].min()), 5)

        w1_hi = round(float(row.get("1W_erl_high", np.nan)), 5)
        w1_lo = round(float(row.get("1W_erl_low", np.nan)), 5)
        w1_eq = round((w1_hi + w1_lo) / 2.0, 5) if not (np.isnan(w1_hi) or np.isnan(w1_lo)) else np.nan
        zone = "PREMIUM" if (not np.isnan(w1_eq) and close_px >= w1_eq) else "DISCOUNT"

        w1_state = str(row.get("1W_cycle_state", "NEUTRAL"))
        d1_state = str(row.get("1D_cycle_state", "NEUTRAL"))
        h4_state = str(row.get("4h_cycle_state", "NEUTRAL"))

        if "BULLISH" in w1_state or "BULLISH" in d1_state:
            weekly_bias = "BULLISH EXPANSION (Draw on PWH / 1W ERL High)"
            watch_plan = (
                f"Watch for 4H/1H Discount FVG mitigations ({round(float(row.get('4h_bull_irl_bot', np.nan)), 5)}-"
                f"{round(float(row.get('4h_bull_irl_top', np.nan)), 5)}) followed by 15m/5m BOS + Retest longs toward {pwh}."
            )
        elif "BEARISH" in w1_state or "BEARISH" in d1_state:
            weekly_bias = "BEARISH EXPANSION (Draw on PWL / 1W ERL Low)"
            watch_plan = (
                f"Watch for 4H/1H Premium FVG mitigations ({round(float(row.get('4h_bear_irl_bot', np.nan)), 5)}-"
                f"{round(float(row.get('4h_bear_irl_top', np.nan)), 5)}) followed by 15m/5m BOS + Retest shorts toward {pwl}."
            )
        else:
            weekly_bias = "RANGE ROTATION (Sweep PWH/PWL -> Internal Equilibrium)"
            watch_plan = f"Monitor liquidity sweeps of PWH ({pwh}) or PWL ({pwl}) before committing to directional cascades."

        return {
            "week_label": f"{cur_yr}-W{cur_wk:02d}",
            "timestamp_est": str(latest_ts),
            "current_price": close_px,
            "pwh": pwh,
            "pwl": pwl,
            "w1_erl_high": w1_hi,
            "w1_erl_low": w1_lo,
            "w1_equilibrium": w1_eq,
            "current_zone": zone,
            "w1_state": w1_state,
            "d1_state": d1_state,
            "h4_state": h4_state,
            "w1_bull_fvg": f"{round(float(row.get('1W_bull_irl_bot', np.nan)), 5)}-{round(float(row.get('1W_bull_irl_top', np.nan)), 5)}",
            "w1_bear_fvg": f"{round(float(row.get('1W_bear_irl_bot', np.nan)), 5)}-{round(float(row.get('1W_bear_irl_top', np.nan)), 5)}",
            "d1_bull_fvg": f"{round(float(row.get('1D_bull_irl_bot', np.nan)), 5)}-{round(float(row.get('1D_bull_irl_top', np.nan)), 5)}",
            "d1_bear_fvg": f"{round(float(row.get('1D_bear_irl_bot', np.nan)), 5)}-{round(float(row.get('1D_bear_irl_top', np.nan)), 5)}",
            "weekly_bias": weekly_bias,
            "watch_plan": watch_plan,
        }

    def evaluate_bar_all(self, ts_est: pd.Timestamp, row: pd.Series) -> List[TradeSignal]:
        """
        Scan ALL sessions (24/5) and ALL self-similar fractal cascades (SWING, INTRADAY, SCALP, MICRO_SCALP)
        on every closed bar so no setup across any session, timeframe, or style is ever missed.
        """
        session_win = get_session_window(ts_est)
        close_px = float(row["close"])
        signals: List[TradeSignal] = []

        for trade_type, cascade_label, htf, mtf, ltf, _ in CASCADES:
            htf_state = row.get(f"{htf}_cycle_state", "NEUTRAL")
            if not isinstance(htf_state, str) or htf_state == "NEUTRAL":
                continue

            # CASE 1: ERL -> IRL (Model A)
            if htf_state == "ERL_SWEPT_BULLISH" and bool(row.get(f"{ltf}_mss_bull", False)):
                if (trade_type, "ERL_TO_IRL", "Model_A_Sweep_MSS") in self.blocked_buckets:
                    continue
                sl = float(row.get(f"{ltf}_prot_low", np.nan)) - self.sl_buffer
                tp = float(row.get(f"{htf}_bear_irl_bot", np.nan))
                if np.isnan(tp):
                    tp = (float(row.get(f"{htf}_erl_high", np.nan)) + float(row.get(f"{htf}_erl_low", np.nan))) / 2.0
                if self._valid_long(close_px, sl, tp):
                    rr = (tp - close_px) / (close_px - sl)
                    grade, notes, thought = self._grade_and_reason(
                        row, htf, mtf, ltf, "BUY", session_win, "ERL_TO_IRL", "Model_A_Sweep_MSS", rr, f"{htf}_IRL"
                    )
                    signals.append(TradeSignal(
                        ts_est, "EURUSD", grade, trade_type, cascade_label, "ERL_TO_IRL",
                        "Model_A_Sweep_MSS", session_win, "BUY", round(close_px, 5),
                        round(sl, 5), round(tp, 5), round(rr, 2), htf_state, f"{htf}_IRL", notes, thought
                    ))

            elif htf_state == "ERL_SWEPT_BEARISH" and bool(row.get(f"{ltf}_mss_bear", False)):
                if (trade_type, "ERL_TO_IRL", "Model_A_Sweep_MSS") in self.blocked_buckets:
                    continue
                sl = float(row.get(f"{ltf}_prot_high", np.nan)) + self.sl_buffer
                tp = float(row.get(f"{htf}_bull_irl_top", np.nan))
                if np.isnan(tp):
                    tp = (float(row.get(f"{htf}_erl_high", np.nan)) + float(row.get(f"{htf}_erl_low", np.nan))) / 2.0
                if self._valid_short(close_px, sl, tp):
                    rr = (close_px - tp) / (sl - close_px)
                    grade, notes, thought = self._grade_and_reason(
                        row, htf, mtf, ltf, "SELL", session_win, "ERL_TO_IRL", "Model_A_Sweep_MSS", rr, f"{htf}_IRL"
                    )
                    signals.append(TradeSignal(
                        ts_est, "EURUSD", grade, trade_type, cascade_label, "ERL_TO_IRL",
                        "Model_A_Sweep_MSS", session_win, "SELL", round(close_px, 5),
                        round(sl, 5), round(tp, 5), round(rr, 2), htf_state, f"{htf}_IRL", notes, thought
                    ))

            # CASE 2: IRL -> ERL (Model B: BOS + Retest — Validated Core Edge)
            elif htf_state == "IRL_MITIGATED_BULLISH" and bool(row.get(f"{ltf}_bos_bull", False)):
                if (trade_type, "IRL_TO_ERL", "Model_B_BOS_Retest") in self.blocked_buckets:
                    continue
                ltf_fvg_top = float(row.get(f"{ltf}_bull_irl_top", np.nan))
                if np.isnan(ltf_fvg_top) or close_px > ltf_fvg_top + 0.0005:
                    continue
                sl = float(row.get(f"{ltf}_prot_low", np.nan)) - self.sl_buffer
                tp = float(row.get(f"{htf}_erl_high", np.nan))
                obstacle = float(row.get(f"{htf}_bear_irl_bot", np.nan))
                if not np.isnan(obstacle) and close_px < obstacle < tp:
                    tp = obstacle
                if self._valid_long(close_px, sl, tp):
                    rr = (tp - close_px) / (close_px - sl)
                    grade, notes, thought = self._grade_and_reason(
                        row, htf, mtf, ltf, "BUY", session_win, "IRL_TO_ERL", "Model_B_BOS_Retest", rr, f"{htf}_ERL_HIGH"
                    )
                    signals.append(TradeSignal(
                        ts_est, "EURUSD", grade, trade_type, cascade_label, "IRL_TO_ERL",
                        "Model_B_BOS_Retest", session_win, "BUY", round(close_px, 5),
                        round(sl, 5), round(tp, 5), round(rr, 2), htf_state, f"{htf}_ERL_HIGH", notes, thought
                    ))

            elif htf_state == "IRL_MITIGATED_BEARISH" and bool(row.get(f"{ltf}_bos_bear", False)):
                if (trade_type, "IRL_TO_ERL", "Model_B_BOS_Retest") in self.blocked_buckets:
                    continue
                ltf_fvg_bot = float(row.get(f"{ltf}_bear_irl_bot", np.nan))
                if np.isnan(ltf_fvg_bot) or close_px < ltf_fvg_bot - 0.0005:
                    continue
                sl = float(row.get(f"{ltf}_prot_high", np.nan)) + self.sl_buffer
                tp = float(row.get(f"{htf}_erl_low", np.nan))
                obstacle = float(row.get(f"{htf}_bull_irl_top", np.nan))
                if not np.isnan(obstacle) and tp < obstacle < close_px:
                    tp = obstacle
                if self._valid_short(close_px, sl, tp):
                    rr = (close_px - tp) / (sl - close_px)
                    grade, notes, thought = self._grade_and_reason(
                        row, htf, mtf, ltf, "SELL", session_win, "IRL_TO_ERL", "Model_B_BOS_Retest", rr, f"{htf}_ERL_LOW"
                    )
                    signals.append(TradeSignal(
                        ts_est, "EURUSD", grade, trade_type, cascade_label, "IRL_TO_ERL",
                        "Model_B_BOS_Retest", session_win, "SELL", round(close_px, 5),
                        round(sl, 5), round(tp, 5), round(rr, 2), htf_state, f"{htf}_ERL_LOW", notes, thought
                    ))

        return signals

    def evaluate_bar(self, ts_est: pd.Timestamp, row: pd.Series) -> Optional[TradeSignal]:
        sigs = self.evaluate_bar_all(ts_est, row)
        return sigs[0] if sigs else None

    def _valid_long(self, entry: float, sl: float, tp: float) -> bool:
        if any(np.isnan(x) for x in (entry, sl, tp)):
            return False
        risk = entry - sl
        return risk >= 0.0003 and ((tp - entry) / risk) >= self.min_rr

    def _valid_short(self, entry: float, sl: float, tp: float) -> bool:
        if any(np.isnan(x) for x in (entry, sl, tp)):
            return False
        risk = sl - entry
        return risk >= 0.0003 and ((entry - tp) / risk) >= self.min_rr
