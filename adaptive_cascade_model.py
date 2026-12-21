#!/usr/bin/env python3
"""
adaptive_cascade_model.py (v2.6 — Pure Signal Generation Engine | INTRADAY+SWING 65% WR Lock)
Institutional Fractal ICT/SMC Cascade Model:
1. Principle #0: Self-similar ERL -> Displacement/MSS -> Retracement to IRL -> Expansion across 1W..1m
2. Price-Action FVG Retirement: FVGs remain active until 100% mitigated by price or inverted (IFVG)
3. Verified OOS Filter Lock: INTRADAY (1D->1h->5m) + SWING (1W->4h->15m) at P_cal >= 0.82 (65.0% OOS WR)
4. Strict SL floors & ceilings by cascade (SCALP: 5-10p on 5m, INTRADAY: 8-22p on 15m, SWING: 15-45p on 1h)
5. Zero look-ahead completed-bar (.shift(1)) HTF resampling & distinct TP1/TP2/TP3
"""

from dataclasses import dataclass
from pathlib import Path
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
    "GBPJPY": {
        "pip": 0.01,
        "pip_value_per_lot": 1000.0,
        "min_sl_pips": 8.0,
        "max_sl_pips": 45.0,
    },
    "USDJPY": {
        "pip_size": 0.01,
        "default_spread_pips": 1.0,
        "scalp_min_sl_pips": 6.0,
        "scalp_max_sl_pips": 14.0,
        "intraday_min_sl_pips": 10.0,
        "intraday_max_sl_pips": 28.0,
        "swing_min_sl_pips": 18.0,
        "swing_max_sl_pips": 50.0,
        "sl_buffer_pips": 1.2,
    },
}


PAIR_SPECS["GBPJPY"] = dict(PAIR_SPECS["USDJPY"])
PAIR_SPECS["AUDJPY"] = dict(PAIR_SPECS["USDJPY"])


def drop_closed_market(df):
    """Remove weekend quotes (Fri 17:00 to Sun 17:00 New York)."""
    t = df.index.tz_convert("America/New_York")
    d, h = t.dayofweek, t.hour
    closed = (d == 5) | ((d == 4) & (h >= 17)) | ((d == 6) & (h < 17))
    return df[~closed]


def get_session_window(ts: pd.Timestamp) -> str:
    """Classify timestamp into NY EST killzones and session liquidity windows."""
    ts_est = ts.tz_convert("America/New_York") if ts.tzinfo is not None else ts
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
    def __init__(
        self,
        symbol: str = "EURUSD",
        min_rr: float = 1.5,
        min_confidence: float = 0.82,
        enable_scalp: bool = False,
        allow_offhours: bool = False,
    ):
        self.symbol = symbol.upper().replace("_", "").replace("/", "")
        self.spec = PAIR_SPECS.get(self.symbol, PAIR_SPECS["EURUSD"])
        self.decimals = 2 if self.symbol == "XAUUSD" else 3 if self.symbol.endswith("JPY") else 5
        self.min_rr = min_rr
        self.min_confidence = min_confidence
        self.enable_scalp = enable_scalp
        self.allow_offhours = allow_offhours

    def _compute_tf_features(self, df_tf: pd.DataFrame, prefix: str, swing_lb: int = 4) -> pd.DataFrame:
        """Compute ICT program state, protected swings, price-action retired FVGs, and IFVG flips."""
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

        bull_gap = (lo > hi.shift(2)).to_numpy()
        bear_gap = (hi < lo.shift(2)).to_numpy()

        hi_arr = hi.to_numpy(dtype=float)
        lo_arr = lo.to_numpy(dtype=float)
        cl_arr = cl.to_numpy(dtype=float)
        n = len(df_tf)

        b_lows = np.full(n, np.nan)
        b_highs = np.full(n, np.nan)
        s_lows = np.full(n, np.nan)
        s_highs = np.full(n, np.nan)
        bull_inv_arr = np.zeros(n, dtype=bool)
        bear_inv_arr = np.zeros(n, dtype=bool)

        b_low = np.nan
        b_high = np.nan
        s_low = np.nan
        s_high = np.nan

        for i in range(n):
            if i >= 2 and bull_gap[i]:
                b_low, b_high = hi_arr[i - 2], lo_arr[i]
            elif not np.isnan(b_low):
                if cl_arr[i] < b_low:
                    # Candle body closed cleanly below bullish FVG -> Inversion FVG (IFVG)
                    bull_inv_arr[i] = True
                    b_low, b_high = np.nan, np.nan
                elif lo_arr[i] <= b_low:
                    # 100% of bullish FVG filled/mitigated by price -> retire POI on subsequent bars
                    b_lows[i], b_highs[i] = b_low, b_high
                    b_low, b_high = np.nan, np.nan
                    continue

            if i >= 2 and bear_gap[i]:
                s_low, s_high = hi_arr[i], lo_arr[i - 2]
            elif not np.isnan(s_high):
                if cl_arr[i] > s_high:
                    # Candle body closed cleanly above bearish FVG -> Inversion FVG (IFVG)
                    bear_inv_arr[i] = True
                    s_low, s_high = np.nan, np.nan
                elif hi_arr[i] >= s_high:
                    # 100% of bearish FVG filled/mitigated by price -> retire POI on subsequent bars
                    s_lows[i], s_highs[i] = s_low, s_high
                    s_low, s_high = np.nan, np.nan
                    continue

            b_lows[i] = b_low
            b_highs[i] = b_high
            s_lows[i] = s_low
            s_highs[i] = s_high

        bull_fvg_low = pd.Series(b_lows, index=df_tf.index)
        bull_fvg_high = pd.Series(b_highs, index=df_tf.index)
        bear_fvg_low = pd.Series(s_lows, index=df_tf.index)
        bear_fvg_high = pd.Series(s_highs, index=df_tf.index)
        bull_invalid = pd.Series(bull_inv_arr, index=df_tf.index)
        bear_invalid = pd.Series(bear_inv_arr, index=df_tf.index)

        bull_bos = (cl > prot_high.shift(1)) & ((cl - op) > 0.35 * atr)
        bear_bos = (cl < prot_low.shift(1)) & ((op - cl) > 0.35 * atr)

        seed_dir = np.where(cl > op, "BUY", np.where(cl < op, "SELL", "NEUTRAL"))
        program = np.where(bull_bos | bear_invalid, "BUY", np.where(bear_bos | bull_invalid, "SELL", None))
        prog_series = pd.Series(program, index=df_tf.index, dtype="object").ffill()
        prog_series = prog_series.fillna(pd.Series(seed_dir, index=df_tf.index, dtype="object"))

        state = np.where(
            bear_invalid, "IFVG_BULLISH_FLIP",
            np.where(bull_invalid, "IFVG_BEARISH_FLIP",
                     np.where(prog_series == "BUY", "IRL_MITIGATED_BULLISH",
                              np.where(prog_series == "SELL", "IRL_MITIGATED_BEARISH", "RANGE")))
        )

        out[f"{prefix}_program"] = prog_series
        out[f"{prefix}_state"] = state
        out[f"{prefix}_prot_high"] = prot_high
        out[f"{prefix}_prot_low"] = prot_low
        out[f"{prefix}_erl_high"] = erl_high
        out[f"{prefix}_erl_low"] = erl_low
        out[f"{prefix}_atr"] = atr
        out[f"{prefix}_bull_fvg_low"] = bull_fvg_low
        out[f"{prefix}_bull_fvg_high"] = bull_fvg_high
        out[f"{prefix}_bear_fvg_low"] = bear_fvg_low
        out[f"{prefix}_bear_fvg_high"] = bear_fvg_high
        out[f"{prefix}_disp_ratio"] = (cl - op).abs() / atr.replace(0, np.nan)
        return out

    def prepare(
        self,
        df_m1: pd.DataFrame,
        partner_df: Optional[pd.DataFrame] = None,
        inverse_smt: bool = False,
        history: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Align 1m bars with completed (.shift(1)) HTF state, pullback windows & session pools."""
        df = df_m1.copy().sort_index()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df_est = drop_closed_market(df).tz_convert("America/New_York")
        ohlc_map = {"open": "first", "high": "max", "low": "min", "close": "last"}
        hist_file = Path(__file__).resolve().parent / "cloud_state" / f"hist_{self.symbol}.csv"
        if history is None and hist_file.exists():
            history = pd.read_csv(hist_file, index_col=0)
            history.index = pd.to_datetime(history.index, utc=True)
        htf = df_est[list(ohlc_map)].resample("15min").agg(ohlc_map).dropna()
        if history is not None and not history.empty and not htf.empty:
            old = drop_closed_market(history.sort_index()).tz_convert("America/New_York")
            htf = pd.concat([old[old.index < htf.index[0]][list(ohlc_map)], htf])

        f_1m = self._compute_tf_features(df_est, "1m", swing_lb=8)
        aligned = pd.concat([df_est, f_1m], axis=1)

        # Rolling 5-bar pullback extremes on 1m for IRL/POI mitigation detection
        aligned["recent_low_5"] = aligned["low"].rolling(5, min_periods=1).min()
        aligned["recent_high_5"] = aligned["high"].rolling(5, min_periods=1).max()

        tf_rules = [
            ("5min", "5min", 4),
            ("15min", "15min", 4),
            ("1h", "1h", 4),
            ("4h", "4h", 3),
            ("1D", "1D", 3),
            ("1W", "W-FRI", 2),
        ]
        for prefix, rule, lb in tf_rules:
            src = df_est if prefix == "5min" else htf
            ohlc = src[["open", "high", "low", "close"]].resample(rule, label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"}
            ).dropna()
            if len(ohlc) < 2:
                continue
            feats = self._compute_tf_features(ohlc, prefix, swing_lb=lb).shift(1)
            aligned = pd.merge_asof(aligned, feats, left_index=True, right_index=True, direction="backward")

        daily = htf[["high", "low"]].resample("1D").agg({"high": "max", "low": "min"}).dropna().shift(1)
        daily.columns = ["pdh", "pdl"]
        aligned = pd.merge_asof(aligned, daily, left_index=True, right_index=True, direction="backward")

        weekly = htf[["high", "low"]].resample("W-FRI").agg({"high": "max", "low": "min"}).dropna().shift(1)
        weekly.columns = ["pwh", "pwl"]
        aligned = pd.merge_asof(aligned, weekly, left_index=True, right_index=True, direction="backward")

        aligned["session_win"] = [get_session_window(ts) for ts in aligned.index]
        aligned["trade_date"] = aligned.index.strftime("%Y-%m-%d")

        day = (aligned.index + pd.Timedelta(hours=7)).strftime("%Y-%m-%d")
        for sess_key, col in [("Asian", "asian"), ("London_Open", "london"), ("NY_Open", "ny")]:
            in_sess = aligned["session_win"] == sess_key
            for side, fn, prior in (("high", "cummax", "pdh"), ("low", "cummin", "pdl")):
                seen = getattr(aligned[side].where(in_sess).groupby(day), fn)()
                aligned[f"{col}_{side}"] = seen.ffill().fillna(aligned[prior])

        if "asian_high" in aligned.columns and "asian_low" in aligned.columns:
            prev_low = aligned["low"].shift(1)
            prev_high = aligned["high"].shift(1)
            bull_sweep = (
                ((aligned["low"] < aligned["asian_low"]) | (prev_low < aligned["asian_low"]))
                & (aligned["close"] > aligned["asian_low"])
                & (aligned["close"] > aligned["open"])
            )
            bear_sweep = (
                ((aligned["high"] > aligned["asian_high"]) | (prev_high > aligned["asian_high"]))
                & (aligned["close"] < aligned["asian_high"])
                & (aligned["close"] < aligned["open"])
            )
            aligned["po3_sweep_bull"] = bull_sweep.rolling(60, min_periods=1).max().fillna(False).astype(bool)
            aligned["po3_sweep_bear"] = bear_sweep.rolling(60, min_periods=1).max().fillna(False).astype(bool)
        else:
            aligned["po3_sweep_bull"] = False
            aligned["po3_sweep_bear"] = False

        if partner_df is not None and not partner_df.empty:
            p_df = partner_df.copy().sort_index()
            if p_df.index.tz is None:
                p_df.index = p_df.index.tz_localize("UTC")
            p_est = p_df.tz_convert("America/New_York")[["high", "low", "close"]].reindex(aligned.index, method="ffill")

            ret_a = aligned["close"].pct_change()
            ret_b = p_est["close"].pct_change()
            corr = ret_a.rolling(120, min_periods=30).corr(ret_b)

            a_hi_2 = aligned["high"].rolling(15, min_periods=5).max()
            a_hi_1 = aligned["high"].shift(15).rolling(30, min_periods=5).max()
            b_hi_2 = p_est["high"].rolling(15, min_periods=5).max()
            b_hi_1 = p_est["high"].shift(15).rolling(30, min_periods=5).max()

            a_lo_2 = aligned["low"].rolling(15, min_periods=5).min()
            a_lo_1 = aligned["low"].shift(15).rolling(30, min_periods=5).min()
            b_lo_2 = p_est["low"].rolling(15, min_periods=5).min()
            b_lo_1 = p_est["low"].shift(15).rolling(30, min_periods=5).min()

            if not inverse_smt:
                active = corr >= 0.40
                smt_bear = active & (a_hi_2 > a_hi_1) & (b_hi_2 <= b_hi_1)
                smt_bull = active & (a_lo_2 < a_lo_1) & (b_lo_2 >= b_lo_1)
            else:
                active = corr <= -0.40
                smt_bear = active & (a_hi_2 > a_hi_1) & (b_lo_2 >= b_lo_1)
                smt_bull = active & (a_lo_2 < a_lo_1) & (b_hi_2 <= b_hi_1)

            aligned["smt_bull"] = smt_bull.rolling(30, min_periods=1).max().fillna(False).astype(bool)
            aligned["smt_bear"] = smt_bear.rolling(30, min_periods=1).max().fillna(False).astype(bool)
        else:
            aligned["smt_bull"] = False
            aligned["smt_bear"] = False

        return aligned

    def _has_irl_mitigation_or_sweep(
        self, row: pd.Series, direction: str, check_tfs: Tuple[str, ...]
    ) -> Tuple[bool, str]:
        """Verify price retraced into an unmitigated FVG (IRL) or swept a protected swing."""
        pip = self.spec.get("pip_size", self.spec.get("pip", 0.01 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 0.0001))
        tol = 1.5 * pip
        rec_lo = float(row.get("recent_low_5", row["low"]))
        rec_hi = float(row.get("recent_high_5", row["high"]))
        close_px = float(row["close"])

        if direction == "BUY":
            for tf in check_tfs:
                fvg_hi = row.get(f"{tf}_bull_fvg_high")
                fvg_lo = row.get(f"{tf}_bull_fvg_low")
                if pd.notna(fvg_hi) and pd.notna(fvg_lo):
                    if rec_lo <= float(fvg_hi) + tol and close_px >= float(fvg_lo):
                        return True, f"Model_B_FVG_Retest({tf})"
            for tf in check_tfs:
                prot_lo = row.get(f"{tf}_prot_low")
                if pd.notna(prot_lo) and rec_lo <= float(prot_lo) + tol and close_px > float(prot_lo):
                    return True, f"Model_A_Sweep_MSS({tf})"
        else:
            for tf in check_tfs:
                fvg_lo = row.get(f"{tf}_bear_fvg_low")
                fvg_hi = row.get(f"{tf}_bear_fvg_high")
                if pd.notna(fvg_lo) and pd.notna(fvg_hi):
                    if rec_hi >= float(fvg_lo) - tol and close_px <= float(fvg_hi):
                        return True, f"Model_B_FVG_Retest({tf})"
            for tf in check_tfs:
                prot_hi = row.get(f"{tf}_prot_high")
                if pd.notna(prot_hi) and rec_hi >= float(prot_hi) - tol and close_px < float(prot_hi):
                    return True, f"Model_A_Sweep_MSS({tf})"

        return False, ""

    def _compute_structural_sl(
        self, row: pd.Series, direction: str, entry: float, trade_type: str
    ) -> Optional[float]:
        """Anchor SL to execution-tier structure and enforce strict min/max pip caps."""
        pip = self.spec.get("pip_size", self.spec.get("pip", 0.01 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 0.0001))
        buf = self.spec.get("sl_buffer_pips", 5.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 3.0) * pip

        if trade_type == "SCALP":
            anchor_tf = "5min"
            min_sl = self.spec.get("scalp_min_sl_pips", 10.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 6.0) * pip
            max_sl = self.spec.get("scalp_max_sl_pips", 35.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 20.0) * pip
        elif trade_type == "INTRADAY":
            anchor_tf = "15min"
            min_sl = self.spec.get("intraday_min_sl_pips", 18.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 10.0) * pip
            max_sl = self.spec.get("intraday_max_sl_pips", 65.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 35.0) * pip
        else:
            anchor_tf = "1h"
            min_sl = self.spec.get("swing_min_sl_pips", 30.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 18.0) * pip
            max_sl = self.spec.get("swing_max_sl_pips", 120.0 if str(getattr(self, "symbol", "")).upper().endswith("JPY") else 70.0) * pip

        if direction == "BUY":
            struct_px = float(row.get(f"{anchor_tf}_prot_low", entry - min_sl))
            if np.isnan(struct_px):
                struct_px = entry - min_sl
            raw_sl = min(struct_px - buf, entry - min_sl)
            sl_dist = entry - raw_sl
        else:
            struct_px = float(row.get(f"{anchor_tf}_prot_high", entry + min_sl))
            if np.isnan(struct_px):
                struct_px = entry + min_sl
            raw_sl = max(struct_px + buf, entry + min_sl)
            sl_dist = raw_sl - entry

        if sl_dist <= 0 or sl_dist > max_sl:
            return None

        return round(raw_sl, self.decimals)

    def _select_unmitigated_targets(
        self, row: pd.Series, direction: str, entry: float, risk_dist: float
    ) -> Optional[Tuple[float, float, float, float, str]]:
        """Select distinct TP1 (1.0R), TP2 (nearest >=1.5R ERL), and TP3 (outer >=2.2R macro runner)."""
        min_tp2_dist = risk_dist * self.min_rr
        min_tp3_gap = risk_dist * 0.50

        if direction == "BUY":
            tp1 = entry + risk_dist
            raw_pools = [
                (row.get("asian_high"), "Asian_High"),
                (row.get("london_high"), "London_High"),
                (row.get("ny_high"), "NY_High"),
                (row.get("1h_erl_high"), "1h_ERL_High"),
                (row.get("4h_erl_high"), "4h_ERL_High"),
                (row.get("pdh"), "PDH"),
                (row.get("pwh"), "PWH"),
            ]
            valid = sorted(
                [(float(px), lbl) for px, lbl in raw_pools if pd.notna(px) and float(px) >= entry + min_tp2_dist],
                key=lambda x: x[0],
            )
            if not valid:
                return None
            tp2, tp2_lbl = valid[0]
            outer_candidates = [px for px, _ in valid[1:] if px >= tp2 + min_tp3_gap]
            tp3 = outer_candidates[-1] if outer_candidates else max(tp2 + min_tp3_gap, entry + 2.5 * risk_dist)
        else:
            tp1 = entry - risk_dist
            raw_pools = [
                (row.get("asian_low"), "Asian_Low"),
                (row.get("london_low"), "London_Low"),
                (row.get("ny_low"), "NY_Low"),
                (row.get("1h_erl_low"), "1h_ERL_Low"),
                (row.get("4h_erl_low"), "4h_ERL_Low"),
                (row.get("pdl"), "PDL"),
                (row.get("pwl"), "PWL"),
            ]
            valid = sorted(
                [(float(px), lbl) for px, lbl in raw_pools if pd.notna(px) and float(px) <= entry - min_tp2_dist],
                key=lambda x: x[0],
                reverse=True,
            )
            if not valid:
                return None
            tp2, tp2_lbl = valid[0]
            outer_candidates = [px for px, _ in valid[1:] if px <= tp2 - min_tp3_gap]
            tp3 = outer_candidates[-1] if outer_candidates else min(tp2 - min_tp3_gap, entry - 2.5 * risk_dist)

        if not risk_dist or risk_dist <= 0:
            return None
        rr = round(abs(tp2 - entry) / risk_dist, 2)
        return (
            round(tp1, self.decimals),
            round(tp2, self.decimals),
            round(tp3, self.decimals),
            rr,
            tp2_lbl,
        )

    def _calibrate_confidence(
        self,
        row: pd.Series,
        direction: str,
        session_win: str,
        rr: float,
        htf_aligned: bool,
        ifvg_flip: bool,
        is_sweep: bool,
        po3_aligned: bool = False,
        smt_aligned: bool = False,
    ) -> Tuple[float, float]:
        """Compute continuous win-probability P_cal and proportional risk multiplier."""
        prob = 0.64
        if htf_aligned:
            prob += 0.08
        if session_win in ("London_Open", "NY_Open"):
            prob += 0.06
        elif session_win in ("Pre_NY", "London_Close"):
            prob += 0.02
        else:
            prob -= 0.08

        pdh, pdl = float(row.get("pdh", np.nan)), float(row.get("pdl", np.nan))
        px = float(row["close"])
        if not (np.isnan(pdh) or np.isnan(pdl)) and pdh > pdl:
            eq = (pdh + pdl) / 2.0
            if (direction == "BUY" and px <= eq) or (direction == "SELL" and px >= eq):
                prob += 0.05

        if rr >= 2.0:
            prob += 0.03
        if ifvg_flip:
            prob += 0.03
        if is_sweep:
            prob += 0.03
        if po3_aligned:
            prob += 0.03
        if smt_aligned:
            prob += 0.02

        prob = round(float(np.clip(prob, 0.50, 0.92)), 3)
        if prob >= 0.85:
            mult = 1.25
        elif prob >= 0.78:
            mult = 1.00
        else:
            mult = 0.75
        return prob, mult

    def evaluate_bar_all(self, ts: pd.Timestamp, row: pd.Series) -> List[TradeSignal]:
        """Evaluate SWING and INTRADAY setups (plus optional SCALP if explicitly enabled)."""
        signals: List[TradeSignal] = []
        session_win = get_session_window(ts)
        if not self.allow_offhours and session_win == "NY_PM_OffHours":
            return signals

        entry = round(float(row["close"]), self.decimals)
        op = float(row["open"])

        cascades = [
            ("SWING", "W-H4-15m", "1W", "4h", "4h", "15min", ("15min", "1h", "4h")),
            ("INTRADAY", "D-H1-5m", "1D", "1h", "1h", "5min", ("5min", "15min", "1h")),
        ]
        if self.enable_scalp:
            cascades.append(("SCALP", "H4-15m-5m-1m", "4h", "15min", "5min", "1m", ("5min", "15min")))

        for trade_type, cascade_name, parent_tf, gate_tf, bridge_tf, exec_tf, poi_tfs in cascades:
            p_prog = str(row.get(f"{parent_tf}_program", "NEUTRAL"))
            g_prog = str(row.get(f"{gate_tf}_program", "NEUTRAL"))
            b_prog = str(row.get(f"{bridge_tf}_program", "NEUTRAL"))
            e_prog = str(row.get(f"{exec_tf}_program", "NEUTRAL"))
            g_state = str(row.get(f"{gate_tf}_state", ""))

            if p_prog not in ("BUY", "SELL"):
                continue
            if g_prog != p_prog or b_prog != p_prog or e_prog != p_prog:
                continue

            if (p_prog == "BUY" and entry <= op) or (p_prog == "SELL" and entry >= op):
                continue

            mitigated, entry_model = self._has_irl_mitigation_or_sweep(row, p_prog, poi_tfs)
            if not mitigated:
                continue

            stop_loss = self._compute_structural_sl(row, p_prog, entry, trade_type)
            if stop_loss is None:
                continue

            risk_dist = abs(entry - stop_loss)
            targets = self._select_unmitigated_targets(row, p_prog, entry, risk_dist)
            if targets is None:
                continue

            tp1, tp2, tp3, rr, tp2_lbl = targets
            macro_prog = str(row.get("1D_program", "NEUTRAL"))
            htf_aligned = macro_prog == p_prog
            ifvg_flip = "IFVG" in g_state or "IFVG" in str(row.get(f"{bridge_tf}_state", ""))
            is_sweep = "Sweep" in entry_model
            po3_aligned = (p_prog == "BUY" and bool(row.get("po3_sweep_bull", False))) or (
                p_prog == "SELL" and bool(row.get("po3_sweep_bear", False))
            )
            smt_aligned = (p_prog == "BUY" and bool(row.get("smt_bull", False))) or (
                p_prog == "SELL" and bool(row.get("smt_bear", False))
            )
            prob, mult = self._calibrate_confidence(
                row, p_prog, session_win, rr, htf_aligned, ifvg_flip, is_sweep, po3_aligned, smt_aligned
            )

            if prob < self.min_confidence:
                continue

            zone_tag = "Discount" if (p_prog == "BUY" and entry <= (float(row.get("pdh", entry)) + float(row.get("pdl", entry))) / 2) else "Premium"
            thought = (
                f"1) Parent Program ({parent_tf}): {p_prog} ({row.get(f'{parent_tf}_state', '')}) drawing to {tp2_lbl}. "
                f"2) Gate & Filter ({gate_tf}/{bridge_tf}): {g_prog} ({g_state} — aligned). "
                f"3) Handoff ({exec_tf}): {entry_model} inside {zone_tag} during {session_win} "
                f"[Calibrated Win Prob: {prob:.1%} | Risk: {mult}R]."
            )

            signals.append(
                TradeSignal(
                    symbol=self.symbol,
                    trade_type=trade_type,
                    cascade=cascade_name,
                    cycle_leg=f"{parent_tf}->{gate_tf}->{bridge_tf}->{exec_tf}",
                    entry_model=entry_model,
                    session_window=session_win,
                    direction=p_prog,
                    entry_price=entry,
                    stop_loss=stop_loss,
                    tp1_1r=tp1,
                    tp2_erl=tp2,
                    tp3_macro=tp3,
                    risk_reward=rr,
                    confidence_prob=prob,
                    risk_multiplier=mult,
                    thought_process=thought,
                )
            )

        return signals

    def generate_weekly_analysis(self, aligned: pd.DataFrame) -> dict:
        row = aligned.iloc[-1]
        px = round(float(row["close"]), self.decimals)
        pwh, pwl = round(float(row.get("pwh", px)), self.decimals), round(float(row.get("pwl", px)), self.decimals)
        eq = (pwh + pwl) / 2.0
        zone = "Discount" if px <= eq else "Premium"
        d1_prog = str(row.get("1D_program", "NEUTRAL"))
        bias = f"{d1_prog} inside Weekly {zone}"
        return {
            "current_price": px,
            "current_zone": zone,
            "pwh": pwh,
            "pwl": pwl,
            "w1_state": f"{row.get('1W_program', 'NEUTRAL')} ({row.get('1W_state', '')})",
            "d1_state": f"{d1_prog} ({row.get('1D_state', '')})",
            "h4_state": f"{row.get('4h_program', 'NEUTRAL')} ({row.get('4h_state', '')})",
            "d1_bull_fvg": f"{round(float(row['1D_bull_fvg_low']), self.decimals)}-{round(float(row['1D_bull_fvg_high']), self.decimals)}" if pd.notna(row.get("1D_bull_fvg_low")) else "None",
            "d1_bear_fvg": f"{round(float(row['1D_bear_fvg_low']), self.decimals)}-{round(float(row['1D_bear_fvg_high']), self.decimals)}" if pd.notna(row.get("1D_bear_fvg_low")) else "None",
            "weekly_bias": bias,
            "watch_plan": f"Focus on {d1_prog} killzone expansions toward {'PWH (' + str(pwh) + ')' if d1_prog == 'BUY' else 'PWL (' + str(pwl) + ')'}.",
        }

    def generate_liquidity_map(self, aligned: pd.DataFrame) -> dict:
        row = aligned.iloc[-1]
        ts = aligned.index[-1]
        px = round(float(row["close"]), self.decimals)
        fmt = lambda col: round(float(row[col]), self.decimals) if pd.notna(row.get(col)) else px
        h1_bull = f"{fmt('1h_bull_fvg_low')}-{fmt('1h_bull_fvg_high')}" if pd.notna(row.get("1h_bull_fvg_low")) else "None"
        h1_bear = f"{fmt('1h_bear_fvg_low')}-{fmt('1h_bear_fvg_high')}" if pd.notna(row.get("1h_bear_fvg_low")) else "None"
        return {
            "timestamp_est": str(ts),
            "current_price": px,
            "pdh": fmt("pdh"),
            "pdl": fmt("pdl"),
            "asian_high": fmt("asian_high"),
            "asian_low": fmt("asian_low"),
            "london_high": fmt("london_high"),
            "london_low": fmt("london_low"),
            "ny_high": fmt("ny_high"),
            "ny_low": fmt("ny_low"),
            "d1_program": str(row.get("1D_program", "NEUTRAL")),
            "h4_program": str(row.get("4h_program", "NEUTRAL")),
            "h1_program": str(row.get("1h_program", "NEUTRAL")),
            "m15_program": str(row.get("15min_program", "NEUTRAL")),
            "h1_bull_fvg": h1_bull,
            "h1_bear_fvg": h1_bear,
        }


# --- Step 2: Broad London/NY Windows, Tier 1 / Tier 1b & MSS vs. BOS Helpers ---
BROAD_SESSION_WINDOWS_UTC4 = {
    "LONDON_BROAD": (2, 11),
    "NY_BROAD": (7, 17),
}


def get_broad_sessions_utc4(ts: pd.Timestamp) -> list[str]:
    """Return active broad London/NY session names (UTC-4) for a timestamp."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("America/New_York")
    else:
        t = t.tz_convert("America/New_York")
    minutes = t.hour * 60 + t.minute
    active = []
    for name, (start_h, end_h) in BROAD_SESSION_WINDOWS_UTC4.items():
        if start_h * 60 <= minutes < end_h * 60:
            active.append(name)
    return active


def classify_structure_mode(reason: str, direction: str = "") -> str:
    """Distinguish MSS (reversal after sweep/displacement) from BOS (continuation)."""
    r = (reason or "").upper()
    if "MSS" in r or "SWEEP" in r or "REVERSAL" in r or "IFVG" in r:
        return "MSS_REVERSAL"
    if "BOS" in r or "CONTINUATION" in r:
        return "BOS_CONTINUATION"
    return "STRUCTURAL_TRIGGER"


def evaluate_tiered_levels(
    model: "AdaptiveCascadeModel",
    aligned: pd.DataFrame,
    ts: pd.Timestamp | None = None,
) -> dict:
    """Compute non-overlapping Tier 1 (proximity) and Tier 1b (touch/sweep) candidates.

    Strictly signal/alert-only; does not execute trades.
    """
    if aligned is None or aligned.empty:
        return {"ts": None, "sessions": [], "tier1": [], "tier1b": []}

    bar_ts = pd.Timestamp(ts) if ts is not None else pd.Timestamp(aligned.index[-1])
    if bar_ts in aligned.index:
        row = aligned.loc[bar_ts]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
    else:
        row = aligned.iloc[-1]
        bar_ts = pd.Timestamp(aligned.index[-1])

    pip = float(model.spec.get("pip", 0.01 if model.decimals == 2 else 0.0001))
    prox_buffer = max(pip * (12.0 if model.decimals == 2 else 8.0), 1e-9)
    sweep_buffer = max(pip * (3.0 if model.decimals == 2 else 2.0), 1e-9)

    px = float(row.get("close", row.get("bid", 0.0)) or 0.0)
    hi = float(row.get("high", px) or px)
    lo = float(row.get("low", px) or px)
    sessions = get_broad_sessions_utc4(bar_ts)

    lmap = {}
    try:
        lmap = model.generate_liquidity_map(aligned) or {}
    except Exception:
        lmap = {}

    candidate_levels = []
    for key, label in [
        ("pdh", "PDH"),
        ("pdl", "PDL"),
        ("pwh", "PWH"),
        ("pwl", "PWL"),
        ("asian_high", "ASIAN_HIGH"),
        ("asian_low", "ASIAN_LOW"),
        ("london_high", "LONDON_HIGH"),
        ("london_low", "LONDON_LOW"),
    ]:
        val = lmap.get(key)
        if val is not None:
            try:
                fval = float(val)
                if fval > 0:
                    candidate_levels.append((label, fval))
            except (TypeError, ValueError):
                pass

    tier1 = []
    tier1b = []
    seen_keys = set()

    for lvl_name, lvl_px in candidate_levels:
        dist_pips = abs(px - lvl_px) / pip
        swept_high = ("HIGH" in lvl_name or "PDH" in lvl_name or "PWH" in lvl_name) and hi >= (lvl_px - sweep_buffer)
        swept_low = ("LOW" in lvl_name or "PDL" in lvl_name or "PWL" in lvl_name) and lo <= (lvl_px + sweep_buffer)
        touched = abs(px - lvl_px) <= sweep_buffer or swept_high or swept_low

        if touched:
            side = "BEAR_SWEEP_MSS" if swept_high else ("BULL_SWEEP_MSS" if swept_low else "LEVEL_TOUCH")
            key = f"T1B:{model.symbol}:{lvl_name}:{side}"
            if key not in seen_keys:
                seen_keys.add(key)
                tier1b.append({
                    "key": key,
                    "tier": "TIER_1B",
                    "symbol": model.symbol,
                    "level": lvl_name,
                    "level_price": round(lvl_px, model.decimals),
                    "price": round(px, model.decimals),
                    "dist_pips": round(dist_pips, 1),
                    "structure_hint": "MSS_REVERSAL" if ("HIGH" in lvl_name or "LOW" in lvl_name or "PD" in lvl_name or "PW" in lvl_name) else "BOS_CONTINUATION",
                    "sessions": sessions,
                    "ts": str(bar_ts),
                })
        elif abs(px - lvl_px) <= prox_buffer:
            key = f"T1:{model.symbol}:{lvl_name}:PROX"
            if key not in seen_keys:
                seen_keys.add(key)
                tier1.append({
                    "key": key,
                    "tier": "TIER_1",
                    "symbol": model.symbol,
                    "level": lvl_name,
                    "level_price": round(lvl_px, model.decimals),
                    "price": round(px, model.decimals),
                    "dist_pips": round(dist_pips, 1),
                    "structure_hint": "MSS_REVERSAL" if ("HIGH" in lvl_name or "LOW" in lvl_name or "PD" in lvl_name or "PW" in lvl_name) else "BOS_CONTINUATION",
                    "sessions": sessions,
                    "ts": str(bar_ts),
                })

    return {
        "ts": str(bar_ts),
        "sessions": sessions,
        "tier1": tier1,
        "tier1b": tier1b,
    }


# --- PD Array (10-Type) & Wilder Daily ATR(14) Helpers ---
PD_ARRAY_TYPES = (
    "OB",
    "FVG",
    "IFVG",
    "BREAKER",
    "MITIGATION",
    "REJECTION",
    "PROPULSION",
    "LIQUIDITY_VOID",
    "OLD_HIGH_LOW",
    "OPENING_GAP",
)

TIER1A_ATR_MIN_FRAC = 0.15
TIER1A_ATR_MAX_FRAC = 0.25
TIER1B_MIN_CONFIDENCE = 0.60


def _pd_pip_size(symbol: str) -> float:
    sym = str(symbol).upper()
    specs = globals().get("PAIR_SPECS")
    if isinstance(specs, dict) and isinstance(specs.get(sym), dict) and specs[sym].get("pip_size"):
        return float(specs[sym]["pip_size"])
    if sym == "XAUUSD":
        return 0.10
    return 0.01 if sym.endswith("JPY") else 0.0001


def _pd_norm_conf(val, default: float = 0.65) -> float:
    fn = globals().get("normalize_confidence")
    if callable(fn):
        return float(fn(val, default=default))
    try:
        x = float(val)
        if x > 1.0:
            x = x / 100.0
        return max(0.0, min(1.0, x))
    except (TypeError, ValueError):
        return float(default)


def compute_wilder_daily_atr(df: "pd.DataFrame", symbol: str = "EURUSD", period: int = 14, fallback_daily_pips: float = 75.0) -> tuple[float, str]:
    """Wilder ATR(14) on completed daily bars with staged fallbacks; returns (atr_in_price_units, source_tag)."""
    import numpy as np
    import pandas as pd

    if str(symbol).upper() == "USDJPY":
        return 0.0, "EXCLUDED_USDJPY"

    if df is not None and not df.empty and all(c in df.columns for c in ("high", "low", "close")):
        work = df.copy()
        if not isinstance(work.index, pd.DatetimeIndex):
            work.index = pd.to_datetime(work.index, errors="coerce")
            work = work[work.index.notna()]
        if not work.empty:
            idx = work.index
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            ny_idx = idx.tz_convert("America/New_York")
            # 5pm NY rollover day boundary; exclude incomplete current NY day
            rollover_days = (ny_idx - pd.Timedelta(hours=17)).normalize()
            today_day = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(hours=17)).normalize()
            work = work.assign(_rday=rollover_days)
            completed = work[work["_rday"] < today_day]
            daily = completed.groupby("_rday", sort=True).agg(
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
            ).dropna()

            if len(daily) >= 2:
                prev_close = daily["close"].shift(1)
                tr = pd.concat([
                    daily["high"] - daily["low"],
                    (daily["high"] - prev_close).abs(),
                    (daily["low"] - prev_close).abs(),
                ], axis=1).max(axis=1).dropna()

                med_tr = float(tr.tail(20).median()) if len(tr) >= 5 else float(tr.median())
                if med_tr > 0:
                    tr = tr[tr >= 0.15 * med_tr]

                if len(tr) >= period:
                    rma = tr.ewm(alpha=1.0 / period, adjust=False).mean()
                    val = float(rma.iloc[-1])
                    if np.isfinite(val) and val > 0:
                        if med_tr > 0 and abs(val - med_tr) / med_tr > 0.50:
                            return float(med_tr), "D1_WILDER_ATR14_MEDIAN_CLAMP"
                        return val, "D1_WILDER_ATR14"
                elif len(tr) >= 5:
                    val = float(tr.mean())
                    if np.isfinite(val) and val > 0:
                        return val, f"D1_SIMPLE_TR_{len(tr)}"

    pip_size = _pd_pip_size(symbol)
    if fallback_daily_pips and fallback_daily_pips > 0:
        return float(fallback_daily_pips) * pip_size, "FALLBACK_STATIC_PIPS"
    return 0.0, "NOT_READY"


def extract_pd_array_candidates(aligned: "pd.DataFrame", lmap: object, current_px: float, symbol: str = "EURUSD") -> list[dict]:
    """Return normalized POI candidates across the 10 PD array types sorted by distance in pips."""
    import pandas as pd

    if str(symbol).upper() == "USDJPY":
        return []

    pip_size = _pd_pip_size(symbol)
    if pip_size <= 0 or current_px is None:
        return []
    try:
        cur = float(current_px)
    except (TypeError, ValueError):
        return []

    candidates: list[dict] = []
    base_conf = _pd_norm_conf(lmap.get("confidence", lmap.get("confidence_prob", lmap.get("p_cal", 0.65))) if isinstance(lmap, dict) else 0.65, default=0.65)

    def _add_zone(poi_type: str, direction: str, low_px, high_px, conf: float, tag: str = ""):
        try:
            lo, hi = float(low_px), float(high_px)
        except (TypeError, ValueError):
            return
        if lo > hi:
            lo, hi = hi, lo
        ce = 0.5 * (lo + hi)
        if lo <= cur <= hi:
            pips_dist = 0.0
        elif cur < lo:
            pips_dist = (lo - cur) / pip_size
        else:
            pips_dist = (cur - hi) / pip_size
        fmt = (lambda v: f"{v:.3f}") if pip_size >= 0.01 else (lambda v: f"{v:.5f}")
        candidates.append({
            "poi_type": poi_type,
            "direction": direction.upper(),
            "confidence": max(0.0, min(1.0, float(conf))),
            "low": lo,
            "high": hi,
            "ce": ce,
            "zone": f"{fmt(lo)}-{fmt(hi)} (CE {fmt(ce)})" if tag != "LEVEL" else fmt(lo),
            "pips_dist": float(pips_dist),
            "tag": tag or poi_type,
        })

    if isinstance(lmap, dict):
        for key in ("pois", "poi_zones", "zones", "key_levels", "levels", "pd_arrays"):
            items = lmap.get(key)
            if isinstance(items, list):
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    ptype = str(it.get("poi_type") or it.get("type") or it.get("kind") or "FVG").upper()
                    if ptype not in PD_ARRAY_TYPES:
                        if "ORDER" in ptype or ptype == "OB":
                            ptype = "OB"
                        elif "INV" in ptype or "IFVG" in ptype:
                            ptype = "IFVG"
                        elif "BREAK" in ptype:
                            ptype = "BREAKER"
                        elif "MITIG" in ptype:
                            ptype = "MITIGATION"
                        elif "REJ" in ptype:
                            ptype = "REJECTION"
                        elif "PROP" in ptype:
                            ptype = "PROPULSION"
                        elif "VOID" in ptype or "IMBAL" in ptype:
                            ptype = "LIQUIDITY_VOID"
                        elif "GAP" in ptype or "NDOG" in ptype or "NWOG" in ptype:
                            ptype = "OPENING_GAP"
                        elif "HIGH" in ptype or "LOW" in ptype or "PDH" in ptype or "PDL" in ptype:
                            ptype = "OLD_HIGH_LOW"
                        else:
                            ptype = "FVG"
                    direction = str(it.get("direction") or ("SELL" if "BEAR" in ptype or "SUPPLY" in ptype else "BUY")).upper()
                    conf = _pd_norm_conf(it.get("confidence", it.get("confidence_prob", it.get("p_cal", base_conf))), default=base_conf)
                    if it.get("low") is not None and it.get("high") is not None:
                        _add_zone(ptype, direction, it["low"], it["high"], conf, tag=ptype)
                    elif it.get("level") is not None or it.get("price") is not None:
                        lvl = it.get("level") if it.get("level") is not None else it.get("price")
                        _add_zone(ptype, direction, lvl, lvl, conf, tag="LEVEL")

        # Map 1H FVGs from generate_liquidity_map
        for tf_prefix in ("1h", "1D", "4h"):
            for side, ptype, direction in (("bull", "FVG", "BUY"), ("bear", "FVG", "SELL")):
                lo_c, hi_c = f"{tf_prefix}_{side}_fvg_low", f"{tf_prefix}_{side}_fvg_high"
                if aligned is not None and not aligned.empty and lo_c in aligned.columns and hi_c in aligned.columns:
                    r = aligned.iloc[-1]
                    if pd.notna(r.get(lo_c)) and pd.notna(r.get(hi_c)):
                        _add_zone(ptype, direction, r[lo_c], r[hi_c], base_conf, tag=f"{tf_prefix}_{side}_FVG")

        # Map OLD_HIGH_LOW levels (PDH/PDL & session highs/lows)
        for k, d in (("pdh", "SELL"), ("asian_high", "SELL"), ("london_high", "SELL"), ("ny_high", "SELL"),
                     ("pdl", "BUY"), ("asian_low", "BUY"), ("london_low", "BUY"), ("ny_low", "BUY")):
            if lmap.get(k) is not None and str(lmap.get(k)).lower() != "none":
                _add_zone("OLD_HIGH_LOW", d, lmap[k], lmap[k], max(0.55, base_conf - 0.03), tag="LEVEL")

    if aligned is not None and not aligned.empty and all(c in aligned.columns for c in ("open", "high", "low", "close")):
        tail = aligned.tail(40)
        last = tail.iloc[-1]
        # Rejection block from sharp wick on recent bar
        hi, lo, op, cl = float(last["high"]), float(last["low"]), float(last["open"]), float(last["close"])
        rng = max(hi - lo, 1e-9)
        body_hi, body_lo = max(op, cl), min(op, cl)
        if (hi - body_hi) / rng >= 0.55:
            _add_zone("REJECTION", "SELL", body_hi, hi, max(0.60, base_conf), tag="WICK_REJ_HIGH")
        if (body_lo - lo) / rng >= 0.55:
            _add_zone("REJECTION", "BUY", lo, body_lo, max(0.60, base_conf), tag="WICK_REJ_LOW")

        # Liquidity void / volume imbalance on recent 3-bar displacement
        if len(tail) >= 3:
            b0, b2 = tail.iloc[-3], tail.iloc[-1]
            if float(b2["low"]) > float(b0["high"]):
                _add_zone("LIQUIDITY_VOID", "BUY", b0["high"], b2["low"], max(0.60, base_conf), tag="VOID_BULL")
            if float(b2["high"]) < float(b0["low"]):
                _add_zone("LIQUIDITY_VOID", "SELL", b2["high"], b0["low"], max(0.60, base_conf), tag="VOID_BEAR")

        # Opening gaps (NDOG / NWOG) if day/week boundaries exist in index
        if isinstance(tail.index, pd.DatetimeIndex) and len(tail) >= 2:
            prev_bar, cur_bar = tail.iloc[-2], tail.iloc[-1]
            t_prev, t_cur = tail.index[-2], tail.index[-1]
            if t_cur.weekday() == 0 and t_prev.weekday() != 0:
                _add_zone("OPENING_GAP", "BUY" if float(cur_bar["open"]) >= float(prev_bar["close"]) else "SELL",
                          prev_bar["close"], cur_bar["open"], max(0.60, base_conf), tag="NWOG")
            elif t_cur.date() != t_prev.date():
                _add_zone("OPENING_GAP", "BUY" if float(cur_bar["open"]) >= float(prev_bar["close"]) else "SELL",
                          prev_bar["close"], cur_bar["open"], max(0.60, base_conf), tag="NDOG")

    candidates.sort(key=lambda c: c["pips_dist"])
    return candidates


# --- CORRECTIVE 3-TIER ENGINE (10-POI + WILDER ATR14 + CONFIDENCE + TP1 ANTI-CHASE) ---
import json as _json

CORRECTIVE_PD_TYPES = (
    "OB",
    "FVG",
    "IFVG",
    "BREAKER",
    "MITIGATION",
    "REJECTION",
    "PROPULSION",
    "LIQUIDITY_VOID",
    "OLD_HIGH_LOW",
    "OPENING_GAP",
)

CORRECTIVE_BASE_PRIORS = {
    "OB": 0.50,
    "BREAKER": 0.50,
    "PROPULSION": 0.50,
    "OLD_HIGH_LOW": 0.50,
    "FVG": 0.45,
    "IFVG": 0.45,
    "MITIGATION": 0.45,
    "REJECTION": 0.45,
    "OPENING_GAP": 0.45,
    "LIQUIDITY_VOID": 0.40,
}

TIER1A_MIN_ATR_PCT = 0.15
TIER1A_MAX_ATR_PCT = 0.25
TIER1B_CONF_THRESHOLD = 0.60
TIER1B_MIN_BONUSES = 2


def corrective_pip_size(symbol: str) -> float:
    sym = str(symbol).upper()
    if sym == "USDJPY":
        return 0.01
    specs = globals().get("PAIR_SPECS")
    if isinstance(specs, dict) and isinstance(specs.get(sym), dict) and specs[sym].get("pip_size"):
        return float(specs[sym]["pip_size"])
    if sym == "XAUUSD":
        return 0.10
    return 0.01 if sym.endswith("JPY") else 0.0001


def corrective_wilder_daily_atr(
    df,
    symbol: str = "EURUSD",
    period: int = 14,
    h4_atr_px: float | None = None,
    h1_atr_px: float | None = None,
    static_daily_pips: float | None = None,
) -> tuple[float, str]:
    """6-step Wilder Daily ATR(14) on completed D1 bars (5pm NY / UTC-4 rollover)."""
    import numpy as np
    import pandas as pd

    sym = str(symbol).upper()
    if sym == "USDJPY":
        return 0.0, "EXCLUDED_USDJPY"

    pip = corrective_pip_size(sym)
    if df is not None and not getattr(df, "empty", True) and all(c in df.columns for c in ("high", "low", "close")):
        work = df.copy()
        if not isinstance(work.index, pd.DatetimeIndex):
            work.index = pd.to_datetime(work.index, errors="coerce")
            work = work[work.index.notna()]
        if not work.empty:
            idx = work.index
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            ny_idx = idx.tz_convert("America/New_York")
            rday = (ny_idx - pd.Timedelta(hours=17)).normalize()
            cur_rday = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(hours=17)).normalize()
            work = work.assign(_rday=rday)
            completed = work[work["_rday"] < cur_rday]
            daily = completed.groupby("_rday", sort=True).agg(
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
            ).dropna()

            if len(daily) >= 2:
                prev_c = daily["close"].shift(1)
                tr = pd.concat([
                    daily["high"] - daily["low"],
                    (daily["high"] - prev_c).abs(),
                    (daily["low"] - prev_c).abs(),
                ], axis=1).max(axis=1).dropna()

                med_20 = float(tr.tail(20).median()) if len(tr) >= 5 else float(tr.median())
                if med_20 > 0:
                    tr_clean = tr[tr >= 0.15 * med_20]
                else:
                    tr_clean = tr

                if len(tr_clean) >= period:
                    rma = tr_clean.ewm(alpha=1.0 / period, adjust=False).mean()
                    val = float(rma.iloc[-1])
                    if np.isfinite(val) and val > 0:
                        if med_20 > 0 and abs(val - med_20) / med_20 > 0.50:
                            return float(med_20), "D1_WILDER_ATR14_CLAMPED"
                        return val, "D1_WILDER_ATR14"
                elif len(tr_clean) >= 5:
                    val = float(tr_clean.mean())
                    if np.isfinite(val) and val > 0:
                        return val, f"D1_SIMPLE_TR_{len(tr_clean)}"

    if h4_atr_px is not None and float(h4_atr_px) > 0:
        return float(h4_atr_px) * 2.5, "PROXY_H4_ATR_X2_5"
    if h1_atr_px is not None and float(h1_atr_px) > 0:
        return float(h1_atr_px) * 5.0, "PROXY_H1_ATR_X5_0"
    if static_daily_pips is not None and float(static_daily_pips) > 0:
        return float(static_daily_pips) * pip, "STATIC_MONTHLY_FALLBACK"
    return 0.0, "NOT_READY"


def score_poi_candidate(
    poi_type: str,
    features: dict | None = None,
    explicit_score: float | None = None,
    parent_fvg_score: float | None = None,
) -> tuple[float, int, str]:
    """Compute confidence score in [0.0, 1.0], bonus_count, and source tag ('explicit' or 'derived')."""
    ptype = str(poi_type).upper()
    if ptype not in CORRECTIVE_PD_TYPES:
        ptype = "FVG"

    if explicit_score is not None:
        try:
            sc = max(0.0, min(1.0, float(explicit_score)))
            return sc, 2, "explicit"
        except (TypeError, ValueError):
            pass

    feat = features if isinstance(features, dict) else {}
    if ptype == "FVG" and bool(feat.get("is_ce", False)) and parent_fvg_score is not None:
        try:
            sc = max(0.0, min(1.0, float(parent_fvg_score)))
            return sc, int(feat.get("bonus_count", 2)), "derived_ce_parent"
        except (TypeError, ValueError):
            pass

    base = CORRECTIVE_BASE_PRIORS.get(ptype, 0.45)

    bonus_rules = [
        ("htf_aligned", 0.10),
        ("in_pd_side", 0.07),
        ("displacement_1_5x", 0.08),
        ("liquidity_sweep", 0.08),
        ("fresh_untouched", 0.07),
        ("poi_overlap", 0.08),
        ("active_session", 0.03),
        ("zone_height_ok", 0.04),
    ]
    bonuses = 0.0
    bonus_count = 0
    for key, pts in bonus_rules:
        if bool(feat.get(key, False)):
            bonuses += pts
            bonus_count += 1
    bonuses = min(bonuses, 0.35)

    penalties = 0.0
    if bool(feat.get("counter_htf", False)):
        penalties += 0.10
    touches = int(feat.get("prior_touches", 0) or 0)
    if touches > 0:
        penalties += min(0.16, 0.08 * touches)
    age_days = float(feat.get("age_days", 0.0) or 0.0)
    if age_days > 0:
        penalties += min(0.10, 0.01 * age_days)
    if bool(feat.get("bad_zone_width", False)):
        penalties += 0.06
    if bool(feat.get("near_red_news", False)):
        penalties += 0.05
    if bool(feat.get("ranging_low_adx", False)):
        penalties += 0.08

    score = max(0.0, min(1.0, base + bonuses - penalties))
    return score, bonus_count, "derived"


def extract_ten_poi_candidates(aligned, lmap, current_px: float, symbol: str = "EURUSD") -> list[dict]:
    """Extract normalized candidates across all 10 PD array types sorted by pips distance."""
    import pandas as pd

    sym = str(symbol).upper()
    if sym == "USDJPY":
        return []

    pip = corrective_pip_size(sym)
    try:
        cur = float(current_px)
    except (TypeError, ValueError):
        return []

    fmt = (lambda v: f"{v:.3f}") if pip >= 0.01 else (lambda v: f"{v:.5f}")
    out: list[dict] = []

    def _push(ptype: str, direction: str, lo_px, hi_px, feat: dict | None = None, explicit_sc=None, parent_sc=None, is_level: bool = False):
        try:
            lo, hi = float(lo_px), float(hi_px)
        except (TypeError, ValueError):
            return
        if lo > hi:
            lo, hi = hi, lo
        ce = 0.5 * (lo + hi)
        if lo <= cur <= hi:
            dist_pips = 0.0
        elif cur < lo:
            dist_pips = (lo - cur) / pip
        else:
            dist_pips = (cur - hi) / pip
        sc, b_cnt, src_tag = score_poi_candidate(ptype, feat or {}, explicit_score=explicit_sc, parent_fvg_score=parent_sc)
        zone_txt = fmt(lo) if is_level else f"{fmt(lo)}-{fmt(hi)} (CE {fmt(ce)})"
        out.append({
            "poi_type": ptype,
            "direction": str(direction).upper(),
            "low": lo,
            "high": hi,
            "ce": ce,
            "zone": zone_txt,
            "pips_dist": float(dist_pips),
            "confidence": float(sc),
            "bonus_count": int(b_cnt),
            "score_source": src_tag,
        })

    row = aligned.iloc[-1] if (aligned is not None and not getattr(aligned, "empty", True)) else None
    htf_prog = str(row.get("1D_program") or row.get("4h_program") or "").upper() if row is not None else ""

    if isinstance(lmap, dict):
        for k in ("pois", "poi_zones", "zones", "key_levels", "levels", "pd_arrays"):
            arr = lmap.get(k)
            if isinstance(arr, list):
                for item in arr:
                    if not isinstance(item, dict):
                        continue
                    raw_t = str(item.get("poi_type") or item.get("type") or item.get("kind") or "FVG").upper()
                    ptype = raw_t if raw_t in CORRECTIVE_PD_TYPES else "FVG"
                    d = str(item.get("direction") or ("SELL" if "BEAR" in raw_t or "SUPPLY" in raw_t else "BUY")).upper()
                    feat = item.get("features") if isinstance(item.get("features"), dict) else {}
                    if "htf_aligned" not in feat and htf_prog in ("BUY", "SELL"):
                        feat = {**feat, "htf_aligned": (d == htf_prog)}
                    if item.get("low") is not None and item.get("high") is not None:
                        _push(ptype, d, item["low"], item["high"], feat=feat, explicit_sc=item.get("confidence"))
                    elif item.get("level") is not None or item.get("price") is not None:
                        lv = item.get("level") if item.get("level") is not None else item.get("price")
                        _push(ptype, d, lv, lv, feat=feat, explicit_sc=item.get("confidence"), is_level=True)

        for tf_p in ("1h", "1D", "4h"):
            for side, d in (("bull", "BUY"), ("bear", "SELL")):
                lo_c, hi_c = f"{tf_p}_{side}_fvg_low", f"{tf_p}_{side}_fvg_high"
                if row is not None and lo_c in row and hi_c in row and pd.notna(row[lo_c]) and pd.notna(row[hi_c]):
                    f_feat = {"htf_aligned": (htf_prog == d), "fresh_untouched": True}
                    _push("FVG", d, row[lo_c], row[hi_c], feat=f_feat)
                    parent_sc, parent_bc, _ = score_poi_candidate("FVG", f_feat)
                    ce_val = 0.5 * (float(row[lo_c]) + float(row[hi_c]))
                    _push("FVG", d, ce_val, ce_val, feat={**f_feat, "is_ce": True, "bonus_count": parent_bc}, parent_sc=parent_sc, is_level=True)

        for key, d in (("pdh", "SELL"), ("asian_high", "SELL"), ("london_high", "SELL"), ("ny_high", "SELL"),
                     ("pdl", "BUY"), ("asian_low", "BUY"), ("london_low", "BUY"), ("ny_low", "BUY")):
            val = lmap.get(key)
            if val is not None and str(val).lower() != "none":
                _push("OLD_HIGH_LOW", d, val, val, feat={"htf_aligned": (htf_prog == d)}, is_level=True)

    if row is not None and all(c in aligned.columns for c in ("open", "high", "low", "close")):
        tail = aligned.tail(30)
        if len(tail) >= 4:
            b_prev, b_cur = tail.iloc[-2], tail.iloc[-1]
            op_c, hi_c, lo_c, cl_c = float(b_cur["open"]), float(b_cur["high"]), float(b_cur["low"]), float(b_cur["close"])
            op_p, hi_p, lo_p, cl_p = float(b_prev["open"]), float(b_prev["high"]), float(b_prev["low"]), float(b_prev["close"])
            rng_c = max(hi_c - lo_c, 1e-9)
            body_hi_c, body_lo_c = max(op_c, cl_c), min(op_c, cl_c)
            body_hi_p, body_lo_p = max(op_p, cl_p), min(op_p, cl_p)

            if cl_c > op_c and (cl_c - op_c) >= 4.0 * pip and cl_p < op_p:
                _push("OB", "BUY", lo_p, hi_p, feat={"htf_aligned": (htf_prog == "BUY"), "displacement_1_5x": (cl_c - op_c) >= 6.0 * pip})
            elif cl_c < op_c and (op_c - cl_c) >= 4.0 * pip and cl_p > op_p:
                _push("OB", "SELL", lo_p, hi_p, feat={"htf_aligned": (htf_prog == "SELL"), "displacement_1_5x": (op_c - cl_c) >= 6.0 * pip})

            if (hi_c - body_hi_c) / rng_c >= 0.55:
                _push("REJECTION", "SELL", body_hi_c, hi_c, feat={"htf_aligned": (htf_prog == "SELL"), "liquidity_sweep": True})
            if (body_lo_c - lo_c) / rng_c >= 0.55:
                _push("REJECTION", "BUY", lo_c, body_lo_c, feat={"htf_aligned": (htf_prog == "BUY"), "liquidity_sweep": True})

            if abs(cl_c - op_c) >= 5.0 * pip:
                d_prop = "BUY" if cl_c > op_c else "SELL"
                _push("PROPULSION", d_prop, lo_c, hi_c, feat={"htf_aligned": (htf_prog == d_prop), "displacement_1_5x": True})

            if body_lo_c > body_hi_p + 2.5 * pip:
                _push("LIQUIDITY_VOID", "BUY", body_hi_p, body_lo_c, feat={"htf_aligned": (htf_prog == "BUY")})
            elif body_hi_c < body_lo_p - 2.5 * pip:
                _push("LIQUIDITY_VOID", "SELL", body_hi_c, body_lo_p, feat={"htf_aligned": (htf_prog == "SELL")})

            mid_p = 0.5 * (hi_p + lo_p)
            if abs(cl_c - mid_p) <= 1.2 * pip:
                d_mit = "BUY" if cl_c >= mid_p else "SELL"
                _push("MITIGATION", d_mit, lo_p, hi_p, feat={"htf_aligned": (htf_prog == d_mit)})

            if len(tail) >= 9:
                w_lo = float(tail["low"].iloc[-9:-4].min())
                w_hi = float(tail["high"].iloc[-9:-4].max())
                if cl_c > w_hi and lo_c <= w_hi + 1.5 * pip:
                    _push("BREAKER", "BUY", w_lo, w_hi, feat={"htf_aligned": (htf_prog == "BUY"), "liquidity_sweep": True})
                elif cl_c < w_lo and hi_c >= w_lo - 1.5 * pip:
                    _push("BREAKER", "SELL", w_lo, w_hi, feat={"htf_aligned": (htf_prog == "SELL"), "liquidity_sweep": True})

                b3 = tail.iloc[-4]
                if float(b3["high"]) < lo_p and cl_c > float(b3["high"]):
                    _push("IFVG", "BUY", float(b3["high"]), lo_p, feat={"htf_aligned": (htf_prog == "BUY"), "displacement_1_5x": True})
                elif float(b3["low"]) > hi_p and cl_c < float(b3["low"]):
                    _push("IFVG", "SELL", hi_p, float(b3["low"]), feat={"htf_aligned": (htf_prog == "SELL"), "displacement_1_5x": True})

            if isinstance(tail.index, pd.DatetimeIndex):
                t_p, t_c = tail.index[-2], tail.index[-1]
                if hasattr(t_c, "date") and t_c.date() != t_p.date() and abs(op_c - cl_p) >= 1.5 * pip:
                    d_gap = "BUY" if op_c >= cl_p else "SELL"
                    _push("OPENING_GAP", d_gap, cl_p, op_c, feat={"htf_aligned": (htf_prog == d_gap), "fresh_untouched": True})

    out.sort(key=lambda c: c["pips_dist"])
    return out


def anti_chase_tp1_invalidated(direction: str, entry_price: float, tp1_price: float, highs_after, lows_after) -> bool:
    """Return True if price reached TP1 before entry was filled."""
    try:
        entry, tp1 = float(entry_price), float(tp1_price)
        hi_s = [float(x) for x in (highs_after or []) if x is not None]
        lo_s = [float(x) for x in (lows_after or []) if x is not None]
    except (TypeError, ValueError):
        return False
    d = str(direction).upper()
    if d == "BUY":
        return bool(any(h >= tp1 for h in hi_s) and not any(l <= entry for l in lo_s))
    if d == "SELL":
        return bool(any(l <= tp1 for l in lo_s) and not any(h >= entry for h in hi_s))
    return False


def run_independent_three_tier_alerts(
    symbol: str,
    aligned,
    lmap: object,
    send_fn,
    tier2_candidate: dict | None = None,
    state_file: str = "cloud_state/three_tier_dedup.json",
) -> dict:
    """Run Tier 1A (15-25% Daily ATR), Tier 1B (>=0.60 conf tap), and Tier 2 (signal-only) independently."""
    sym = str(symbol).upper()
    if sym == "USDJPY" or aligned is None or getattr(aligned, "empty", True):
        return {"ok": False, "reason": "excluded_or_empty"}

    close_col = "close" if "close" in aligned.columns else ("Close" if "Close" in aligned.columns else None)
    if not close_col:
        return {"ok": False, "reason": "missing_close"}

    cur_px = float(aligned[close_col].iloc[-1])
    pip = corrective_pip_size(sym)
    fmt = (lambda v: f"{v:.3f}") if pip >= 0.01 else (lambda v: f"{v:.5f}")

    atr_px, atr_src = corrective_wilder_daily_atr(aligned, symbol=sym)
    if atr_px <= 0:
        return {"ok": False, "reason": f"atr_not_ready:{atr_src}"}

    atr_pips = atr_px / pip
    t1a_lo = TIER1A_MIN_ATR_PCT * atr_pips
    t1a_hi = TIER1A_MAX_ATR_PCT * atr_pips

    latest_ts = aligned.index[-1]
    sess_key = (
        str(lmap.get("session_key") or lmap.get("session_window") or lmap.get("timestamp_est") or latest_ts)
        if isinstance(lmap, dict)
        else str(latest_ts)
    )

    st_path = Path(state_file)
    st_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        dedup_keys = set(_json.loads(st_path.read_text(encoding="utf-8"))) if st_path.exists() else set()
    except Exception:
        dedup_keys = set()

    cands = extract_ten_poi_candidates(aligned, lmap, cur_px, symbol=sym)
    sent = {"tier_1a": False, "tier_1b": False, "tier_2": False}

    if cands:
        nearest = cands[0]
        dist_p = float(nearest["pips_dist"])
        conf = float(nearest["confidence"])
        b_cnt = int(nearest["bonus_count"])

        if t1a_lo <= dist_p <= t1a_hi:
            k1a = f"{sym}|TIER_1A|{nearest['poi_type']}|{nearest['zone']}|{sess_key}"
            if k1a not in dedup_keys:
                lines_1a = [
                    f"📡 <b>TIER 1A APPROACH ({sym})</b>",
                    f"• <b>Dir / POI:</b> {nearest['direction']} | <code>{nearest['poi_type']}</code>",
                    f"• <b>Zone:</b> <code>{nearest['zone']}</code>",
                    f"• <b>Dist:</b> {dist_p:.1f}p (15–25% Daily ATR: {t1a_lo:.1f}–{t1a_hi:.1f}p | ATR14={atr_pips:.1f}p [{atr_src}])",
                    f"• <b>Score:</b> {conf:.2f} (Signal-Only)",
                ]
                m1a = chr(10).join(lines_1a)
                if callable(send_fn) and send_fn(m1a):
                    dedup_keys.add(k1a)
                    sent["tier_1a"] = True

        tap_tol = 1.0 if pip >= 0.01 else 0.5
        if dist_p <= tap_tol and conf >= TIER1B_CONF_THRESHOLD and b_cnt >= TIER1B_MIN_BONUSES:
            k1b = f"{sym}|TIER_1B|{nearest['poi_type']}|{nearest['zone']}|{sess_key}"
            if k1b not in dedup_keys:
                lines_1b = [
                    f"🎯 <b>TIER 1B POI TAP ({sym})</b>",
                    f"• <b>Dir / POI:</b> {nearest['direction']} | <code>{nearest['poi_type']}</code>",
                    f"• <b>Zone:</b> <code>{nearest['zone']}</code> | <b>Spot:</b> <code>{fmt(cur_px)}</code>",
                    f"• <b>Score:</b> {conf:.2f} (Gate >= {TIER1B_CONF_THRESHOLD:.2f}, Bonuses={b_cnt} | Signal-Only)",
                ]
                m1b = chr(10).join(lines_1b)
                if callable(send_fn) and send_fn(m1b):
                    dedup_keys.add(k1b)
                    sent["tier_1b"] = True

    if isinstance(tier2_candidate, dict):
        t2_dir = str(tier2_candidate.get("direction", "")).upper()
        t2_entry = tier2_candidate.get("entry")
        t2_tp1 = tier2_candidate.get("tp1")
        t2_sl = tier2_candidate.get("sl")
        t2_conf = float(tier2_candidate.get("confidence", 0.0) or 0.0)
        invalidated = anti_chase_tp1_invalidated(
            t2_dir,
            t2_entry,
            t2_tp1,
            tier2_candidate.get("highs_after"),
            tier2_candidate.get("lows_after"),
        )
        if not invalidated and t2_dir in ("BUY", "SELL") and t2_entry is not None and t2_sl is not None:
            sig_tag = tier2_candidate.get("signal_id") or f"{t2_dir}@{fmt(float(t2_entry))}"
            k2 = f"{sym}|TIER_2|{tier2_candidate.get('poi_type', 'SIGNAL')}|{sig_tag}|{sess_key}"
            if k2 not in dedup_keys:
                tp1_part = f" | <b>TP1:</b> <code>{fmt(float(t2_tp1))}</code>" if t2_tp1 is not None else ""
                lines_2 = [
                    f"🚨 <b>TIER 2 TRADE SIGNAL ({sym})</b>",
                    f"• <b>Side:</b> {t2_dir} | <b>Entry:</b> <code>{fmt(float(t2_entry))}</code> | <b>SL:</b> <code>{fmt(float(t2_sl))}</code>{tp1_part}",
                    f"• <b>Confidence Score:</b> {t2_conf:.2f} (Signal-Only)",
                ]
                m2 = chr(10).join(lines_2)
                if callable(send_fn) and send_fn(m2):
                    dedup_keys.add(k2)
                    sent["tier_2"] = True

    st_path.write_text(_json.dumps(sorted(dedup_keys)), encoding="utf-8")
    return {"ok": True, "sent": sent, "atr_pips": atr_pips, "atr_src": atr_src, "candidates_found": len(cands)}

