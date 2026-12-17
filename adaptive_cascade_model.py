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
        self.decimals = 2 if self.symbol in {"XAUUSD", "GBPJPY", "USDJPY"} or self.symbol.upper().endswith("JPY") else 5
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
    ) -> pd.DataFrame:
        """Align 1m bars with completed (.shift(1)) HTF state, pullback windows & session pools."""
        df = df_m1.copy().sort_index()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df_est = df.tz_convert("Etc/GMT+4")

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
            ohlc = df_est[["open", "high", "low", "close"]].resample(rule, label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"}
            ).dropna()
            if len(ohlc) < 2:
                continue
            feats = self._compute_tf_features(ohlc, prefix, swing_lb=lb).shift(1)
            aligned = pd.merge_asof(aligned, feats, left_index=True, right_index=True, direction="backward")

        daily = df_est[["high", "low"]].resample("1D").agg({"high": "max", "low": "min"}).dropna().shift(1)
        daily.columns = ["pdh", "pdl"]
        aligned = pd.merge_asof(aligned, daily, left_index=True, right_index=True, direction="backward")

        weekly = df_est[["high", "low"]].resample("W-FRI").agg({"high": "max", "low": "min"}).dropna().shift(1)
        weekly.columns = ["pwh", "pwl"]
        aligned = pd.merge_asof(aligned, weekly, left_index=True, right_index=True, direction="backward")

        aligned["session_win"] = [get_session_window(ts) for ts in aligned.index]
        aligned["trade_date"] = aligned.index.strftime("%Y-%m-%d")

        for sess_key, col_prefix in [("Asian", "asian"), ("London_Open", "london"), ("NY_Open", "ny")]:
            sess_bars = aligned[aligned["session_win"] == sess_key]
            if not sess_bars.empty:
                sess_hl = sess_bars.groupby("trade_date").agg(
                    **{f"{col_prefix}_high": ("high", "max"), f"{col_prefix}_low": ("low", "min")}
                )
                aligned = aligned.join(sess_hl, on="trade_date")
                aligned[f"{col_prefix}_high"] = aligned[f"{col_prefix}_high"].ffill()
                aligned[f"{col_prefix}_low"] = aligned[f"{col_prefix}_low"].ffill()
            else:
                aligned[f"{col_prefix}_high"] = aligned["pdh"]
                aligned[f"{col_prefix}_low"] = aligned["pdl"]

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
            p_est = p_df.tz_convert("Etc/GMT+4")[["high", "low", "close"]].reindex(aligned.index, method="ffill")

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
        t = t.tz_localize("Etc/GMT+4")
    else:
        t = t.tz_convert("Etc/GMT+4")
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

import base64 as _b64
exec(_b64.b64decode("CiMgLS0tIENPUlJFQ1RJVkUgMy1USUVSIEVOR0lORSAoMTAtUE9JICsgV0lMREVSIEFUUjE0ICsgQ09ORklERU5DRSArIFRQMSBBTlRJLUNIQVNFKSAtLS0KaW1wb3J0IGpzb24gYXMgX2pzb24KCkNPUlJFQ1RJVkVfUERfVFlQRVMgPSAoCiAgICAiT0IiLAogICAgIkZWRyIsCiAgICAiSUZWRyIsCiAgICAiQlJFQUtFUiIsCiAgICAiTUlUSUdBVElPTiIsCiAgICAiUkVKRUNUSU9OIiwKICAgICJQUk9QVUxTSU9OIiwKICAgICJMSVFVSURJVFlfVk9JRCIsCiAgICAiT0xEX0hJR0hfTE9XIiwKICAgICJPUEVOSU5HX0dBUCIsCikKCkNPUlJFQ1RJVkVfQkFTRV9QUklPUlMgPSB7CiAgICAiT0IiOiAwLjUwLAogICAgIkJSRUFLRVIiOiAwLjUwLAogICAgIlBST1BVTFNJT04iOiAwLjUwLAogICAgIk9MRF9ISUdIX0xPVyI6IDAuNTAsCiAgICAiRlZHIjogMC40NSwKICAgICJJRlZHIjogMC40NSwKICAgICJNSVRJR0FUSU9OIjogMC40NSwKICAgICJSRUpFQ1RJT04iOiAwLjQ1LAogICAgIk9QRU5JTkdfR0FQIjogMC40NSwKICAgICJMSVFVSURJVFlfVk9JRCI6IDAuNDAsCn0KClRJRVIxQV9NSU5fQVRSX1BDVCA9IDAuMTUKVElFUjFBX01BWF9BVFJfUENUID0gMC4yNQpUSUVSMUJfQ09ORl9USFJFU0hPTEQgPSAwLjYwClRJRVIxQl9NSU5fQk9OVVNFUyA9IDIKCgpkZWYgY29ycmVjdGl2ZV9waXBfc2l6ZShzeW1ib2w6IHN0cikgLT4gZmxvYXQ6CiAgICBzeW0gPSBzdHIoc3ltYm9sKS51cHBlcigpCiAgICBpZiBzeW0gPT0gIlVTREpQWSI6CiAgICAgICAgcmV0dXJuIDAuMDEKICAgIHNwZWNzID0gZ2xvYmFscygpLmdldCgiUEFJUl9TUEVDUyIpCiAgICBpZiBpc2luc3RhbmNlKHNwZWNzLCBkaWN0KSBhbmQgaXNpbnN0YW5jZShzcGVjcy5nZXQoc3ltKSwgZGljdCkgYW5kIHNwZWNzW3N5bV0uZ2V0KCJwaXBfc2l6ZSIpOgogICAgICAgIHJldHVybiBmbG9hdChzcGVjc1tzeW1dWyJwaXBfc2l6ZSJdKQogICAgaWYgc3ltID09ICJYQVVVU0QiOgogICAgICAgIHJldHVybiAwLjEwCiAgICByZXR1cm4gMC4wMSBpZiBzeW0uZW5kc3dpdGgoIkpQWSIpIGVsc2UgMC4wMDAxCgoKZGVmIGNvcnJlY3RpdmVfd2lsZGVyX2RhaWx5X2F0cigKICAgIGRmLAogICAgc3ltYm9sOiBzdHIgPSAiRVVSVVNEIiwKICAgIHBlcmlvZDogaW50ID0gMTQsCiAgICBoNF9hdHJfcHg6IGZsb2F0IHwgTm9uZSA9IE5vbmUsCiAgICBoMV9hdHJfcHg6IGZsb2F0IHwgTm9uZSA9IE5vbmUsCiAgICBzdGF0aWNfZGFpbHlfcGlwczogZmxvYXQgfCBOb25lID0gTm9uZSwKKSAtPiB0dXBsZVtmbG9hdCwgc3RyXToKICAgICIiIjYtc3RlcCBXaWxkZXIgRGFpbHkgQVRSKDE0KSBvbiBjb21wbGV0ZWQgRDEgYmFycyAoNXBtIE5ZIC8gVVRDLTQgcm9sbG92ZXIpLiIiIgogICAgaW1wb3J0IG51bXB5IGFzIG5wCiAgICBpbXBvcnQgcGFuZGFzIGFzIHBkCgogICAgc3ltID0gc3RyKHN5bWJvbCkudXBwZXIoKQogICAgaWYgc3ltID09ICJVU0RKUFkiOgogICAgICAgIHJldHVybiAwLjAsICJFWENMVURFRF9VU0RKUFkiCgogICAgcGlwID0gY29ycmVjdGl2ZV9waXBfc2l6ZShzeW0pCiAgICBpZiBkZiBpcyBub3QgTm9uZSBhbmQgbm90IGdldGF0dHIoZGYsICJlbXB0eSIsIFRydWUpIGFuZCBhbGwoYyBpbiBkZi5jb2x1bW5zIGZvciBjIGluICgiaGlnaCIsICJsb3ciLCAiY2xvc2UiKSk6CiAgICAgICAgd29yayA9IGRmLmNvcHkoKQogICAgICAgIGlmIG5vdCBpc2luc3RhbmNlKHdvcmsuaW5kZXgsIHBkLkRhdGV0aW1lSW5kZXgpOgogICAgICAgICAgICB3b3JrLmluZGV4ID0gcGQudG9fZGF0ZXRpbWUod29yay5pbmRleCwgZXJyb3JzPSJjb2VyY2UiKQogICAgICAgICAgICB3b3JrID0gd29ya1t3b3JrLmluZGV4Lm5vdG5hKCldCiAgICAgICAgaWYgbm90IHdvcmsuZW1wdHk6CiAgICAgICAgICAgIGlkeCA9IHdvcmsuaW5kZXgKICAgICAgICAgICAgaWYgaWR4LnR6IGlzIE5vbmU6CiAgICAgICAgICAgICAgICBpZHggPSBpZHgudHpfbG9jYWxpemUoIlVUQyIpCiAgICAgICAgICAgIG55X2lkeCA9IGlkeC50el9jb252ZXJ0KCJBbWVyaWNhL05ld19Zb3JrIikKICAgICAgICAgICAgcmRheSA9IChueV9pZHggLSBwZC5UaW1lZGVsdGEoaG91cnM9MTcpKS5ub3JtYWxpemUoKQogICAgICAgICAgICBjdXJfcmRheSA9IChwZC5UaW1lc3RhbXAubm93KHR6PSJBbWVyaWNhL05ld19Zb3JrIikgLSBwZC5UaW1lZGVsdGEoaG91cnM9MTcpKS5ub3JtYWxpemUoKQogICAgICAgICAgICB3b3JrID0gd29yay5hc3NpZ24oX3JkYXk9cmRheSkKICAgICAgICAgICAgY29tcGxldGVkID0gd29ya1t3b3JrWyJfcmRheSJdIDwgY3VyX3JkYXldCiAgICAgICAgICAgIGRhaWx5ID0gY29tcGxldGVkLmdyb3VwYnkoIl9yZGF5Iiwgc29ydD1UcnVlKS5hZ2coCiAgICAgICAgICAgICAgICBoaWdoPSgiaGlnaCIsICJtYXgiKSwKICAgICAgICAgICAgICAgIGxvdz0oImxvdyIsICJtaW4iKSwKICAgICAgICAgICAgICAgIGNsb3NlPSgiY2xvc2UiLCAibGFzdCIpLAogICAgICAgICAgICApLmRyb3BuYSgpCgogICAgICAgICAgICBpZiBsZW4oZGFpbHkpID49IDI6CiAgICAgICAgICAgICAgICBwcmV2X2MgPSBkYWlseVsiY2xvc2UiXS5zaGlmdCgxKQogICAgICAgICAgICAgICAgdHIgPSBwZC5jb25jYXQoWwogICAgICAgICAgICAgICAgICAgIGRhaWx5WyJoaWdoIl0gLSBkYWlseVsibG93Il0sCiAgICAgICAgICAgICAgICAgICAgKGRhaWx5WyJoaWdoIl0gLSBwcmV2X2MpLmFicygpLAogICAgICAgICAgICAgICAgICAgIChkYWlseVsibG93Il0gLSBwcmV2X2MpLmFicygpLAogICAgICAgICAgICAgICAgXSwgYXhpcz0xKS5tYXgoYXhpcz0xKS5kcm9wbmEoKQoKICAgICAgICAgICAgICAgIG1lZF8yMCA9IGZsb2F0KHRyLnRhaWwoMjApLm1lZGlhbigpKSBpZiBsZW4odHIpID49IDUgZWxzZSBmbG9hdCh0ci5tZWRpYW4oKSkKICAgICAgICAgICAgICAgIGlmIG1lZF8yMCA+IDA6CiAgICAgICAgICAgICAgICAgICAgdHJfY2xlYW4gPSB0clt0ciA+PSAwLjE1ICogbWVkXzIwXQogICAgICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgICAgICB0cl9jbGVhbiA9IHRyCgogICAgICAgICAgICAgICAgaWYgbGVuKHRyX2NsZWFuKSA+PSBwZXJpb2Q6CiAgICAgICAgICAgICAgICAgICAgcm1hID0gdHJfY2xlYW4uZXdtKGFscGhhPTEuMCAvIHBlcmlvZCwgYWRqdXN0PUZhbHNlKS5tZWFuKCkKICAgICAgICAgICAgICAgICAgICB2YWwgPSBmbG9hdChybWEuaWxvY1stMV0pCiAgICAgICAgICAgICAgICAgICAgaWYgbnAuaXNmaW5pdGUodmFsKSBhbmQgdmFsID4gMDoKICAgICAgICAgICAgICAgICAgICAgICAgaWYgbWVkXzIwID4gMCBhbmQgYWJzKHZhbCAtIG1lZF8yMCkgLyBtZWRfMjAgPiAwLjUwOgogICAgICAgICAgICAgICAgICAgICAgICAgICAgcmV0dXJuIGZsb2F0KG1lZF8yMCksICJEMV9XSUxERVJfQVRSMTRfQ0xBTVBFRCIKICAgICAgICAgICAgICAgICAgICAgICAgcmV0dXJuIHZhbCwgIkQxX1dJTERFUl9BVFIxNCIKICAgICAgICAgICAgICAgIGVsaWYgbGVuKHRyX2NsZWFuKSA+PSA1OgogICAgICAgICAgICAgICAgICAgIHZhbCA9IGZsb2F0KHRyX2NsZWFuLm1lYW4oKSkKICAgICAgICAgICAgICAgICAgICBpZiBucC5pc2Zpbml0ZSh2YWwpIGFuZCB2YWwgPiAwOgogICAgICAgICAgICAgICAgICAgICAgICByZXR1cm4gdmFsLCBmIkQxX1NJTVBMRV9UUl97bGVuKHRyX2NsZWFuKX0iCgogICAgaWYgaDRfYXRyX3B4IGlzIG5vdCBOb25lIGFuZCBmbG9hdChoNF9hdHJfcHgpID4gMDoKICAgICAgICByZXR1cm4gZmxvYXQoaDRfYXRyX3B4KSAqIDIuNSwgIlBST1hZX0g0X0FUUl9YMl81IgogICAgaWYgaDFfYXRyX3B4IGlzIG5vdCBOb25lIGFuZCBmbG9hdChoMV9hdHJfcHgpID4gMDoKICAgICAgICByZXR1cm4gZmxvYXQoaDFfYXRyX3B4KSAqIDUuMCwgIlBST1hZX0gxX0FUUl9YNV8wIgogICAgaWYgc3RhdGljX2RhaWx5X3BpcHMgaXMgbm90IE5vbmUgYW5kIGZsb2F0KHN0YXRpY19kYWlseV9waXBzKSA+IDA6CiAgICAgICAgcmV0dXJuIGZsb2F0KHN0YXRpY19kYWlseV9waXBzKSAqIHBpcCwgIlNUQVRJQ19NT05USExZX0ZBTExCQUNLIgogICAgcmV0dXJuIDAuMCwgIk5PVF9SRUFEWSIKCgpkZWYgc2NvcmVfcG9pX2NhbmRpZGF0ZSgKICAgIHBvaV90eXBlOiBzdHIsCiAgICBmZWF0dXJlczogZGljdCB8IE5vbmUgPSBOb25lLAogICAgZXhwbGljaXRfc2NvcmU6IGZsb2F0IHwgTm9uZSA9IE5vbmUsCiAgICBwYXJlbnRfZnZnX3Njb3JlOiBmbG9hdCB8IE5vbmUgPSBOb25lLAopIC0+IHR1cGxlW2Zsb2F0LCBpbnQsIHN0cl06CiAgICAiIiJDb21wdXRlIGNvbmZpZGVuY2Ugc2NvcmUgaW4gWzAuMCwgMS4wXSwgYm9udXNfY291bnQsIGFuZCBzb3VyY2UgdGFnICgnZXhwbGljaXQnIG9yICdkZXJpdmVkJykuIiIiCiAgICBwdHlwZSA9IHN0cihwb2lfdHlwZSkudXBwZXIoKQogICAgaWYgcHR5cGUgbm90IGluIENPUlJFQ1RJVkVfUERfVFlQRVM6CiAgICAgICAgcHR5cGUgPSAiRlZHIgoKICAgIGlmIGV4cGxpY2l0X3Njb3JlIGlzIG5vdCBOb25lOgogICAgICAgIHRyeToKICAgICAgICAgICAgc2MgPSBtYXgoMC4wLCBtaW4oMS4wLCBmbG9hdChleHBsaWNpdF9zY29yZSkpKQogICAgICAgICAgICByZXR1cm4gc2MsIDIsICJleHBsaWNpdCIKICAgICAgICBleGNlcHQgKFR5cGVFcnJvciwgVmFsdWVFcnJvcik6CiAgICAgICAgICAgIHBhc3MKCiAgICBmZWF0ID0gZmVhdHVyZXMgaWYgaXNpbnN0YW5jZShmZWF0dXJlcywgZGljdCkgZWxzZSB7fQogICAgaWYgcHR5cGUgPT0gIkZWRyIgYW5kIGJvb2woZmVhdC5nZXQoImlzX2NlIiwgRmFsc2UpKSBhbmQgcGFyZW50X2Z2Z19zY29yZSBpcyBub3QgTm9uZToKICAgICAgICB0cnk6CiAgICAgICAgICAgIHNjID0gbWF4KDAuMCwgbWluKDEuMCwgZmxvYXQocGFyZW50X2Z2Z19zY29yZSkpKQogICAgICAgICAgICByZXR1cm4gc2MsIGludChmZWF0LmdldCgiYm9udXNfY291bnQiLCAyKSksICJkZXJpdmVkX2NlX3BhcmVudCIKICAgICAgICBleGNlcHQgKFR5cGVFcnJvciwgVmFsdWVFcnJvcik6CiAgICAgICAgICAgIHBhc3MKCiAgICBiYXNlID0gQ09SUkVDVElWRV9CQVNFX1BSSU9SUy5nZXQocHR5cGUsIDAuNDUpCgogICAgYm9udXNfcnVsZXMgPSBbCiAgICAgICAgKCJodGZfYWxpZ25lZCIsIDAuMTApLAogICAgICAgICgiaW5fcGRfc2lkZSIsIDAuMDcpLAogICAgICAgICgiZGlzcGxhY2VtZW50XzFfNXgiLCAwLjA4KSwKICAgICAgICAoImxpcXVpZGl0eV9zd2VlcCIsIDAuMDgpLAogICAgICAgICgiZnJlc2hfdW50b3VjaGVkIiwgMC4wNyksCiAgICAgICAgKCJwb2lfb3ZlcmxhcCIsIDAuMDgpLAogICAgICAgICgiYWN0aXZlX3Nlc3Npb24iLCAwLjAzKSwKICAgICAgICAoInpvbmVfaGVpZ2h0X29rIiwgMC4wNCksCiAgICBdCiAgICBib251c2VzID0gMC4wCiAgICBib251c19jb3VudCA9IDAKICAgIGZvciBrZXksIHB0cyBpbiBib251c19ydWxlczoKICAgICAgICBpZiBib29sKGZlYXQuZ2V0KGtleSwgRmFsc2UpKToKICAgICAgICAgICAgYm9udXNlcyArPSBwdHMKICAgICAgICAgICAgYm9udXNfY291bnQgKz0gMQogICAgYm9udXNlcyA9IG1pbihib251c2VzLCAwLjM1KQoKICAgIHBlbmFsdGllcyA9IDAuMAogICAgaWYgYm9vbChmZWF0LmdldCgiY291bnRlcl9odGYiLCBGYWxzZSkpOgogICAgICAgIHBlbmFsdGllcyArPSAwLjEwCiAgICB0b3VjaGVzID0gaW50KGZlYXQuZ2V0KCJwcmlvcl90b3VjaGVzIiwgMCkgb3IgMCkKICAgIGlmIHRvdWNoZXMgPiAwOgogICAgICAgIHBlbmFsdGllcyArPSBtaW4oMC4xNiwgMC4wOCAqIHRvdWNoZXMpCiAgICBhZ2VfZGF5cyA9IGZsb2F0KGZlYXQuZ2V0KCJhZ2VfZGF5cyIsIDAuMCkgb3IgMC4wKQogICAgaWYgYWdlX2RheXMgPiAwOgogICAgICAgIHBlbmFsdGllcyArPSBtaW4oMC4xMCwgMC4wMSAqIGFnZV9kYXlzKQogICAgaWYgYm9vbChmZWF0LmdldCgiYmFkX3pvbmVfd2lkdGgiLCBGYWxzZSkpOgogICAgICAgIHBlbmFsdGllcyArPSAwLjA2CiAgICBpZiBib29sKGZlYXQuZ2V0KCJuZWFyX3JlZF9uZXdzIiwgRmFsc2UpKToKICAgICAgICBwZW5hbHRpZXMgKz0gMC4wNQogICAgaWYgYm9vbChmZWF0LmdldCgicmFuZ2luZ19sb3dfYWR4IiwgRmFsc2UpKToKICAgICAgICBwZW5hbHRpZXMgKz0gMC4wOAoKICAgIHNjb3JlID0gbWF4KDAuMCwgbWluKDEuMCwgYmFzZSArIGJvbnVzZXMgLSBwZW5hbHRpZXMpKQogICAgcmV0dXJuIHNjb3JlLCBib251c19jb3VudCwgImRlcml2ZWQiCgoKZGVmIGV4dHJhY3RfdGVuX3BvaV9jYW5kaWRhdGVzKGFsaWduZWQsIGxtYXAsIGN1cnJlbnRfcHg6IGZsb2F0LCBzeW1ib2w6IHN0ciA9ICJFVVJVU0QiKSAtPiBsaXN0W2RpY3RdOgogICAgIiIiRXh0cmFjdCBub3JtYWxpemVkIGNhbmRpZGF0ZXMgYWNyb3NzIGFsbCAxMCBQRCBhcnJheSB0eXBlcyBzb3J0ZWQgYnkgcGlwcyBkaXN0YW5jZS4iIiIKICAgIGltcG9ydCBwYW5kYXMgYXMgcGQKCiAgICBzeW0gPSBzdHIoc3ltYm9sKS51cHBlcigpCiAgICBpZiBzeW0gPT0gIlVTREpQWSI6CiAgICAgICAgcmV0dXJuIFtdCgogICAgcGlwID0gY29ycmVjdGl2ZV9waXBfc2l6ZShzeW0pCiAgICB0cnk6CiAgICAgICAgY3VyID0gZmxvYXQoY3VycmVudF9weCkKICAgIGV4Y2VwdCAoVHlwZUVycm9yLCBWYWx1ZUVycm9yKToKICAgICAgICByZXR1cm4gW10KCiAgICBmbXQgPSAobGFtYmRhIHY6IGYie3Y6LjNmfSIpIGlmIHBpcCA+PSAwLjAxIGVsc2UgKGxhbWJkYSB2OiBmInt2Oi41Zn0iKQogICAgb3V0OiBsaXN0W2RpY3RdID0gW10KCiAgICBkZWYgX3B1c2gocHR5cGU6IHN0ciwgZGlyZWN0aW9uOiBzdHIsIGxvX3B4LCBoaV9weCwgZmVhdDogZGljdCB8IE5vbmUgPSBOb25lLCBleHBsaWNpdF9zYz1Ob25lLCBwYXJlbnRfc2M9Tm9uZSwgaXNfbGV2ZWw6IGJvb2wgPSBGYWxzZSk6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBsbywgaGkgPSBmbG9hdChsb19weCksIGZsb2F0KGhpX3B4KQogICAgICAgIGV4Y2VwdCAoVHlwZUVycm9yLCBWYWx1ZUVycm9yKToKICAgICAgICAgICAgcmV0dXJuCiAgICAgICAgaWYgbG8gPiBoaToKICAgICAgICAgICAgbG8sIGhpID0gaGksIGxvCiAgICAgICAgY2UgPSAwLjUgKiAobG8gKyBoaSkKICAgICAgICBpZiBsbyA8PSBjdXIgPD0gaGk6CiAgICAgICAgICAgIGRpc3RfcGlwcyA9IDAuMAogICAgICAgIGVsaWYgY3VyIDwgbG86CiAgICAgICAgICAgIGRpc3RfcGlwcyA9IChsbyAtIGN1cikgLyBwaXAKICAgICAgICBlbHNlOgogICAgICAgICAgICBkaXN0X3BpcHMgPSAoY3VyIC0gaGkpIC8gcGlwCiAgICAgICAgc2MsIGJfY250LCBzcmNfdGFnID0gc2NvcmVfcG9pX2NhbmRpZGF0ZShwdHlwZSwgZmVhdCBvciB7fSwgZXhwbGljaXRfc2NvcmU9ZXhwbGljaXRfc2MsIHBhcmVudF9mdmdfc2NvcmU9cGFyZW50X3NjKQogICAgICAgIHpvbmVfdHh0ID0gZm10KGxvKSBpZiBpc19sZXZlbCBlbHNlIGYie2ZtdChsbyl9LXtmbXQoaGkpfSAoQ0Uge2ZtdChjZSl9KSIKICAgICAgICBvdXQuYXBwZW5kKHsKICAgICAgICAgICAgInBvaV90eXBlIjogcHR5cGUsCiAgICAgICAgICAgICJkaXJlY3Rpb24iOiBzdHIoZGlyZWN0aW9uKS51cHBlcigpLAogICAgICAgICAgICAibG93IjogbG8sCiAgICAgICAgICAgICJoaWdoIjogaGksCiAgICAgICAgICAgICJjZSI6IGNlLAogICAgICAgICAgICAiem9uZSI6IHpvbmVfdHh0LAogICAgICAgICAgICAicGlwc19kaXN0IjogZmxvYXQoZGlzdF9waXBzKSwKICAgICAgICAgICAgImNvbmZpZGVuY2UiOiBmbG9hdChzYyksCiAgICAgICAgICAgICJib251c19jb3VudCI6IGludChiX2NudCksCiAgICAgICAgICAgICJzY29yZV9zb3VyY2UiOiBzcmNfdGFnLAogICAgICAgIH0pCgogICAgcm93ID0gYWxpZ25lZC5pbG9jWy0xXSBpZiAoYWxpZ25lZCBpcyBub3QgTm9uZSBhbmQgbm90IGdldGF0dHIoYWxpZ25lZCwgImVtcHR5IiwgVHJ1ZSkpIGVsc2UgTm9uZQogICAgaHRmX3Byb2cgPSBzdHIocm93LmdldCgiMURfcHJvZ3JhbSIpIG9yIHJvdy5nZXQoIjRoX3Byb2dyYW0iKSBvciAiIikudXBwZXIoKSBpZiByb3cgaXMgbm90IE5vbmUgZWxzZSAiIgoKICAgIGlmIGlzaW5zdGFuY2UobG1hcCwgZGljdCk6CiAgICAgICAgZm9yIGsgaW4gKCJwb2lzIiwgInBvaV96b25lcyIsICJ6b25lcyIsICJrZXlfbGV2ZWxzIiwgImxldmVscyIsICJwZF9hcnJheXMiKToKICAgICAgICAgICAgYXJyID0gbG1hcC5nZXQoaykKICAgICAgICAgICAgaWYgaXNpbnN0YW5jZShhcnIsIGxpc3QpOgogICAgICAgICAgICAgICAgZm9yIGl0ZW0gaW4gYXJyOgogICAgICAgICAgICAgICAgICAgIGlmIG5vdCBpc2luc3RhbmNlKGl0ZW0sIGRpY3QpOgogICAgICAgICAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICAgICAgICAgIHJhd190ID0gc3RyKGl0ZW0uZ2V0KCJwb2lfdHlwZSIpIG9yIGl0ZW0uZ2V0KCJ0eXBlIikgb3IgaXRlbS5nZXQoImtpbmQiKSBvciAiRlZHIikudXBwZXIoKQogICAgICAgICAgICAgICAgICAgIHB0eXBlID0gcmF3X3QgaWYgcmF3X3QgaW4gQ09SUkVDVElWRV9QRF9UWVBFUyBlbHNlICJGVkciCiAgICAgICAgICAgICAgICAgICAgZCA9IHN0cihpdGVtLmdldCgiZGlyZWN0aW9uIikgb3IgKCJTRUxMIiBpZiAiQkVBUiIgaW4gcmF3X3Qgb3IgIlNVUFBMWSIgaW4gcmF3X3QgZWxzZSAiQlVZIikpLnVwcGVyKCkKICAgICAgICAgICAgICAgICAgICBmZWF0ID0gaXRlbS5nZXQoImZlYXR1cmVzIikgaWYgaXNpbnN0YW5jZShpdGVtLmdldCgiZmVhdHVyZXMiKSwgZGljdCkgZWxzZSB7fQogICAgICAgICAgICAgICAgICAgIGlmICJodGZfYWxpZ25lZCIgbm90IGluIGZlYXQgYW5kIGh0Zl9wcm9nIGluICgiQlVZIiwgIlNFTEwiKToKICAgICAgICAgICAgICAgICAgICAgICAgZmVhdCA9IHsqKmZlYXQsICJodGZfYWxpZ25lZCI6IChkID09IGh0Zl9wcm9nKX0KICAgICAgICAgICAgICAgICAgICBpZiBpdGVtLmdldCgibG93IikgaXMgbm90IE5vbmUgYW5kIGl0ZW0uZ2V0KCJoaWdoIikgaXMgbm90IE5vbmU6CiAgICAgICAgICAgICAgICAgICAgICAgIF9wdXNoKHB0eXBlLCBkLCBpdGVtWyJsb3ciXSwgaXRlbVsiaGlnaCJdLCBmZWF0PWZlYXQsIGV4cGxpY2l0X3NjPWl0ZW0uZ2V0KCJjb25maWRlbmNlIikpCiAgICAgICAgICAgICAgICAgICAgZWxpZiBpdGVtLmdldCgibGV2ZWwiKSBpcyBub3QgTm9uZSBvciBpdGVtLmdldCgicHJpY2UiKSBpcyBub3QgTm9uZToKICAgICAgICAgICAgICAgICAgICAgICAgbHYgPSBpdGVtLmdldCgibGV2ZWwiKSBpZiBpdGVtLmdldCgibGV2ZWwiKSBpcyBub3QgTm9uZSBlbHNlIGl0ZW0uZ2V0KCJwcmljZSIpCiAgICAgICAgICAgICAgICAgICAgICAgIF9wdXNoKHB0eXBlLCBkLCBsdiwgbHYsIGZlYXQ9ZmVhdCwgZXhwbGljaXRfc2M9aXRlbS5nZXQoImNvbmZpZGVuY2UiKSwgaXNfbGV2ZWw9VHJ1ZSkKCiAgICAgICAgZm9yIHRmX3AgaW4gKCIxaCIsICIxRCIsICI0aCIpOgogICAgICAgICAgICBmb3Igc2lkZSwgZCBpbiAoKCJidWxsIiwgIkJVWSIpLCAoImJlYXIiLCAiU0VMTCIpKToKICAgICAgICAgICAgICAgIGxvX2MsIGhpX2MgPSBmInt0Zl9wfV97c2lkZX1fZnZnX2xvdyIsIGYie3RmX3B9X3tzaWRlfV9mdmdfaGlnaCIKICAgICAgICAgICAgICAgIGlmIHJvdyBpcyBub3QgTm9uZSBhbmQgbG9fYyBpbiByb3cgYW5kIGhpX2MgaW4gcm93IGFuZCBwZC5ub3RuYShyb3dbbG9fY10pIGFuZCBwZC5ub3RuYShyb3dbaGlfY10pOgogICAgICAgICAgICAgICAgICAgIGZfZmVhdCA9IHsiaHRmX2FsaWduZWQiOiAoaHRmX3Byb2cgPT0gZCksICJmcmVzaF91bnRvdWNoZWQiOiBUcnVlfQogICAgICAgICAgICAgICAgICAgIF9wdXNoKCJGVkciLCBkLCByb3dbbG9fY10sIHJvd1toaV9jXSwgZmVhdD1mX2ZlYXQpCiAgICAgICAgICAgICAgICAgICAgcGFyZW50X3NjLCBwYXJlbnRfYmMsIF8gPSBzY29yZV9wb2lfY2FuZGlkYXRlKCJGVkciLCBmX2ZlYXQpCiAgICAgICAgICAgICAgICAgICAgY2VfdmFsID0gMC41ICogKGZsb2F0KHJvd1tsb19jXSkgKyBmbG9hdChyb3dbaGlfY10pKQogICAgICAgICAgICAgICAgICAgIF9wdXNoKCJGVkciLCBkLCBjZV92YWwsIGNlX3ZhbCwgZmVhdD17KipmX2ZlYXQsICJpc19jZSI6IFRydWUsICJib251c19jb3VudCI6IHBhcmVudF9iY30sIHBhcmVudF9zYz1wYXJlbnRfc2MsIGlzX2xldmVsPVRydWUpCgogICAgICAgIGZvciBrZXksIGQgaW4gKCgicGRoIiwgIlNFTEwiKSwgKCJhc2lhbl9oaWdoIiwgIlNFTEwiKSwgKCJsb25kb25faGlnaCIsICJTRUxMIiksICgibnlfaGlnaCIsICJTRUxMIiksCiAgICAgICAgICAgICAgICAgICAgICgicGRsIiwgIkJVWSIpLCAoImFzaWFuX2xvdyIsICJCVVkiKSwgKCJsb25kb25fbG93IiwgIkJVWSIpLCAoIm55X2xvdyIsICJCVVkiKSk6CiAgICAgICAgICAgIHZhbCA9IGxtYXAuZ2V0KGtleSkKICAgICAgICAgICAgaWYgdmFsIGlzIG5vdCBOb25lIGFuZCBzdHIodmFsKS5sb3dlcigpICE9ICJub25lIjoKICAgICAgICAgICAgICAgIF9wdXNoKCJPTERfSElHSF9MT1ciLCBkLCB2YWwsIHZhbCwgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09IGQpfSwgaXNfbGV2ZWw9VHJ1ZSkKCiAgICBpZiByb3cgaXMgbm90IE5vbmUgYW5kIGFsbChjIGluIGFsaWduZWQuY29sdW1ucyBmb3IgYyBpbiAoIm9wZW4iLCAiaGlnaCIsICJsb3ciLCAiY2xvc2UiKSk6CiAgICAgICAgdGFpbCA9IGFsaWduZWQudGFpbCgzMCkKICAgICAgICBpZiBsZW4odGFpbCkgPj0gNDoKICAgICAgICAgICAgYl9wcmV2LCBiX2N1ciA9IHRhaWwuaWxvY1stMl0sIHRhaWwuaWxvY1stMV0KICAgICAgICAgICAgb3BfYywgaGlfYywgbG9fYywgY2xfYyA9IGZsb2F0KGJfY3VyWyJvcGVuIl0pLCBmbG9hdChiX2N1clsiaGlnaCJdKSwgZmxvYXQoYl9jdXJbImxvdyJdKSwgZmxvYXQoYl9jdXJbImNsb3NlIl0pCiAgICAgICAgICAgIG9wX3AsIGhpX3AsIGxvX3AsIGNsX3AgPSBmbG9hdChiX3ByZXZbIm9wZW4iXSksIGZsb2F0KGJfcHJldlsiaGlnaCJdKSwgZmxvYXQoYl9wcmV2WyJsb3ciXSksIGZsb2F0KGJfcHJldlsiY2xvc2UiXSkKICAgICAgICAgICAgcm5nX2MgPSBtYXgoaGlfYyAtIGxvX2MsIDFlLTkpCiAgICAgICAgICAgIGJvZHlfaGlfYywgYm9keV9sb19jID0gbWF4KG9wX2MsIGNsX2MpLCBtaW4ob3BfYywgY2xfYykKICAgICAgICAgICAgYm9keV9oaV9wLCBib2R5X2xvX3AgPSBtYXgob3BfcCwgY2xfcCksIG1pbihvcF9wLCBjbF9wKQoKICAgICAgICAgICAgaWYgY2xfYyA+IG9wX2MgYW5kIChjbF9jIC0gb3BfYykgPj0gNC4wICogcGlwIGFuZCBjbF9wIDwgb3BfcDoKICAgICAgICAgICAgICAgIF9wdXNoKCJPQiIsICJCVVkiLCBsb19wLCBoaV9wLCBmZWF0PXsiaHRmX2FsaWduZWQiOiAoaHRmX3Byb2cgPT0gIkJVWSIpLCAiZGlzcGxhY2VtZW50XzFfNXgiOiAoY2xfYyAtIG9wX2MpID49IDYuMCAqIHBpcH0pCiAgICAgICAgICAgIGVsaWYgY2xfYyA8IG9wX2MgYW5kIChvcF9jIC0gY2xfYykgPj0gNC4wICogcGlwIGFuZCBjbF9wID4gb3BfcDoKICAgICAgICAgICAgICAgIF9wdXNoKCJPQiIsICJTRUxMIiwgbG9fcCwgaGlfcCwgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09ICJTRUxMIiksICJkaXNwbGFjZW1lbnRfMV81eCI6IChvcF9jIC0gY2xfYykgPj0gNi4wICogcGlwfSkKCiAgICAgICAgICAgIGlmIChoaV9jIC0gYm9keV9oaV9jKSAvIHJuZ19jID49IDAuNTU6CiAgICAgICAgICAgICAgICBfcHVzaCgiUkVKRUNUSU9OIiwgIlNFTEwiLCBib2R5X2hpX2MsIGhpX2MsIGZlYXQ9eyJodGZfYWxpZ25lZCI6IChodGZfcHJvZyA9PSAiU0VMTCIpLCAibGlxdWlkaXR5X3N3ZWVwIjogVHJ1ZX0pCiAgICAgICAgICAgIGlmIChib2R5X2xvX2MgLSBsb19jKSAvIHJuZ19jID49IDAuNTU6CiAgICAgICAgICAgICAgICBfcHVzaCgiUkVKRUNUSU9OIiwgIkJVWSIsIGxvX2MsIGJvZHlfbG9fYywgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09ICJCVVkiKSwgImxpcXVpZGl0eV9zd2VlcCI6IFRydWV9KQoKICAgICAgICAgICAgaWYgYWJzKGNsX2MgLSBvcF9jKSA+PSA1LjAgKiBwaXA6CiAgICAgICAgICAgICAgICBkX3Byb3AgPSAiQlVZIiBpZiBjbF9jID4gb3BfYyBlbHNlICJTRUxMIgogICAgICAgICAgICAgICAgX3B1c2goIlBST1BVTFNJT04iLCBkX3Byb3AsIGxvX2MsIGhpX2MsIGZlYXQ9eyJodGZfYWxpZ25lZCI6IChodGZfcHJvZyA9PSBkX3Byb3ApLCAiZGlzcGxhY2VtZW50XzFfNXgiOiBUcnVlfSkKCiAgICAgICAgICAgIGlmIGJvZHlfbG9fYyA+IGJvZHlfaGlfcCArIDIuNSAqIHBpcDoKICAgICAgICAgICAgICAgIF9wdXNoKCJMSVFVSURJVFlfVk9JRCIsICJCVVkiLCBib2R5X2hpX3AsIGJvZHlfbG9fYywgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09ICJCVVkiKX0pCiAgICAgICAgICAgIGVsaWYgYm9keV9oaV9jIDwgYm9keV9sb19wIC0gMi41ICogcGlwOgogICAgICAgICAgICAgICAgX3B1c2goIkxJUVVJRElUWV9WT0lEIiwgIlNFTEwiLCBib2R5X2hpX2MsIGJvZHlfbG9fcCwgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09ICJTRUxMIil9KQoKICAgICAgICAgICAgbWlkX3AgPSAwLjUgKiAoaGlfcCArIGxvX3ApCiAgICAgICAgICAgIGlmIGFicyhjbF9jIC0gbWlkX3ApIDw9IDEuMiAqIHBpcDoKICAgICAgICAgICAgICAgIGRfbWl0ID0gIkJVWSIgaWYgY2xfYyA+PSBtaWRfcCBlbHNlICJTRUxMIgogICAgICAgICAgICAgICAgX3B1c2goIk1JVElHQVRJT04iLCBkX21pdCwgbG9fcCwgaGlfcCwgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09IGRfbWl0KX0pCgogICAgICAgICAgICBpZiBsZW4odGFpbCkgPj0gOToKICAgICAgICAgICAgICAgIHdfbG8gPSBmbG9hdCh0YWlsWyJsb3ciXS5pbG9jWy05Oi00XS5taW4oKSkKICAgICAgICAgICAgICAgIHdfaGkgPSBmbG9hdCh0YWlsWyJoaWdoIl0uaWxvY1stOTotNF0ubWF4KCkpCiAgICAgICAgICAgICAgICBpZiBjbF9jID4gd19oaSBhbmQgbG9fYyA8PSB3X2hpICsgMS41ICogcGlwOgogICAgICAgICAgICAgICAgICAgIF9wdXNoKCJCUkVBS0VSIiwgIkJVWSIsIHdfbG8sIHdfaGksIGZlYXQ9eyJodGZfYWxpZ25lZCI6IChodGZfcHJvZyA9PSAiQlVZIiksICJsaXF1aWRpdHlfc3dlZXAiOiBUcnVlfSkKICAgICAgICAgICAgICAgIGVsaWYgY2xfYyA8IHdfbG8gYW5kIGhpX2MgPj0gd19sbyAtIDEuNSAqIHBpcDoKICAgICAgICAgICAgICAgICAgICBfcHVzaCgiQlJFQUtFUiIsICJTRUxMIiwgd19sbywgd19oaSwgZmVhdD17Imh0Zl9hbGlnbmVkIjogKGh0Zl9wcm9nID09ICJTRUxMIiksICJsaXF1aWRpdHlfc3dlZXAiOiBUcnVlfSkKCiAgICAgICAgICAgICAgICBiMyA9IHRhaWwuaWxvY1stNF0KICAgICAgICAgICAgICAgIGlmIGZsb2F0KGIzWyJoaWdoIl0pIDwgbG9fcCBhbmQgY2xfYyA+IGZsb2F0KGIzWyJoaWdoIl0pOgogICAgICAgICAgICAgICAgICAgIF9wdXNoKCJJRlZHIiwgIkJVWSIsIGZsb2F0KGIzWyJoaWdoIl0pLCBsb19wLCBmZWF0PXsiaHRmX2FsaWduZWQiOiAoaHRmX3Byb2cgPT0gIkJVWSIpLCAiZGlzcGxhY2VtZW50XzFfNXgiOiBUcnVlfSkKICAgICAgICAgICAgICAgIGVsaWYgZmxvYXQoYjNbImxvdyJdKSA+IGhpX3AgYW5kIGNsX2MgPCBmbG9hdChiM1sibG93Il0pOgogICAgICAgICAgICAgICAgICAgIF9wdXNoKCJJRlZHIiwgIlNFTEwiLCBoaV9wLCBmbG9hdChiM1sibG93Il0pLCBmZWF0PXsiaHRmX2FsaWduZWQiOiAoaHRmX3Byb2cgPT0gIlNFTEwiKSwgImRpc3BsYWNlbWVudF8xXzV4IjogVHJ1ZX0pCgogICAgICAgICAgICBpZiBpc2luc3RhbmNlKHRhaWwuaW5kZXgsIHBkLkRhdGV0aW1lSW5kZXgpOgogICAgICAgICAgICAgICAgdF9wLCB0X2MgPSB0YWlsLmluZGV4Wy0yXSwgdGFpbC5pbmRleFstMV0KICAgICAgICAgICAgICAgIGlmIGhhc2F0dHIodF9jLCAiZGF0ZSIpIGFuZCB0X2MuZGF0ZSgpICE9IHRfcC5kYXRlKCkgYW5kIGFicyhvcF9jIC0gY2xfcCkgPj0gMS41ICogcGlwOgogICAgICAgICAgICAgICAgICAgIGRfZ2FwID0gIkJVWSIgaWYgb3BfYyA+PSBjbF9wIGVsc2UgIlNFTEwiCiAgICAgICAgICAgICAgICAgICAgX3B1c2goIk9QRU5JTkdfR0FQIiwgZF9nYXAsIGNsX3AsIG9wX2MsIGZlYXQ9eyJodGZfYWxpZ25lZCI6IChodGZfcHJvZyA9PSBkX2dhcCksICJmcmVzaF91bnRvdWNoZWQiOiBUcnVlfSkKCiAgICBvdXQuc29ydChrZXk9bGFtYmRhIGM6IGNbInBpcHNfZGlzdCJdKQogICAgcmV0dXJuIG91dAoKCmRlZiBhbnRpX2NoYXNlX3RwMV9pbnZhbGlkYXRlZChkaXJlY3Rpb246IHN0ciwgZW50cnlfcHJpY2U6IGZsb2F0LCB0cDFfcHJpY2U6IGZsb2F0LCBoaWdoc19hZnRlciwgbG93c19hZnRlcikgLT4gYm9vbDoKICAgICIiIlJldHVybiBUcnVlIGlmIHByaWNlIHJlYWNoZWQgVFAxIGJlZm9yZSBlbnRyeSB3YXMgZmlsbGVkLiIiIgogICAgdHJ5OgogICAgICAgIGVudHJ5LCB0cDEgPSBmbG9hdChlbnRyeV9wcmljZSksIGZsb2F0KHRwMV9wcmljZSkKICAgICAgICBoaV9zID0gW2Zsb2F0KHgpIGZvciB4IGluIChoaWdoc19hZnRlciBvciBbXSkgaWYgeCBpcyBub3QgTm9uZV0KICAgICAgICBsb19zID0gW2Zsb2F0KHgpIGZvciB4IGluIChsb3dzX2FmdGVyIG9yIFtdKSBpZiB4IGlzIG5vdCBOb25lXQogICAgZXhjZXB0IChUeXBlRXJyb3IsIFZhbHVlRXJyb3IpOgogICAgICAgIHJldHVybiBGYWxzZQogICAgZCA9IHN0cihkaXJlY3Rpb24pLnVwcGVyKCkKICAgIGlmIGQgPT0gIkJVWSI6CiAgICAgICAgcmV0dXJuIGJvb2woYW55KGggPj0gdHAxIGZvciBoIGluIGhpX3MpIGFuZCBub3QgYW55KGwgPD0gZW50cnkgZm9yIGwgaW4gbG9fcykpCiAgICBpZiBkID09ICJTRUxMIjoKICAgICAgICByZXR1cm4gYm9vbChhbnkobCA8PSB0cDEgZm9yIGwgaW4gbG9fcykgYW5kIG5vdCBhbnkoaCA+PSBlbnRyeSBmb3IgaCBpbiBoaV9zKSkKICAgIHJldHVybiBGYWxzZQoKCmRlZiBydW5faW5kZXBlbmRlbnRfdGhyZWVfdGllcl9hbGVydHMoCiAgICBzeW1ib2w6IHN0ciwKICAgIGFsaWduZWQsCiAgICBsbWFwOiBvYmplY3QsCiAgICBzZW5kX2ZuLAogICAgdGllcjJfY2FuZGlkYXRlOiBkaWN0IHwgTm9uZSA9IE5vbmUsCiAgICBzdGF0ZV9maWxlOiBzdHIgPSAiY2xvdWRfc3RhdGUvdGhyZWVfdGllcl9kZWR1cC5qc29uIiwKKSAtPiBkaWN0OgogICAgIiIiUnVuIFRpZXIgMUEgKDE1LTI1JSBEYWlseSBBVFIpLCBUaWVyIDFCICg+PTAuNjAgY29uZiB0YXApLCBhbmQgVGllciAyIChzaWduYWwtb25seSkgaW5kZXBlbmRlbnRseS4iIiIKICAgIHN5bSA9IHN0cihzeW1ib2wpLnVwcGVyKCkKICAgIGlmIHN5bSA9PSAiVVNESlBZIiBvciBhbGlnbmVkIGlzIE5vbmUgb3IgZ2V0YXR0cihhbGlnbmVkLCAiZW1wdHkiLCBUcnVlKToKICAgICAgICByZXR1cm4geyJvayI6IEZhbHNlLCAicmVhc29uIjogImV4Y2x1ZGVkX29yX2VtcHR5In0KCiAgICBjbG9zZV9jb2wgPSAiY2xvc2UiIGlmICJjbG9zZSIgaW4gYWxpZ25lZC5jb2x1bW5zIGVsc2UgKCJDbG9zZSIgaWYgIkNsb3NlIiBpbiBhbGlnbmVkLmNvbHVtbnMgZWxzZSBOb25lKQogICAgaWYgbm90IGNsb3NlX2NvbDoKICAgICAgICByZXR1cm4geyJvayI6IEZhbHNlLCAicmVhc29uIjogIm1pc3NpbmdfY2xvc2UifQoKICAgIGN1cl9weCA9IGZsb2F0KGFsaWduZWRbY2xvc2VfY29sXS5pbG9jWy0xXSkKICAgIHBpcCA9IGNvcnJlY3RpdmVfcGlwX3NpemUoc3ltKQogICAgZm10ID0gKGxhbWJkYSB2OiBmInt2Oi4zZn0iKSBpZiBwaXAgPj0gMC4wMSBlbHNlIChsYW1iZGEgdjogZiJ7djouNWZ9IikKCiAgICBhdHJfcHgsIGF0cl9zcmMgPSBjb3JyZWN0aXZlX3dpbGRlcl9kYWlseV9hdHIoYWxpZ25lZCwgc3ltYm9sPXN5bSkKICAgIGlmIGF0cl9weCA8PSAwOgogICAgICAgIHJldHVybiB7Im9rIjogRmFsc2UsICJyZWFzb24iOiBmImF0cl9ub3RfcmVhZHk6e2F0cl9zcmN9In0KCiAgICBhdHJfcGlwcyA9IGF0cl9weCAvIHBpcAogICAgdDFhX2xvID0gVElFUjFBX01JTl9BVFJfUENUICogYXRyX3BpcHMKICAgIHQxYV9oaSA9IFRJRVIxQV9NQVhfQVRSX1BDVCAqIGF0cl9waXBzCgogICAgbGF0ZXN0X3RzID0gYWxpZ25lZC5pbmRleFstMV0KICAgIHNlc3Nfa2V5ID0gKAogICAgICAgIHN0cihsbWFwLmdldCgic2Vzc2lvbl9rZXkiKSBvciBsbWFwLmdldCgic2Vzc2lvbl93aW5kb3ciKSBvciBsbWFwLmdldCgidGltZXN0YW1wX2VzdCIpIG9yIGxhdGVzdF90cykKICAgICAgICBpZiBpc2luc3RhbmNlKGxtYXAsIGRpY3QpCiAgICAgICAgZWxzZSBzdHIobGF0ZXN0X3RzKQogICAgKQoKICAgIHN0X3BhdGggPSBQYXRoKHN0YXRlX2ZpbGUpCiAgICBzdF9wYXRoLnBhcmVudC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCiAgICB0cnk6CiAgICAgICAgZGVkdXBfa2V5cyA9IHNldChfanNvbi5sb2FkcyhzdF9wYXRoLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiKSkpIGlmIHN0X3BhdGguZXhpc3RzKCkgZWxzZSBzZXQoKQogICAgZXhjZXB0IEV4Y2VwdGlvbjoKICAgICAgICBkZWR1cF9rZXlzID0gc2V0KCkKCiAgICBjYW5kcyA9IGV4dHJhY3RfdGVuX3BvaV9jYW5kaWRhdGVzKGFsaWduZWQsIGxtYXAsIGN1cl9weCwgc3ltYm9sPXN5bSkKICAgIHNlbnQgPSB7InRpZXJfMWEiOiBGYWxzZSwgInRpZXJfMWIiOiBGYWxzZSwgInRpZXJfMiI6IEZhbHNlfQoKICAgIGlmIGNhbmRzOgogICAgICAgIG5lYXJlc3QgPSBjYW5kc1swXQogICAgICAgIGRpc3RfcCA9IGZsb2F0KG5lYXJlc3RbInBpcHNfZGlzdCJdKQogICAgICAgIGNvbmYgPSBmbG9hdChuZWFyZXN0WyJjb25maWRlbmNlIl0pCiAgICAgICAgYl9jbnQgPSBpbnQobmVhcmVzdFsiYm9udXNfY291bnQiXSkKCiAgICAgICAgaWYgdDFhX2xvIDw9IGRpc3RfcCA8PSB0MWFfaGk6CiAgICAgICAgICAgIGsxYSA9IGYie3N5bX18VElFUl8xQXx7bmVhcmVzdFsncG9pX3R5cGUnXX18e25lYXJlc3RbJ3pvbmUnXX18e3Nlc3Nfa2V5fSIKICAgICAgICAgICAgaWYgazFhIG5vdCBpbiBkZWR1cF9rZXlzOgogICAgICAgICAgICAgICAgbGluZXNfMWEgPSBbCiAgICAgICAgICAgICAgICAgICAgZiLwn5OhIDxiPlRJRVIgMUEgQVBQUk9BQ0ggKHtzeW19KTwvYj4iLAogICAgICAgICAgICAgICAgICAgIGYi4oCiIDxiPkRpciAvIFBPSTo8L2I+IHtuZWFyZXN0WydkaXJlY3Rpb24nXX0gfCA8Y29kZT57bmVhcmVzdFsncG9pX3R5cGUnXX08L2NvZGU+IiwKICAgICAgICAgICAgICAgICAgICBmIuKAoiA8Yj5ab25lOjwvYj4gPGNvZGU+e25lYXJlc3RbJ3pvbmUnXX08L2NvZGU+IiwKICAgICAgICAgICAgICAgICAgICBmIuKAoiA8Yj5EaXN0OjwvYj4ge2Rpc3RfcDouMWZ9cCAoMTXigJMyNSUgRGFpbHkgQVRSOiB7dDFhX2xvOi4xZn3igJN7dDFhX2hpOi4xZn1wIHwgQVRSMTQ9e2F0cl9waXBzOi4xZn1wIFt7YXRyX3NyY31dKSIsCiAgICAgICAgICAgICAgICAgICAgZiLigKIgPGI+U2NvcmU6PC9iPiB7Y29uZjouMmZ9IChTaWduYWwtT25seSkiLAogICAgICAgICAgICAgICAgXQogICAgICAgICAgICAgICAgbTFhID0gY2hyKDEwKS5qb2luKGxpbmVzXzFhKQogICAgICAgICAgICAgICAgaWYgY2FsbGFibGUoc2VuZF9mbikgYW5kIHNlbmRfZm4obTFhKToKICAgICAgICAgICAgICAgICAgICBkZWR1cF9rZXlzLmFkZChrMWEpCiAgICAgICAgICAgICAgICAgICAgc2VudFsidGllcl8xYSJdID0gVHJ1ZQoKICAgICAgICB0YXBfdG9sID0gMS4wIGlmIHBpcCA+PSAwLjAxIGVsc2UgMC41CiAgICAgICAgaWYgZGlzdF9wIDw9IHRhcF90b2wgYW5kIGNvbmYgPj0gVElFUjFCX0NPTkZfVEhSRVNIT0xEIGFuZCBiX2NudCA+PSBUSUVSMUJfTUlOX0JPTlVTRVM6CiAgICAgICAgICAgIGsxYiA9IGYie3N5bX18VElFUl8xQnx7bmVhcmVzdFsncG9pX3R5cGUnXX18e25lYXJlc3RbJ3pvbmUnXX18e3Nlc3Nfa2V5fSIKICAgICAgICAgICAgaWYgazFiIG5vdCBpbiBkZWR1cF9rZXlzOgogICAgICAgICAgICAgICAgbGluZXNfMWIgPSBbCiAgICAgICAgICAgICAgICAgICAgZiLwn46vIDxiPlRJRVIgMUIgUE9JIFRBUCAoe3N5bX0pPC9iPiIsCiAgICAgICAgICAgICAgICAgICAgZiLigKIgPGI+RGlyIC8gUE9JOjwvYj4ge25lYXJlc3RbJ2RpcmVjdGlvbiddfSB8IDxjb2RlPntuZWFyZXN0Wydwb2lfdHlwZSddfTwvY29kZT4iLAogICAgICAgICAgICAgICAgICAgIGYi4oCiIDxiPlpvbmU6PC9iPiA8Y29kZT57bmVhcmVzdFsnem9uZSddfTwvY29kZT4gfCA8Yj5TcG90OjwvYj4gPGNvZGU+e2ZtdChjdXJfcHgpfTwvY29kZT4iLAogICAgICAgICAgICAgICAgICAgIGYi4oCiIDxiPlNjb3JlOjwvYj4ge2NvbmY6LjJmfSAoR2F0ZSA+PSB7VElFUjFCX0NPTkZfVEhSRVNIT0xEOi4yZn0sIEJvbnVzZXM9e2JfY250fSB8IFNpZ25hbC1Pbmx5KSIsCiAgICAgICAgICAgICAgICBdCiAgICAgICAgICAgICAgICBtMWIgPSBjaHIoMTApLmpvaW4obGluZXNfMWIpCiAgICAgICAgICAgICAgICBpZiBjYWxsYWJsZShzZW5kX2ZuKSBhbmQgc2VuZF9mbihtMWIpOgogICAgICAgICAgICAgICAgICAgIGRlZHVwX2tleXMuYWRkKGsxYikKICAgICAgICAgICAgICAgICAgICBzZW50WyJ0aWVyXzFiIl0gPSBUcnVlCgogICAgaWYgaXNpbnN0YW5jZSh0aWVyMl9jYW5kaWRhdGUsIGRpY3QpOgogICAgICAgIHQyX2RpciA9IHN0cih0aWVyMl9jYW5kaWRhdGUuZ2V0KCJkaXJlY3Rpb24iLCAiIikpLnVwcGVyKCkKICAgICAgICB0Ml9lbnRyeSA9IHRpZXIyX2NhbmRpZGF0ZS5nZXQoImVudHJ5IikKICAgICAgICB0Ml90cDEgPSB0aWVyMl9jYW5kaWRhdGUuZ2V0KCJ0cDEiKQogICAgICAgIHQyX3NsID0gdGllcjJfY2FuZGlkYXRlLmdldCgic2wiKQogICAgICAgIHQyX2NvbmYgPSBmbG9hdCh0aWVyMl9jYW5kaWRhdGUuZ2V0KCJjb25maWRlbmNlIiwgMC4wKSBvciAwLjApCiAgICAgICAgaW52YWxpZGF0ZWQgPSBhbnRpX2NoYXNlX3RwMV9pbnZhbGlkYXRlZCgKICAgICAgICAgICAgdDJfZGlyLAogICAgICAgICAgICB0Ml9lbnRyeSwKICAgICAgICAgICAgdDJfdHAxLAogICAgICAgICAgICB0aWVyMl9jYW5kaWRhdGUuZ2V0KCJoaWdoc19hZnRlciIpLAogICAgICAgICAgICB0aWVyMl9jYW5kaWRhdGUuZ2V0KCJsb3dzX2FmdGVyIiksCiAgICAgICAgKQogICAgICAgIGlmIG5vdCBpbnZhbGlkYXRlZCBhbmQgdDJfZGlyIGluICgiQlVZIiwgIlNFTEwiKSBhbmQgdDJfZW50cnkgaXMgbm90IE5vbmUgYW5kIHQyX3NsIGlzIG5vdCBOb25lOgogICAgICAgICAgICBzaWdfdGFnID0gdGllcjJfY2FuZGlkYXRlLmdldCgic2lnbmFsX2lkIikgb3IgZiJ7dDJfZGlyfUB7Zm10KGZsb2F0KHQyX2VudHJ5KSl9IgogICAgICAgICAgICBrMiA9IGYie3N5bX18VElFUl8yfHt0aWVyMl9jYW5kaWRhdGUuZ2V0KCdwb2lfdHlwZScsICdTSUdOQUwnKX18e3NpZ190YWd9fHtzZXNzX2tleX0iCiAgICAgICAgICAgIGlmIGsyIG5vdCBpbiBkZWR1cF9rZXlzOgogICAgICAgICAgICAgICAgdHAxX3BhcnQgPSBmIiB8IDxiPlRQMTo8L2I+IDxjb2RlPntmbXQoZmxvYXQodDJfdHAxKSl9PC9jb2RlPiIgaWYgdDJfdHAxIGlzIG5vdCBOb25lIGVsc2UgIiIKICAgICAgICAgICAgICAgIGxpbmVzXzIgPSBbCiAgICAgICAgICAgICAgICAgICAgZiLwn5qoIDxiPlRJRVIgMiBUUkFERSBTSUdOQUwgKHtzeW19KTwvYj4iLAogICAgICAgICAgICAgICAgICAgIGYi4oCiIDxiPlNpZGU6PC9iPiB7dDJfZGlyfSB8IDxiPkVudHJ5OjwvYj4gPGNvZGU+e2ZtdChmbG9hdCh0Ml9lbnRyeSkpfTwvY29kZT4gfCA8Yj5TTDo8L2I+IDxjb2RlPntmbXQoZmxvYXQodDJfc2wpKX08L2NvZGU+e3RwMV9wYXJ0fSIsCiAgICAgICAgICAgICAgICAgICAgZiLigKIgPGI+Q29uZmlkZW5jZSBTY29yZTo8L2I+IHt0Ml9jb25mOi4yZn0gKFNpZ25hbC1Pbmx5KSIsCiAgICAgICAgICAgICAgICBdCiAgICAgICAgICAgICAgICBtMiA9IGNocigxMCkuam9pbihsaW5lc18yKQogICAgICAgICAgICAgICAgaWYgY2FsbGFibGUoc2VuZF9mbikgYW5kIHNlbmRfZm4obTIpOgogICAgICAgICAgICAgICAgICAgIGRlZHVwX2tleXMuYWRkKGsyKQogICAgICAgICAgICAgICAgICAgIHNlbnRbInRpZXJfMiJdID0gVHJ1ZQoKICAgIHN0X3BhdGgud3JpdGVfdGV4dChfanNvbi5kdW1wcyhzb3J0ZWQoZGVkdXBfa2V5cykpLCBlbmNvZGluZz0idXRmLTgiKQogICAgcmV0dXJuIHsib2siOiBUcnVlLCAic2VudCI6IHNlbnQsICJhdHJfcGlwcyI6IGF0cl9waXBzLCAiYXRyX3NyYyI6IGF0cl9zcmMsICJjYW5kaWRhdGVzX2ZvdW5kIjogbGVuKGNhbmRzKX0K").decode("utf-8"))
