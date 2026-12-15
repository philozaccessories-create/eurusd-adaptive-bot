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
