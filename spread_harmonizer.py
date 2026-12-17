from __future__ import annotations

import json
import math
from pathlib import Path


DEFAULT_PAIR_SPREADS_PIPS: dict[str, float] = {
    "EURUSD": 0.6,
    "GBPUSD": 0.9,
    "AUDUSD": 0.9,
    "NZDUSD": 1.1,
    "USDCAD": 1.0,
    "USDCHF": 1.0,
    "EURGBP": 1.0,
}


def _pip_size(symbol: str, pair_specs: dict | None = None) -> float:
    sym = str(symbol).upper()
    if sym == "USDJPY":
        return 0.01
    if isinstance(pair_specs, dict) and isinstance(pair_specs.get(sym), dict):
        ps = pair_specs[sym].get("pip_size")
        if ps:
            return float(ps)
    if sym == "XAUUSD":
        return 0.10
    return 0.01 if sym.endswith("JPY") else 0.0001


def _session_spread_multiplier(session_win: str | None) -> float:
    s = str(session_win or "").upper()
    if "OFF" in s:
        return 1.65
    if "ASIA" in s:
        return 1.30
    if "LONDON" in s or "NY" in s or "NEW_YORK" in s:
        return 1.00
    return 1.15


def record_feed_spread_observation(
    symbol: str,
    yf_price: float,
    td_price: float,
    pair_specs: dict | None = None,
    state_path: str = "cloud_state/spread_harmonizer.json",
    max_samples: int = 60,
) -> dict:
    sym = str(symbol).upper()
    if sym == "USDJPY":
        return {"ok": False, "reason": "excluded_usdjpy"}
    try:
        yf_px = float(yf_price)
        td_px = float(td_price)
    except (TypeError, ValueError):
        return {"ok": False, "reason": "invalid_prices"}
    if not (math.isfinite(yf_px) and math.isfinite(td_px)) or td_px <= 0:
        return {"ok": False, "reason": "non_finite_price"}

    pip = _pip_size(sym, pair_specs)
    diff_pips = (yf_px - td_px) / pip

    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        data = {}

    hist = data.get(sym, [])
    if not isinstance(hist, list):
        hist = []
    hist.append(round(float(diff_pips), 4))
    hist = hist[-max_samples:]
    data[sym] = hist
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True, "symbol": sym, "diff_pips": round(float(diff_pips), 3), "samples": len(hist)}


def compute_harmonized_buffer_pips(
    symbol: str,
    session_win: str | None = None,
    recent_df=None,
    pair_specs: dict | None = None,
    state_path: str = "cloud_state/spread_harmonizer.json",
    min_buffer_pips: float = 0.8,
    max_buffer_pips: float = 6.0,
) -> dict:
    sym = str(symbol).upper()
    if sym == "USDJPY":
        return {"buffer_pips": 0.0, "yf_minus_td_pips": 0.0, "reason": "excluded_usdjpy"}

    pip = _pip_size(sym, pair_specs)
    base_spread = DEFAULT_PAIR_SPREADS_PIPS.get(sym, 1.0)
    if isinstance(pair_specs, dict) and isinstance(pair_specs.get(sym), dict):
        raw_sp = pair_specs[sym].get("default_spread_pips")
        if raw_sp is not None:
            try:
                base_spread = max(0.1, float(raw_sp))
            except (TypeError, ValueError):
                pass

    sess_mult = _session_spread_multiplier(session_win)
    effective_spread = base_spread * sess_mult

    bias_pips = 0.0
    dispersion_pips = 0.0
    samples = 0
    path = Path(state_path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            vals = [float(x) for x in data.get(sym, []) if isinstance(x, (int, float)) and math.isfinite(float(x))]
            samples = len(vals)
            if vals:
                sorted_v = sorted(vals)
                mid = len(sorted_v) // 2
                bias_pips = (
                    sorted_v[mid]
                    if len(sorted_v) % 2 == 1
                    else 0.5 * (sorted_v[mid - 1] + sorted_v[mid])
                )
                abs_devs = sorted(abs(v - bias_pips) for v in sorted_v)
                d_mid = len(abs_devs) // 2
                mad = (
                    abs_devs[d_mid]
                    if len(abs_devs) % 2 == 1
                    else 0.5 * (abs_devs[d_mid - 1] + abs_devs[d_mid])
                )
                dispersion_pips = 1.5 * mad
        except Exception:
            pass

    micro_pips = 0.0
    if recent_df is not None and not getattr(recent_df, "empty", True):
        if all(c in recent_df.columns for c in ("high", "low")):
            tail = recent_df.tail(15)
            ranges = ((tail["high"] - tail["low"]) / pip).dropna()
            if not ranges.empty:
                q25 = float(ranges.quantile(0.25))
                micro_pips = min(2.0, 0.35 * max(0.0, q25))

    raw_buf = (1.5 * effective_spread) + abs(bias_pips) + dispersion_pips + micro_pips
    buf_pips = max(min_buffer_pips, min(max_buffer_pips, raw_buf))

    return {
        "buffer_pips": round(float(buf_pips), 2),
        "yf_minus_td_pips": round(float(bias_pips), 2),
        "effective_spread_pips": round(float(effective_spread), 2),
        "samples": samples,
    }
