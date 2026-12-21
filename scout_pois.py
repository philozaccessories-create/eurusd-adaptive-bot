from __future__ import annotations

import json
import math
from pathlib import Path

from spread_harmonizer import (
    compute_harmonized_buffer_pips,
    record_feed_spread_observation,
)


ACTIVE_SCOUT_PAIRS = (
    "EURUSD",
    "GBPUSD",
    "AUDUSD",
    "NZDUSD",
    "USDCAD",
    "USDCHF",
    "EURGBP",
)


def _pip_size(symbol: str) -> float:
    sym = str(symbol).upper()
    if sym == "XAUUSD":
        return 0.10
    return 0.01 if sym.endswith("JPY") else 0.0001


def fetch_batched_yfinance_m1(symbols: tuple[str, ...] = ACTIVE_SCOUT_PAIRS) -> dict[str, dict]:
    """Fetch latest 1m close and recent bars for all scout pairs in a single batched call."""
    import pandas as pd
    import yfinance as yf

    pairs = [str(s).upper() for s in symbols if str(s).upper() != "USDJPY"]
    if not pairs:
        return {}

    tickers = [f"{p}=X" for p in pairs]
    try:
        raw = yf.download(
            tickers=tickers,
            period="1d",
            interval="1m",
            group_by="ticker",
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception as exc:
        print(f"[SCOUT WARN] yfinance batch download failed: {exc}")
        return {}

    if raw is None or getattr(raw, "empty", True):
        return {}

    out: dict[str, dict] = {}
    for pair in pairs:
        tkr = f"{pair}=X"
        sub = None
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            if tkr in lvl0:
                sub = raw[tkr]
            elif pair in lvl0:
                sub = raw[pair]
        else:
            sub = raw

        if sub is None or getattr(sub, "empty", True):
            continue
        sub = sub.rename(columns=str.lower)
        req = [c for c in ("open", "high", "low", "close") if c in sub.columns]
        if len(req) < 4:
            continue
        clean = sub[req].dropna().tail(30)
        if clean.empty:
            continue
        px = float(clean["close"].iloc[-1])
        if math.isfinite(px) and px > 0:
            out[pair] = {"price": px, "df": clean}

    return out


def load_cached_pois(cache_path: str = "cloud_state/active_pois.json") -> dict:
    p = Path(cache_path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def run_harmonized_scout_cycle(
    fetch_single_td_m1_fn,
    prepare_aligned_fn,
    build_lmap_fn,
    alert_three_tier_fn,
    send_telegram_fn,
    session_win: str | None = None,
    poi_cache_path: str = "cloud_state/active_pois.json",
    harmonizer_state_path: str = "cloud_state/spread_harmonizer.json",
) -> dict:
    """Scout via yfinance with harmonized spread buffer; confirm via Twelve Data only on match."""
    try:
        import entry_watch
        entry_watch.check(send_telegram_fn)
    except Exception as exc:
        print(f"[ENTRY WATCH WARN] {exc}")

    cached = load_cached_pois(poi_cache_path)
    if not cached:
        return {"ok": True, "matched_pairs": [], "td_credits_used": 0, "reason": "no_cached_pois"}

    yf_snapshots = fetch_batched_yfinance_m1(ACTIVE_SCOUT_PAIRS)
    if not yf_snapshots:
        return {"ok": True, "matched_pairs": [], "td_credits_used": 0, "reason": "no_yf_data"}

    matched: list[str] = []
    td_credits_used = 0

    for sym in ACTIVE_SCOUT_PAIRS:
        if sym == "USDJPY":
            continue
        snap = yf_snapshots.get(sym)
        if not snap:
            continue

        yf_px = float(snap["price"])
        yf_df = snap["df"]
        pip = _pip_size(sym)

        harm = compute_harmonized_buffer_pips(
            symbol=sym,
            session_win=session_win,
            recent_df=yf_df,
            state_path=harmonizer_state_path,
        )
        buf_pips = float(harm["buffer_pips"])
        bias_pips = float(harm["yf_minus_td_pips"])
        aligned_yf_px = yf_px - (bias_pips * pip)

        entry = cached.get(sym, {})
        poi_levels: list[float] = []
        if isinstance(entry, dict):
            for k in ("poi_levels", "levels", "prices"):
                vals = entry.get(k)
                if isinstance(vals, list):
                    for v in vals:
                        try:
                            fv = float(v)
                            if math.isfinite(fv) and fv > 0:
                                poi_levels.append(fv)
                        except (TypeError, ValueError):
                            pass
            for z in entry.get("zones", []) if isinstance(entry.get("zones"), list) else []:
                if isinstance(z, dict):
                    for zk in ("low", "high", "ce", "level", "price"):
                        if z.get(zk) is not None:
                            try:
                                fv = float(z[zk])
                                if math.isfinite(fv) and fv > 0:
                                    poi_levels.append(fv)
                            except (TypeError, ValueError):
                                pass

        if not poi_levels:
            continue

        near_poi = any((abs(aligned_yf_px - lv) / pip) <= buf_pips for lv in poi_levels)
        if not near_poi:
            continue

        matched.append(sym)
        # Wake Twelve Data for ONLY this matched pair (1 credit)
        td_df = fetch_single_td_m1_fn(sym)
        td_credits_used += 1
        if td_df is None or getattr(td_df, "empty", True):
            continue

        close_col = "close" if "close" in td_df.columns else ("Close" if "Close" in td_df.columns else None)
        if close_col:
            td_px = float(td_df[close_col].iloc[-1])
            record_feed_spread_observation(
                symbol=sym,
                yf_price=yf_px,
                td_price=td_px,
                state_path=harmonizer_state_path,
            )

        aligned = prepare_aligned_fn(sym, td_df)
        if aligned is None or getattr(aligned, "empty", True):
            continue
        lmap = build_lmap_fn(sym, aligned)
        alert_three_tier_fn(
            symbol=sym,
            aligned=aligned,
            lmap=lmap,
            send_fn=send_telegram_fn,
            tier2_candidate=None,
        )

    return {
        "ok": True,
        "matched_pairs": matched,
        "td_credits_used": td_credits_used,
    }
