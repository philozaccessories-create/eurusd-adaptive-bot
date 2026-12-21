#!/usr/bin/env python3
"""
backtest_adaptive.py (v2.2 — Cloud & Local 5-Gate Stress-Test Harness with Live Guardrail Parity)
1. Loads MT5 local Parquet/CSV if available, or pulls 5,000 M1 bars via Twelve Data API
2. Runs 70/30 In-Sample vs. Untouched Out-of-Sample (OOS) Walk-Forward Validation
3. Enforces live 45-min post-SL cooldown, 2-session loss cap, and 3-daily loss cap
4. Applies realistic spread + worst-case intra-bar SL-before-TP friction & 3-tier partials
5. Runs 10,000-iteration Monte Carlo drawdown & prop-firm breach simulation
"""

import json
import os
from pathlib import Path
import sys
import time
import urllib.request
import numpy as np
import pandas as pd

BOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BOT_DIR))
from adaptive_cascade_model import AdaptiveCascadeModel, PAIR_SPECS


def load_m1_dataset(symbol: str = "EURUSD") -> tuple[pd.DataFrame, str]:
    sym = symbol.upper()
    patterns = [f"*{sym}*M1*.parquet", f"*{sym}*.parquet"]
    if sym == "EURUSD":
        patterns += ["*EURUSD*M1*.parquet", "*m1*.parquet"]
    patterns += ["*m1_bars*.csv", "*.parquet"]
    for pattern in patterns:
        matches = list((BOT_DIR / "data").glob(pattern)) + list(BOT_DIR.glob(pattern)) + list(BOT_DIR.parent.glob(pattern))
        if matches:
            f = matches[0]
            df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            ts_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
            if ts_col:
                df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
                df = df.set_index(ts_col)
            df.columns = [c.lower() for c in df.columns]
            return df[["open", "high", "low", "close"]].astype(float).sort_index(), f"Local MT5 ({f.name})"

    key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if key:
        pages, end = [], ""
        for _ in range(int(os.environ.get("BACKTEST_PAGES", "18"))):
            url = (f"https://api.twelvedata.com/time_series?symbol={sym[:3]}/{sym[3:]}"
                   f"&interval=1min&outputsize=5000&timezone=UTC&apikey={key}{end}")
            with urllib.request.urlopen(url, timeout=30) as resp:
                vals = json.loads(resp.read().decode("utf-8")).get("values", [])
            if not vals:
                break
            pages += vals
            end = "&end_date=" + vals[-1]["datetime"].replace(" ", "%20")
            time.sleep(8.5)
        if pages:
            df = pd.DataFrame(pages)
            df.index = pd.to_datetime(df.pop("datetime"), utc=True)
            df = df[["open", "high", "low", "close"]].astype(float)
            return df[~df.index.duplicated()].sort_index(), f"Twelve Data ({len(df):,} M1 bars)"

    td_key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if td_key:
        td_sym = f"{symbol[:3]}/{symbol[3:]}"
        url = (
            f"https://api.twelvedata.com/time_series"
            f"?symbol={td_sym}&interval=1min&outputsize=5000&timezone=UTC&apikey={td_key}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        vals = raw.get("values", [])
        if vals:
            df = pd.DataFrame(vals)
            df["timestamp"] = pd.to_datetime(df["datetime"], utc=True)
            df = df.set_index("timestamp")[["open", "high", "low", "close"]].astype(float)
            return df[~df.index.duplicated(keep="last")].sort_index(), "Twelve Data Cloud (5,000 M1 bars)"

    url_y = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}=X?interval=1m&range=7d"
    req = urllib.request.Request(url_y, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    res = data["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True)
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]}, index=ts).dropna()
    return df[~df.index.duplicated(keep="last")].sort_index(), "Yahoo Finance Fallback (7d M1)"


def is_guardrail_blocked(closed_trades: list, ts: pd.Timestamp, direction: str, session_win: str) -> bool:
    """Mirror cloud_watcher.py circuit breakers: 45m same-direction SL cooldown, 2-session & 3-daily loss caps."""
    if not closed_trades:
        return False
    losses = [t for t in closed_trades if t["outcome"] == "LOSS"]
    if not losses:
        return False

    day_str = ts.strftime("%Y-%m-%d")
    today_losses = [t for t in losses if t["exit_time"].strftime("%Y-%m-%d") == day_str]
    if len(today_losses) >= 3:
        return True

    sess_losses = [t for t in today_losses if t["session"] == session_win]
    if len(sess_losses) >= 2:
        return True

    same_dir_losses = [t for t in losses if t["direction"] == direction]
    if same_dir_losses:
        last_sl = max(t["exit_time"] for t in same_dir_losses)
        if 0 <= (ts - last_sl).total_seconds() / 60.0 < 45.0:
            return True

    return False


def simulate_trades(aligned: pd.DataFrame, model: AdaptiveCascadeModel, symbol: str) -> pd.DataFrame:
    spec = PAIR_SPECS.get(symbol, PAIR_SPECS["EURUSD"])
    spread = spec["default_spread_pips"] * spec["pip_size"]
    pip_size = spec["pip_size"]

    open_trades = []
    closed_trades = []

    for ts, row in aligned.iterrows():
        hi, lo = float(row["high"]), float(row["low"])

        still_open = []
        for tr in open_trades:
            d = tr["direction"]
            entry = tr["entry"]
            orig_sl = tr["orig_sl"]
            sl_dist = abs(entry - orig_sl)

            sl_hit = (lo <= tr["active_sl"]) if d == "BUY" else (hi + spread >= tr["active_sl"])
            if sl_hit:
                rem_r = tr["rem_w"] * (((tr["active_sl"] - entry) if d == "BUY" else (entry - tr["active_sl"])) / sl_dist)
                net_r = round(tr["realized_r"] + rem_r, 3)
                outcome = "BE" if (tr["tp1_hit"] and net_r >= 0) else "LOSS"
                closed_trades.append({**tr, "outcome": outcome, "net_r": net_r, "exit_time": ts})
                continue

            if not tr["tp1_hit"] and ((d == "BUY" and hi >= tr["tp1"]) or (d == "SELL" and lo + spread <= tr["tp1"])):
                tr["tp1_hit"] = True
                tr["realized_r"] += 0.40 * 1.0
                tr["rem_w"] = 0.60
                tr["active_sl"] = entry

            if not tr["tp2_hit"] and ((d == "BUY" and hi >= tr["tp2"]) or (d == "SELL" and lo + spread <= tr["tp2"])):
                rr2 = abs(tr["tp2"] - entry) / sl_dist
                tr["tp2_hit"] = True
                tr["realized_r"] += 0.40 * rr2
                tr["rem_w"] = 0.20

            if (d == "BUY" and hi >= tr["tp3"]) or (d == "SELL" and lo + spread <= tr["tp3"]):
                rr3 = abs(tr["tp3"] - entry) / sl_dist
                net_r = round(tr["realized_r"] + tr["rem_w"] * rr3, 3)
                closed_trades.append({**tr, "outcome": "WIN", "net_r": net_r, "exit_time": ts})
                continue

            still_open.append(tr)
        open_trades = still_open

        for sig in model.evaluate_bar_all(ts, row):
            if any(t["trade_type"] == sig.trade_type and t["direction"] == sig.direction for t in open_trades):
                continue
            if is_guardrail_blocked(closed_trades, ts, sig.direction, sig.session_window):
                continue

            fill = sig.entry_price + spread if sig.direction == "BUY" else sig.entry_price
            open_trades.append({
                "symbol": symbol,
                "trade_type": sig.trade_type,
                "cascade": sig.cascade,
                "entry_model": sig.entry_model,
                "session": sig.session_window,
                "direction": sig.direction,
                "p_cal": sig.confidence_prob,
                "risk_mult": sig.risk_multiplier,
                "entry": fill,
                "orig_sl": sig.stop_loss,
                "active_sl": sig.stop_loss,
                "sl_pips": round(abs(fill - sig.stop_loss) / pip_size, 1),
                "tp1": sig.tp1_1r,
                "tp2": sig.tp2_erl,
                "tp3": sig.tp3_macro,
                "tp1_hit": False,
                "tp2_hit": False,
                "rem_w": 1.0,
                "realized_r": 0.0,
                "entry_time": ts,
            })

    return pd.DataFrame(closed_trades)


def monte_carlo_audit(r_series: np.ndarray, risk_per_trade_pct: float = 1.0, n_sims: int = 10000):
    if len(r_series) < 5:
        return 0.0, 0.0
    rng = np.random.default_rng(42)
    max_dds = []
    breach_5pct = 0
    for _ in range(n_sims):
        sample = rng.choice(r_series, size=max(len(r_series), 50), replace=True) * risk_per_trade_pct
        eq = np.cumsum(sample)
        peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        dd = peak - eq
        mdd = float(np.max(dd))
        max_dds.append(mdd)
        if mdd >= 5.0:
            breach_5pct += 1
    return round(float(np.percentile(max_dds, 95)), 2), round((breach_5pct / n_sims) * 100, 2)


def run_stress_test():
    symbols = [s.strip().upper() for s in os.environ.get("WATCH_SYMBOLS", "EURUSD").split(",") if s.strip()]
    for sym in symbols:
        df_m1, source_label = load_m1_dataset(sym)
        model = AdaptiveCascadeModel(symbol=sym, min_rr=1.5, min_confidence=0.82, allow_offhours=True)
        aligned = model.prepare(df_m1)

        split_idx = int(len(aligned) * 0.70)
        is_df = aligned.iloc[:split_idx]
        oos_df = aligned.iloc[split_idx:]

        trades_is = simulate_trades(is_df, model, sym)
        trades_oos = simulate_trades(oos_df, model, sym)

        print("=" * 68)
        print(f"STRESS-TEST AUDIT (v2.2): {sym} | Source: {source_label}")
        print(f"Bars: {len(aligned):,} ({aligned.index[0]} -> {aligned.index[-1]})")
        print("=" * 68)

        for label, tdf in [("IN-SAMPLE (70%)", trades_is), ("OUT-OF-SAMPLE (30% UNTOUCHED)", trades_oos)]:
            if tdf.empty:
                print(f"\n[{label}] 0 closed trades in window.")
                continue
            wins = int((tdf["net_r"] > 0).sum())
            losses = int((tdf["net_r"] < 0).sum())
            bes = int((tdf["net_r"] == 0).sum())
            eff_wr = round((wins / max(1, wins + losses)) * 100, 1)
            avg_sl = round(float(tdf["sl_pips"].mean()), 1)
            net_r = round(float((tdf["net_r"] * tdf["risk_mult"]).sum()), 2)
            p95_dd, breach = monte_carlo_audit((tdf["net_r"] * tdf["risk_mult"]).to_numpy())
            print(f"\n[{label}]")
            print(f"  Trades: {len(tdf)} (W:{wins} | BE:{bes} | L:{losses}) | Effective Win Rate: {eff_wr}%")
            print(f"  Avg SL: {avg_sl} pips | Net Weighted R: {net_r:+}R")
            print(f"  Monte Carlo 95th-Pct Max DD: {p95_dd}% | Prop 5% Breach Prob: {breach}%")

        if not trades_oos.empty:
            print("\n[OOS LOSS-ATTRIBUTION BY SESSION]")
            for sess, grp in trades_oos.groupby("session"):
                w = int((grp["net_r"] > 0).sum())
                l = int((grp["net_r"] < 0).sum())
                wr = round((w / max(1, w + l)) * 100, 1)
                print(f"  • {sess:<16}: {len(grp):>2} trades | WR: {wr:>5}% | Net: {grp['net_r'].sum():>+6.2f}R")

            print("\n[OOS LOSS-ATTRIBUTION BY CASCADE]")
            for casc, grp in trades_oos.groupby("trade_type"):
                w = int((grp["net_r"] > 0).sum())
                l = int((grp["net_r"] < 0).sum())
                wr = round((w / max(1, w + l)) * 100, 1)
                print(f"  • {casc:<16}: {len(grp):>2} trades | WR: {wr:>5}% | Net: {grp['net_r'].sum():>+6.2f}R")


if __name__ == "__main__":
    run_stress_test()
