#!/usr/bin/env python3
"""
cloud_watcher.py (v2.0)
24/7 Cloud-Native Multi-Pair ICT/SMC Signal Engine:
1. OANDA v20 REST API primary feed (America/New_York aligned) + iTick / Yahoo fallbacks
2. Multi-pair loop (default: EURUSD; configurable via WATCH_SYMBOLS="EURUSD,GBPUSD,XAUUSD")
3. Calibrated Confidence Probability gating (P_cal >= 0.72) & confidence-scaled position sizing
4. 3-Tier Partial Close & Automatic Break-Even Lock at TP1 (40% TP1 + BE, 40% TP2, 20% TP3)
5. Post-SL 45-min Cooldown, 2-Session / 3-Daily Loss Circuit Breaker, and Tier-1 Macro News Blackout
"""

from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import sys
from typing import Tuple
import urllib.request
import numpy as np
import pandas as pd

BOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BOT_DIR))
from adaptive_cascade_model import AdaptiveCascadeModel, PAIR_SPECS, get_session_window

CONFIG_JSON = BOT_DIR / "telegram_config.json"
NEWS_BLACKOUT_JSON = BOT_DIR / "news_blackout.json"
STATE_DIR = BOT_DIR / "cloud_state"
PAPER_LOG_CSV = STATE_DIR / "paper_trade_log.csv"

STRING_COLS = [
    "symbol", "trade_type", "cascade", "cycle_leg", "entry_model",
    "session_window", "direction", "entry_time_est", "status", "exit_time_est"
]

# Tier-1 Recurring US/Eurozone Macro Release Windows (EST / UTC-4): FOMC (14:00), NFP/CPI (08:30), ECB (08:15)
TIER1_RECURRING_WINDOWS_EST = [
    (8 * 60 + 0, 9 * 60 + 0),     # 08:00 - 09:00 EST (NFP / CPI / ECB rate decision window)
    (13 * 60 + 30, 15 * 60 + 0),  # 13:30 - 15:00 EST (FOMC rate decision & press conference window)
]


def get_tg_creds():
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if (not token or not chat_id) and CONFIG_JSON.exists():
        cfg = json.loads(CONFIG_JSON.read_text())
        token = token or cfg.get("bot_token", "").strip()
        chat_id = chat_id or str(cfg.get("chat_id", "")).strip()
    return token, chat_id


def send_telegram(text: str) -> bool:
    token, chat_id = get_tg_creds()
    if not token or not chat_id:
        print(text)
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception as exc:
        print(f"[TG ERROR] {exc}")
        return False


def fetch_cloud_m1(symbol: str = "EURUSD") -> pd.DataFrame:
    """
    Fetch M1 OHLC bars in priority order:
    1) OANDA v20 REST API (America/New_York 17:00 aligned, zero phantom wicks)
    2) iTick Forex API
    3) Yahoo Finance M1 fallback
    """
    sym_clean = symbol.upper().replace("_", "")
    oanda_token = os.environ.get("OANDA_API_TOKEN", "").strip()
    oanda_env = os.environ.get("OANDA_ENV", "practice").strip().lower()

    if oanda_token:
        instrument = f"{sym_clean[:3]}_{sym_clean[3:]}"
        host = "api-fxtrade.oanda.com" if oanda_env == "live" else "api-fxpractice.oanda.com"
        url = (
            f"https://{host}/v3/instruments/{instrument}/candles"
            f"?granularity=M1&count=2500&price=M&alignmentTimezone=America%2FNew_York&dailyAlignment=17"
        )
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {oanda_token}", "Accept-Datetime-Format": "UNIX"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        rows = []
        for c in raw.get("candles", []):
            if not c.get("complete", False):
                continue
            mid = c["mid"]
            rows.append({
                "timestamp": pd.to_datetime(float(c["time"]), unit="s", utc=True),
                "open": float(mid["o"]),
                "high": float(mid["h"]),
                "low": float(mid["l"]),
                "close": float(mid["c"]),
                "volume": float(c.get("volume", 0)),
            })
        if rows:
            return pd.DataFrame(rows).set_index("timestamp").sort_index()

    itick_token = os.environ.get("ITICK_API_TOKEN", "").strip()
    if itick_token:
        url = f"https://api.itick.org/forex/kline?region=GB&code={sym_clean}&kType=1&limit=1500"
        req = urllib.request.Request(url, headers={"accept": "application/json", "token": itick_token})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        rows = raw.get("data", [])
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True)
        df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        return df.set_index("timestamp")[["open", "high", "low", "close"]].astype(float).sort_index()

    yahoo_ticker = "GC=F" if sym_clean == "XAUUSD" else f"{sym_clean}=X"
    url_1m = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_ticker}?interval=1m&range=7d"
    req = urllib.request.Request(url_1m, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    res = data["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True)
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame(
        {"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
        index=ts,
    ).dropna()
    return df[~df.index.duplicated(keep="last")].sort_index()


def is_news_blackout(ts_est: pd.Timestamp) -> Tuple[bool, str]:
    """Check custom news_blackout.json dates + recurring Tier-1 US/ECB release windows."""
    if NEWS_BLACKOUT_JSON.exists():
        try:
            events = json.loads(NEWS_BLACKOUT_JSON.read_text())
            for ev in events:
                start_ts = pd.Timestamp(ev["start_est"])
                end_ts = pd.Timestamp(ev["end_est"])
                if start_ts <= ts_est <= end_ts:
                    return True, ev.get("label", "Scheduled Tier-1 News Blackout")
        except Exception:
            pass

    # First Friday of month NFP window (07:30 - 09:30 EST)
    if ts_est.weekday() == 4 and ts_est.day <= 7:
        mins = ts_est.hour * 60 + ts_est.minute
        if 7 * 60 + 30 <= mins <= 9 * 60 + 30:
            return True, "NFP Release Window"

    # Daily Tier-1 macro release release spike buffer (15m before/after 08:30 & 14:00 EST)
    mins = ts_est.hour * 60 + ts_est.minute
    if (8 * 60 + 15 <= mins <= 8 * 60 + 45) or (13 * 60 + 45 <= mins <= 14 * 60 + 30):
        return True, "Tier-1 Macro Release Buffer (08:30 / 14:00 EST)"

    return False, ""


def check_circuit_breakers(
    paper_df: pd.DataFrame, ts_est: pd.Timestamp, symbol: str, direction: str, session_win: str
) -> Tuple[bool, str]:
    """
    Enforce three hard risk guardrails:
    1) 45-minute same-direction cooldown after an SL_HIT (stops ladder-shorting breakouts)
    2) Max 2 consecutive losses in the same session window
    3) Max 3 total losses in a trading day
    """
    if paper_df.empty:
        return False, ""

    closed = paper_df[paper_df["status"].isin(["SL_HIT", "TP_HIT", "BE_HIT"])].copy()
    if closed.empty:
        return False, ""

    closed["exit_dt"] = pd.to_datetime(closed["exit_time_est"], errors="coerce")
    day_str = ts_est.strftime("%Y-%m-%d")

    # 1. Daily loss cap (3 losses per day)
    today_losses = closed[
        (closed["exit_dt"].dt.strftime("%Y-%m-%d") == day_str) & (closed["status"] == "SL_HIT")
    ]
    if len(today_losses) >= 3:
        return True, f"Daily circuit breaker active ({len(today_losses)} SL hits today)"

    # 2. Session consecutive-loss cap (2 losses in current session)
    sess_losses = today_losses[today_losses["session_window"] == session_win]
    if len(sess_losses) >= 2:
        return True, f"Session circuit breaker active ({len(sess_losses)} losses in {session_win})"

    # 3. 45-minute same-direction post-SL cooldown
    same_dir_sl = closed[
        (closed["symbol"] == symbol)
        & (closed["direction"] == direction)
        & (closed["status"] == "SL_HIT")
    ]
    if not same_dir_sl.empty:
        last_sl_ts = same_dir_sl["exit_dt"].max()
        if pd.notna(last_sl_ts):
            if last_sl_ts.tzinfo is None:
                last_sl_ts = last_sl_ts.tz_localize(ts_est.tzinfo)
            mins_since = (ts_est - last_sl_ts).total_seconds() / 60.0
            if 0 <= mins_since < 45.0:
                return True, f"Post-SL 45m cooldown active ({int(45 - mins_since)}m remaining)"

    return False, ""


def summarize_liquidity_map(lmap: dict) -> tuple[str, str]:
    d1, h4, h1, m15 = lmap["d1_program"], lmap["h4_program"], lmap["h1_program"], lmap["m15_program"]
    px = float(lmap["current_price"])
    pdh, pdl = float(lmap["pdh"]), float(lmap["pdl"])
    eq = (pdh + pdl) / 2.0 if not (np.isnan(pdh) or np.isnan(pdl)) else px

    bull_stack = sum(p == "BUY" for p in (d1, h4, h1, m15))
    bear_stack = sum(p == "SELL" for p in (d1, h4, h1, m15))

    if bull_stack >= 3 and px <= eq:
        return (
            "HIGH-CONVICTION BULLISH DISCOUNT (P_cal >= 80% Eligible)",
            f"Watch for 15m/5m/1m Bullish BOS + Retest inside H1 Bull FVG ({lmap['h1_bull_fvg']}) targeting PDH ({pdh}) & London/NY Highs.",
        )
    if bear_stack >= 3 and px >= eq:
        return (
            "HIGH-CONVICTION BEARISH PREMIUM (P_cal >= 80% Eligible)",
            f"Watch for 15m/5m/1m Bearish BOS + Retest inside H1 Bear FVG ({lmap['h1_bear_fvg']}) targeting PDL ({pdl}) & London/NY Lows.",
        )
    if bull_stack >= 2 or bear_stack >= 2:
        side = "Bullish" if bull_stack >= 2 else "Bearish"
        fvg = lmap["h1_bull_fvg"] if side == "Bullish" else lmap["h1_bear_fvg"]
        return (
            f"ALIGNED {side.upper()} FLOW (P_cal ~ 72–79%)",
            f"Wait for POI tap into H1 FVG ({fvg}) + intermediate timeframe confirmation before entering.",
        )
    return (
        "MIXED / TRANSITIONING PROGRAMS (Standby)",
        f"Wait for sweep of Asian ({lmap['asian_low']}–{lmap['asian_high']}) or London ({lmap['london_low']}–{lmap['london_high']}) ERL + 15m MSS.",
    )


def dispatch_liquidity_maps(model: AdaptiveCascadeModel, aligned: pd.DataFrame, symbol: str):
    latest_ts = aligned.index[-1]
    session_win = get_session_window(latest_ts)
    session_key = f"{latest_ts.strftime('%Y-%m-%d')}_{session_win}"
    iso = latest_ts.isocalendar()
    week_key = f"{int(iso.year)}-W{int(iso.week):02d}"

    weekly_wm = STATE_DIR / f"last_weekly_map_{symbol}.txt"
    session_wm = STATE_DIR / f"last_session_map_{symbol}.txt"

    if not weekly_wm.exists() or weekly_wm.read_text().strip() != week_key:
        wmap = model.generate_weekly_analysis(aligned)
        msg_w = (
            f"<b>📅 {html.escape(symbol)} WEEKLY LIQUIDITY MAP ({html.escape(week_key)})</b>\n"
            f"Spot: <b>{wmap['current_price']}</b> ({html.escape(str(wmap['current_zone']))})\n"
            f"• PWH / PWL: <code>{wmap['pwh']}</code> / <code>{wmap['pwl']}</code>\n"
            f"• 1W / 1D / 4H Programs: <code>{wmap['w1_state']}</code> | <code>{wmap['d1_state']}</code> | <code>{wmap['h4_state']}</code>\n"
            f"• 1D FVGs (Bull / Bear): <code>{wmap['d1_bull_fvg']}</code> | <code>{wmap['d1_bear_fvg']}</code>\n\n"
            f"<b>🎯 Signals to Watch For:</b>\n"
            f"• <b>Bias:</b> {html.escape(str(wmap['weekly_bias']))}\n"
            f"• <b>Watch Plan:</b> {html.escape(str(wmap['watch_plan']))}"
        )
        if send_telegram(msg_w):
            weekly_wm.write_text(week_key)

    if not session_wm.exists() or session_wm.read_text().strip() != session_key:
        lmap = model.generate_liquidity_map(aligned)
        regime_label, watch_for = summarize_liquidity_map(lmap)
        msg_s = (
            f"<b>🗺️ {html.escape(symbol)} PRE-SESSION LIQUIDITY MAP [{html.escape(session_win)}]</b>\n"
            f"Time (EST): <code>{html.escape(str(lmap['timestamp_est']))}</code> | Spot: <b>{lmap['current_price']}</b>\n"
            f"• PDH / PDL: <code>{lmap['pdh']}</code> / <code>{lmap['pdl']}</code>\n"
            f"• Asian H / L: <code>{lmap['asian_high']}</code> / <code>{lmap['asian_low']}</code>\n"
            f"• London H / L: <code>{lmap['london_high']}</code> / <code>{lmap['london_low']}</code>\n"
            f"• NY H / L: <code>{lmap['ny_high']}</code> / <code>{lmap['ny_low']}</code>\n"
            f"• Programs (1D/4H/1H/15m): <code>{lmap['d1_program']}</code> | <code>{lmap['h4_program']}</code> | <code>{lmap['h1_program']}</code> | <code>{lmap['m15_program']}</code>\n"
            f"• H1 Bull / Bear FVG: <code>{lmap['h1_bull_fvg']}</code> | <code>{lmap['h1_bear_fvg']}</code>\n\n"
            f"<b>📊 Regime Assessment:</b> <b>{html.escape(regime_label)}</b>\n"
            f"<b>👀 Signals to Watch For:</b>\n"
            f"• {html.escape(watch_for)}"
        )
        if send_telegram(msg_s):
            session_wm.write_text(session_key)


def load_paper_ledger() -> pd.DataFrame:
    cols = [
        "signal_id", "symbol", "confidence_prob", "risk_multiplier", "trade_type",
        "cascade", "cycle_leg", "entry_model", "session_window", "direction",
        "entry_time_est", "entry_price", "stop_loss", "active_sl",
        "tp1_1r", "tp2_erl", "tp3_macro", "tp1_hit", "tp2_hit",
        "remaining_weight", "realized_usd", "rr_planned", "status",
        "exit_time_est", "exit_price", "pips_result", "paper_pnl_usd"
    ]
    if PAPER_LOG_CSV.exists():
        df = pd.read_csv(PAPER_LOG_CSV, dtype={c: "object" for c in STRING_COLS})
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
    else:
        df = pd.DataFrame(columns=cols)
    for col in STRING_COLS:
        if col in df.columns:
            df[col] = df[col].astype("object")
    return df


def send_periodic_reviews(paper_df: pd.DataFrame, latest_ts: pd.Timestamp):
    if paper_df.empty:
        return
    closed = paper_df[paper_df["status"].isin(["TP_HIT", "SL_HIT", "BE_HIT"])].copy()
    if closed.empty:
        return
    closed["exit_dt"] = pd.to_datetime(closed["exit_time_est"], utc=True, errors="coerce")

    daily_wm = STATE_DIR / "last_daily_review.txt"
    day_key = latest_ts.strftime("%Y-%m-%d")
    if latest_ts.hour >= 17 and (not daily_wm.exists() or daily_wm.read_text().strip() != day_key):
        day_trades = closed[closed["exit_dt"].dt.strftime("%Y-%m-%d") == day_key]
        wins = int((day_trades["paper_pnl_usd"] > 0).sum())
        losses = int((day_trades["paper_pnl_usd"] < 0).sum())
        bes = int((day_trades["paper_pnl_usd"] == 0).sum())
        net_pips = round(float(day_trades["pips_result"].sum()), 1) if not day_trades.empty else 0.0
        net_usd = round(float(day_trades["paper_pnl_usd"].sum()), 2) if not day_trades.empty else 0.0
        wr = round((wins / max(1, wins + losses)) * 100, 1)
        msg_d = (
            f"<b>📊 DAILY TRADE REVIEW ({day_key})</b>\n"
            f"• Closed Trades: <b>{len(day_trades)}</b> (✅ {wins}W | 🛡️ {bes} BE | ❌ {losses}L)\n"
            f"• Effective Win Rate: <b>{wr}%</b>\n"
            f"• Net Pips: <b>{net_pips:+} pips</b> | Paper PnL: <b>${net_usd:+}</b>"
        )
        if send_telegram(msg_d):
            daily_wm.write_text(day_key)


def process_symbol(symbol: str, paper_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    spec = PAIR_SPECS.get(symbol, PAIR_SPECS["EURUSD"])
    pip_size = spec["pip_size"]
    spread = spec["default_spread_pips"] * pip_size
    dec = 2 if symbol == "XAUUSD" else 5
    base_risk_usd = 100.0

    df_m1 = fetch_cloud_m1(symbol)
    model = AdaptiveCascadeModel(symbol=symbol, min_rr=1.5, min_confidence=0.72)
    aligned = model.prepare(df_m1)

    dispatch_liquidity_maps(model, aligned, symbol)

    wm_file = STATE_DIR / f"last_bar_{symbol}.txt"
    if wm_file.exists() and wm_file.read_text().strip():
        last_ts = pd.Timestamp(wm_file.read_text().strip())
        new_bars = aligned[aligned.index > last_ts]
    else:
        new_bars = aligned.iloc[-10:]

    for ts, row in new_bars.iterrows():
        hi, lo = float(row["high"]), float(row["low"])

        # 1. Manage Open Trades with 3-Tier Partials (40% TP1 + BE, 40% TP2, 20% TP3)
        open_mask = (paper_df["status"] == "OPEN") & (paper_df["symbol"] == symbol)
        for idx in paper_df[open_mask].index:
            direction = paper_df.loc[idx, "direction"]
            entry_px = float(paper_df.loc[idx, "entry_price"])
            orig_sl = float(paper_df.loc[idx, "stop_loss"])
            active_sl = float(paper_df.loc[idx, "active_sl"]) if pd.notna(paper_df.loc[idx, "active_sl"]) else orig_sl
            tp1 = float(paper_df.loc[idx, "tp1_1r"])
            tp2 = float(paper_df.loc[idx, "tp2_erl"])
            tp3 = float(paper_df.loc[idx, "tp3_macro"])
            tp1_hit = bool(paper_df.loc[idx, "tp1_hit"]) if pd.notna(paper_df.loc[idx, "tp1_hit"]) else False
            tp2_hit = bool(paper_df.loc[idx, "tp2_hit"]) if pd.notna(paper_df.loc[idx, "tp2_hit"]) else False
            rem_w = float(paper_df.loc[idx, "remaining_weight"]) if pd.notna(paper_df.loc[idx, "remaining_weight"]) else 1.0
            realized = float(paper_df.loc[idx, "realized_usd"]) if pd.notna(paper_df.loc[idx, "realized_usd"]) else 0.0
            risk_mult = float(paper_df.loc[idx, "risk_multiplier"]) if pd.notna(paper_df.loc[idx, "risk_multiplier"]) else 1.0
            trade_risk_usd = base_risk_usd * risk_mult
            orig_sl_dist = abs(entry_px - orig_sl)

            # Worst-case intra-bar check: check SL before TP
            sl_triggered = (lo <= active_sl) if direction == "BUY" else (hi + spread >= active_sl)
            if sl_triggered:
                close_px = active_sl
                pips = ((close_px - entry_px) if direction == "BUY" else (entry_px - close_px)) / pip_size
                rem_pnl = trade_risk_usd * rem_w * (((close_px - entry_px) if direction == "BUY" else (entry_px - close_px)) / orig_sl_dist)
                total_pnl = round(realized + rem_pnl, 2)
                final_status = "BE_HIT" if (tp1_hit and total_pnl >= 0) else "SL_HIT"

                paper_df.loc[idx, ["status", "exit_time_est", "exit_price", "pips_result", "paper_pnl_usd", "remaining_weight", "realized_usd"]] = [
                    final_status, str(ts), round(close_px, dec), round(pips, 1), total_pnl, 0.0, total_pnl
                ]
                icon = "🛡️" if final_status == "BE_HIT" else "❌"
                send_telegram(
                    f"{icon} <b>{symbol} TRADE CLOSED — #{int(paper_df.loc[idx, 'signal_id'])} ({final_status})</b>\n"
                    f"• Style: <b>{paper_df.loc[idx, 'trade_type']}</b> [P_cal: {float(paper_df.loc[idx, 'confidence_prob']):.0%}]\n"
                    f"• Filled @ <code>{entry_px}</code> → Closed @ <code>{round(close_px, dec)}</code>\n"
                    f"• Net PnL (incl. partials): <b>${total_pnl:+}</b> ({round(pips, 1):+} pips)"
                )
                continue

            # Check TP1 (1.0R): Close 40% + Lock Break-Even Stop
            if not tp1_hit and ((direction == "BUY" and hi >= tp1) or (direction == "SELL" and lo + spread <= tp1)):
                part_pnl = round(trade_risk_usd * 0.40 * 1.0, 2)
                realized += part_pnl
                rem_w = 0.60
                active_sl = entry_px
                paper_df.loc[idx, ["tp1_hit", "remaining_weight", "realized_usd", "active_sl"]] = [
                    True, rem_w, realized, active_sl
                ]
                send_telegram(
                    f"🔒 <b>{symbol} TP1 HIT (+1.0R) — #{int(paper_df.loc[idx, 'signal_id'])}</b>\n"
                    f"• 40% Partial Banked: <b>+${part_pnl}</b> | Stop moved to Break-Even (<code>{entry_px}</code>)\n"
                    f"• 60% Runner active toward TP2 (<code>{tp2}</code>) &amp; TP3 (<code>{tp3}</code>)"
                )

            # Check TP2 (ERL Target): Close 40%
            if not tp2_hit and ((direction == "BUY" and hi >= tp2) or (direction == "SELL" and lo + spread <= tp2)):
                rr2 = abs(tp2 - entry_px) / orig_sl_dist
                part_pnl = round(trade_risk_usd * 0.40 * rr2, 2)
                realized += part_pnl
                rem_w = 0.20
                paper_df.loc[idx, ["tp2_hit", "remaining_weight", "realized_usd"]] = [True, rem_w, realized]
                send_telegram(
                    f"🎯 <b>{symbol} TP2 HIT ({rr2:.1f}R) — #{int(paper_df.loc[idx, 'signal_id'])}</b>\n"
                    f"• 40% Partial Banked: <b>+${part_pnl}</b> (Total Realized: <b>+${round(realized, 2)}</b>)\n"
                    f"• 20% Final Runner trailing toward TP3 (<code>{tp3}</code>)"
                )

            # Check TP3 (Macro Runner): Close remaining 20%
            if (direction == "BUY" and hi >= tp3) or (direction == "SELL" and lo + spread <= tp3):
                rr3 = abs(tp3 - entry_px) / orig_sl_dist
                part_pnl = round(trade_risk_usd * rem_w * rr3, 2)
                total_pnl = round(realized + part_pnl, 2)
                pips = ((tp3 - entry_px) if direction == "BUY" else (entry_px - tp3)) / pip_size
                paper_df.loc[idx, ["status", "exit_time_est", "exit_price", "pips_result", "paper_pnl_usd", "remaining_weight", "realized_usd"]] = [
                    "TP_HIT", str(ts), round(tp3, dec), round(pips, 1), total_pnl, 0.0, total_pnl
                ]
                send_telegram(
                    f"✅ <b>{symbol} FULL TP3 RUNNER CLEARED — #{int(paper_df.loc[idx, 'signal_id'])}</b>\n"
                    f"• Final 20% Closed @ <code>{tp3}</code> ({rr3:.1f}R)\n"
                    f"• Total Trade Profit: <b>+${total_pnl}</b> ({round(pips, 1):+} pips)"
                )

        # 2. Evaluate New Signals with News Blackout & Circuit Breaker Guardrails
        blackout, blackout_reason = is_news_blackout(ts)
        if blackout:
            continue

        for sig in model.evaluate_bar_all(ts, row):
            dup = paper_df[
                (paper_df["status"] == "OPEN")
                & (paper_df["symbol"] == symbol)
                & (paper_df["trade_type"] == sig.trade_type)
                & (paper_df["direction"] == sig.direction)
            ]
            if not dup.empty:
                continue

            tripped, _ = check_circuit_breakers(paper_df, ts, symbol, sig.direction, sig.session_window)
            if tripped:
                continue

            fill_px = round(sig.entry_price + spread, dec) if sig.direction == "BUY" else sig.entry_price
            risk_dist = abs(fill_px - sig.stop_loss)
            sl_pips = round(risk_dist / pip_size, 1)
            tp2_pips = round(abs(sig.tp2_erl - fill_px) / pip_size, 1)
            sig_id = len(paper_df) + 1
            risk_dollars = round(base_risk_usd * sig.risk_multiplier, 0)

            new_row = {
                "signal_id": sig_id, "symbol": symbol, "confidence_prob": sig.confidence_prob,
                "risk_multiplier": sig.risk_multiplier, "trade_type": sig.trade_type,
                "cascade": sig.cascade, "cycle_leg": sig.cycle_leg, "entry_model": sig.entry_model,
                "session_window": sig.session_window, "direction": sig.direction,
                "entry_time_est": str(ts), "entry_price": fill_px, "stop_loss": sig.stop_loss,
                "active_sl": sig.stop_loss, "tp1_1r": sig.tp1_1r, "tp2_erl": sig.tp2_erl,
                "tp3_macro": sig.tp3_macro, "tp1_hit": False, "tp2_hit": False,
                "remaining_weight": 1.0, "realized_usd": 0.0, "rr_planned": sig.risk_reward,
                "status": "OPEN", "exit_time_est": "", "exit_price": np.nan,
                "pips_result": np.nan, "paper_pnl_usd": np.nan,
            }
            paper_df = pd.concat([paper_df, pd.DataFrame([new_row])], ignore_index=True)

            val_checklist = (
                f"1) Confirm candle body closes {'above' if sig.direction == 'BUY' else 'below'} {sig.cascade.split('-')[2]} structure; "
                f"2) Verify spread &lt; {round(spec['default_spread_pips'] * 1.5, 1)} pips; "
                f"3) Setup invalidates if price closes {'below' if sig.direction == 'BUY' else 'above'} <code>{sig.stop_loss}</code>."
            )
            send_telegram(
                f"🚨 <b>{symbol} SIGNAL #{sig_id} — [CONFIDENCE {sig.confidence_prob:.1%} | {sig.risk_multiplier}R]</b>\n"
                f"• Style: <b>{sig.trade_type}</b> ({sig.cascade}) | Session: <b>{sig.session_window}</b>\n"
                f"• Direction: <b>{sig.direction}</b> @ <code>{fill_px}</code> (Risk: ${risk_dollars:.0f})\n"
                f"• Stop Loss: <code>{sig.stop_loss}</code> ({sl_pips} pips — Structural Floor)\n"
                f"• Partials: <b>TP1 (40% + BE):</b> <code>{sig.tp1_1r}</code> | <b>TP2 (40%):</b> <code>{sig.tp2_erl}</code> ({tp2_pips}p / <b>{sig.risk_reward}R</b>) | <b>TP3 (20%):</b> <code>{sig.tp3_macro}</code>\n\n"
                f"<b>🧠 Thought Process:</b>\n{html.escape(sig.thought_process)}\n\n"
                f"<b>✅ Validation Checklist:</b>\n{val_checklist}"
            )

    if not new_bars.empty:
        wm_file.write_text(str(new_bars.index[-1]))
    return paper_df, aligned.index[-1]


def run_cycle():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    paper_df = load_paper_ledger()
    symbols = [s.strip().upper().replace("_", "") for s in os.environ.get("WATCH_SYMBOLS", "EURUSD").split(",") if s.strip()]

    latest_ts = pd.Timestamp.now(tz="Etc/GMT+4")
    for sym in symbols:
        try:
            paper_df, latest_ts = process_symbol(sym, paper_df)
        except Exception as exc:
            print(f"[{sym} ERROR] {exc}")

    paper_df.to_csv(PAPER_LOG_CSV, index=False)
    send_periodic_reviews(paper_df, latest_ts)


if __name__ == "__main__":
    run_cycle()
