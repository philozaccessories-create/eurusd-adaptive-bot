#!/usr/bin/env python3
"""
cloud_watcher.py
24/7 Cloud-Native EUR/USD Signal Engine (Runs with Mac OFF):
  1. Fetches live EUR/USD OHLC data directly via Cloud API (no MT5/Mac dependency)
  2. Maps Liquidity FIRST (Weekly & Session) + Preliminary Bias Grade + "Signals to Watch For"
  3. Develops Scalp, Intraday, and Swing signals with Final Execution Grade + Validation Checklist
  4. Tracks paper fills & sends Instant Order-Fill Reviews, Daily Reviews, and Weekly Reviews to Telegram
"""

import html
import json
import os
from pathlib import Path
import sys
import urllib.request
import numpy as np
import pandas as pd

BOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BOT_DIR))
from adaptive_cascade_model import AdaptiveCascadeModel, get_session_window

CONFIG_JSON = BOT_DIR / "telegram_config.json"
STATE_DIR = BOT_DIR / "cloud_state"
WATERMARK_FILE = STATE_DIR / "last_bar.txt"
SESSION_MAP_WM = STATE_DIR / "last_session_map.txt"
WEEKLY_MAP_WM = STATE_DIR / "last_weekly_map.txt"
DAILY_REV_WM = STATE_DIR / "last_daily_review.txt"
WEEKLY_REV_WM = STATE_DIR / "last_weekly_review.txt"
PAPER_LOG_CSV = STATE_DIR / "paper_trade_log.csv"

STRING_COLS = [
    "grade", "trade_type", "cascade", "cycle_leg", "entry_model",
    "session_window", "direction", "entry_time_est", "status", "exit_time_est"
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


def fetch_cloud_eurusd_m1() -> pd.DataFrame:
    itick_token = os.environ.get("ITICK_API_TOKEN", "").strip()
    if itick_token:
        url = "https://api.itick.org/forex/kline?region=GB&code=EURUSD&kType=1&limit=1000"
        req = urllib.request.Request(url, headers={"accept": "application/json", "token": itick_token})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        rows = raw.get("data", [])
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True)
        df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        return df.set_index("timestamp")[["open", "high", "low", "close"]].astype(float).sort_index()

    url_1m = "https://query1.finance.yahoo.com/v8/finance/chart/EURUSD=X?interval=1m&range=7d"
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


def grade_liquidity_map(lmap: dict) -> tuple[str, str]:
    d1, h4, h1 = lmap["d1_cycle_state"], lmap["h4_cycle_state"], lmap["h1_cycle_state"]
    px = float(lmap["current_price"])
    pdh, pdl = float(lmap["pdh"]), float(lmap["pdl"])
    eq = (pdh + pdl) / 2.0 if not (np.isnan(pdh) or np.isnan(pdl)) else px

    bull_stack = sum("BULLISH" in s for s in (d1, h4, h1))
    bear_stack = sum("BEARISH" in s for s in (d1, h4, h1))

    if bull_stack >= 2 and px <= eq:
        return (
            "GRADE A+ (High-Probability Bullish Discount)",
            f"Watch for 15m/5m/1m Bullish BOS + Retest inside H1 Bull FVG ({lmap['h1_bull_fvg']}) targeting PDH ({pdh}) & H4 ERL High ({lmap['h4_erl_high']}).",
        )
    if bear_stack >= 2 and px >= eq:
        return (
            "GRADE A+ (High-Probability Bearish Premium)",
            f"Watch for 15m/5m/1m Bearish BOS + Retest inside H1 Bear FVG ({lmap['h1_bear_fvg']}) targeting PDL ({pdl}) & H4 ERL Low ({lmap['h4_erl_low']}).",
        )
    if bull_stack >= 2 or bear_stack >= 2:
        side = "Bullish" if bull_stack >= 2 else "Bearish"
        return (
            f"GRADE A (Aligned {side} Trend Flow)",
            f"Wait for pullback into H1 FVG ({lmap['h1_bull_fvg'] if side == 'Bullish' else lmap['h1_bear_fvg']}) before entering LTF continuation.",
        )
    return (
        "GRADE B/C (Mixed / Range Liquidity)",
        f"Wait for sweep of Asian High ({lmap['asian_high']}) or Asian Low ({lmap['asian_low']}) + LTF MSS before taking setups.",
    )


def dispatch_liquidity_maps(model: AdaptiveCascadeModel, aligned: pd.DataFrame):
    latest_ts = aligned.index[-1]
    session_win = get_session_window(latest_ts)
    session_key = f"{latest_ts.strftime('%Y-%m-%d')}_{session_win}"
    iso = latest_ts.isocalendar()
    week_key = f"{int(iso.year)}-W{int(iso.week):02d}"

    if not WEEKLY_MAP_WM.exists() or WEEKLY_MAP_WM.read_text().strip() != week_key:
        wmap = model.generate_weekly_analysis(aligned)
        msg_w = (
            f"<b>📅 WEEKLY LIQUIDITY MAP &amp; OUTLOOK ({html.escape(week_key)})</b>\n"
            f"Spot: <b>{wmap['current_price']}</b> ({html.escape(str(wmap['current_zone']))})\n"
            f"• PWH / PWL: <code>{wmap['pwh']}</code> / <code>{wmap['pwl']}</code>\n"
            f"• 1W ERL Range: <code>{wmap['w1_erl_low']}</code> – <code>{wmap['w1_erl_high']}</code> (EQ: <code>{wmap['w1_equilibrium']}</code>)\n"
            f"• 1W / 1D / 4H States: <code>{wmap['w1_state']}</code> | <code>{wmap['d1_state']}</code> | <code>{wmap['h4_state']}</code>\n"
            f"• 1D FVGs (Bull / Bear): <code>{wmap['d1_bull_fvg']}</code> | <code>{wmap['d1_bear_fvg']}</code>\n\n"
            f"<b>🎯 Signals to Watch For Across the Week:</b>\n"
            f"• <b>Bias:</b> {html.escape(str(wmap['weekly_bias']))}\n"
            f"• <b>Watch Plan:</b> {html.escape(str(wmap['watch_plan']))}"
        )
        if send_telegram(msg_w):
            WEEKLY_MAP_WM.write_text(week_key)

    if not SESSION_MAP_WM.exists() or SESSION_MAP_WM.read_text().strip() != session_key:
        lmap = model.generate_liquidity_map(aligned)
        prelim_grade, watch_for = grade_liquidity_map(lmap)
        msg_s = (
            f"<b>🗺️ PRE-SESSION LIQUIDITY MAP [{html.escape(session_win)}]</b>\n"
            f"Time (EST): <code>{html.escape(str(lmap['timestamp_est']))}</code> | Spot: <b>{lmap['current_price']}</b>\n"
            f"• PDH / PDL: <code>{lmap['pdh']}</code> / <code>{lmap['pdl']}</code>\n"
            f"• Asian H / L: <code>{lmap['asian_high']}</code> / <code>{lmap['asian_low']}</code>\n"
            f"• H4 ERL H / L: <code>{lmap['h4_erl_high']}</code> / <code>{lmap['h4_erl_low']}</code>\n"
            f"• H1 Bull / Bear IRL (FVG): <code>{lmap['h1_bull_fvg']}</code> | <code>{lmap['h1_bear_fvg']}</code>\n\n"
            f"<b>📊 Preliminary Map Grade:</b> <b>{html.escape(prelim_grade)}</b>\n"
            f"<b>👀 Signals to Watch For (Scalp / Intraday / Swing):</b>\n"
            f"• {html.escape(watch_for)}"
        )
        if send_telegram(msg_s):
            SESSION_MAP_WM.write_text(session_key)


def send_periodic_reviews(paper_df: pd.DataFrame, latest_ts: pd.Timestamp):
    if paper_df.empty:
        return
    closed = paper_df[paper_df["status"].isin(["TP_HIT", "SL_HIT"])].copy()
    if closed.empty:
        return
    closed["exit_dt"] = pd.to_datetime(closed["exit_time_est"], utc=True)

    day_key = latest_ts.strftime("%Y-%m-%d")
    if latest_ts.hour >= 17 and (not DAILY_REV_WM.exists() or DAILY_REV_WM.read_text().strip() != day_key):
        day_trades = closed[closed["exit_dt"].dt.strftime("%Y-%m-%d") == day_key]
        wins = int((day_trades["paper_pnl_usd"] > 0).sum())
        losses = int((day_trades["paper_pnl_usd"] <= 0).sum())
        net_pips = round(float(day_trades["pips_result"].sum()), 1) if not day_trades.empty else 0.0
        net_usd = round(float(day_trades["paper_pnl_usd"].sum()), 2) if not day_trades.empty else 0.0
        wr = round((wins / len(day_trades)) * 100, 1) if not day_trades.empty else 0.0
        msg_d = (
            f"<b>📊 DAILY TRADE REVIEW ({day_key})</b>\n"
            f"• Closed Trades: <b>{len(day_trades)}</b> (✅ {wins} Wins | ❌ {losses} Losses)\n"
            f"• Win Rate: <b>{wr}%</b>\n"
            f"• Net Pips: <b>{net_pips:+} pips</b> | Paper PnL: <b>${net_usd:+}</b>"
        )
        if send_telegram(msg_d):
            DAILY_REV_WM.write_text(day_key)

    iso = latest_ts.isocalendar()
    wk_key = f"{int(iso.year)}-W{int(iso.week):02d}"
    if latest_ts.weekday() == 4 and latest_ts.hour >= 16 and (not WEEKLY_REV_WM.exists() or WEEKLY_REV_WM.read_text().strip() != wk_key):
        wk_trades = closed[closed["exit_dt"].dt.isocalendar().week == int(iso.week)]
        wins = int((wk_trades["paper_pnl_usd"] > 0).sum())
        losses = int((wk_trades["paper_pnl_usd"] <= 0).sum())
        net_pips = round(float(wk_trades["pips_result"].sum()), 1) if not wk_trades.empty else 0.0
        net_usd = round(float(wk_trades["paper_pnl_usd"].sum()), 2) if not wk_trades.empty else 0.0
        wr = round((wins / len(wk_trades)) * 100, 1) if not wk_trades.empty else 0.0
        msg_w = (
            f"<b>🏆 WEEKLY PERFORMANCE LEDGER ({wk_key})</b>\n"
            f"• Total Trades: <b>{len(wk_trades)}</b> (✅ {wins}W / ❌ {losses}L | {wr}% WR)\n"
            f"• Breakdown: Scalp={int((wk_trades['trade_type'] == 'SCALP').sum())}, "
            f"Intraday={int((wk_trades['trade_type'] == 'INTRADAY').sum())}, "
            f"Swing={int((wk_trades['trade_type'] == 'SWING').sum())}\n"
            f"• Net Pips: <b>{net_pips:+} pips</b> | Weekly Paper PnL: <b>${net_usd:+}</b>"
        )
        if send_telegram(msg_w):
            WEEKLY_REV_WM.write_text(wk_key)


def load_paper_ledger() -> pd.DataFrame:
    cols = [
        "signal_id", "grade", "trade_type", "cascade", "cycle_leg", "entry_model",
        "session_window", "direction", "entry_time_est", "entry_price", "stop_loss",
        "take_profit_1r", "take_profit_runner", "rr_planned", "status",
        "exit_time_est", "exit_price", "pips_result", "paper_pnl_usd"
    ]
    if PAPER_LOG_CSV.exists():
        df = pd.read_csv(PAPER_LOG_CSV, dtype={c: "object" for c in STRING_COLS})
    else:
        df = pd.DataFrame(columns=cols)
    for col in STRING_COLS:
        if col in df.columns:
            df[col] = df[col].astype("object")
    return df


def run_cycle():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    df_m1 = fetch_cloud_eurusd_m1()
    model = AdaptiveCascadeModel(min_rr=1.0, sl_buffer_pips=1.5)
    aligned = model.prepare(df_m1)

    dispatch_liquidity_maps(model, aligned)
    paper_df = load_paper_ledger()

    if WATERMARK_FILE.exists() and WATERMARK_FILE.read_text().strip():
        last_ts = pd.Timestamp(WATERMARK_FILE.read_text().strip())
        new_bars = aligned[aligned.index > last_ts]
    else:
        new_bars = aligned.iloc[-15:]

    spread = 0.00008
    risk_usd = 100.0

    for ts, row in new_bars.iterrows():
        hi, lo = float(row["high"]), float(row["low"])

        for idx in paper_df[paper_df["status"] == "OPEN"].index:
            direction = paper_df.loc[idx, "direction"]
            entry_px = float(paper_df.loc[idx, "entry_price"])
            sl = float(paper_df.loc[idx, "stop_loss"])
            tp = float(paper_df.loc[idx, "take_profit_runner"])
            exit_px, status = None, None

            if direction == "BUY":
                if lo <= sl:
                    exit_px, status = sl, "SL_HIT"
                elif hi >= tp:
                    exit_px, status = tp, "TP_HIT"
            else:
                if hi + spread >= sl:
                    exit_px, status = sl, "SL_HIT"
                elif lo + spread <= tp:
                    exit_px, status = tp, "TP_HIT"

            if status:
                pips = (exit_px - entry_px) * 10000 if direction == "BUY" else (entry_px - exit_px) * 10000
                sl_pips = abs(entry_px - sl) * 10000
                pnl = round(risk_usd * (pips / sl_pips), 2) if sl_pips > 0 else 0.0

                paper_df.loc[idx, ["status", "exit_time_est", "exit_price", "pips_result", "paper_pnl_usd"]] = [
                    status, str(ts), round(exit_px, 5), round(pips, 1), pnl
                ]
                icon = "✅" if status == "TP_HIT" else "❌"
                review_note = (
                    "Target liquidity pool cleared cleanly as projected by HTF draw."
                    if status == "TP_HIT"
                    else "Protected swing invalidated; loss capped at 1R risk guardrail."
                )
                send_telegram(
                    f"{icon} <b>TRADE SIGNAL FILL REVIEW — #{int(paper_df.loc[idx, 'signal_id'])} ({status})</b>\n"
                    f"• Style &amp; Grade: <b>{paper_df.loc[idx, 'trade_type']}</b> [Grade {html.escape(str(paper_df.loc[idx, 'grade']))}]\n"
                    f"• Filled @ <code>{entry_px}</code> → Closed @ <code>{round(exit_px, 5)}</code>\n"
                    f"• Outcome: <b>{round(pips, 1):+} pips (${pnl:+})</b>\n"
                    f"• <b>Post-Fill Review:</b> {review_note}"
                )

        for sig in model.evaluate_bar_all(ts, row):
            if sig.trade_type == "MICRO_SCALP":
                continue
            dup = paper_df[
                (paper_df["status"] == "OPEN")
                & (paper_df["trade_type"] == sig.trade_type)
                & (paper_df["direction"] == sig.direction)
            ]
            if not dup.empty:
                continue

            fill_px = round(sig.entry_price + spread, 5) if sig.direction == "BUY" else sig.entry_price
            risk_dist = abs(fill_px - sig.stop_loss)
            tp_1r = round(fill_px + risk_dist, 5) if sig.direction == "BUY" else round(fill_px - risk_dist, 5)
            sig_id = len(paper_df) + 1

            new_row = {
                "signal_id": sig_id, "grade": sig.grade, "trade_type": sig.trade_type,
                "cascade": sig.cascade, "cycle_leg": sig.cycle_leg, "entry_model": sig.entry_model,
                "session_window": sig.session_window, "direction": sig.direction,
                "entry_time_est": str(ts), "entry_price": fill_px, "stop_loss": sig.stop_loss,
                "take_profit_1r": tp_1r, "take_profit_runner": sig.take_profit,
                "rr_planned": sig.risk_reward, "status": "OPEN", "exit_time_est": "",
                "exit_price": np.nan, "pips_result": np.nan, "paper_pnl_usd": np.nan,
            }
            paper_df = pd.concat([paper_df, pd.DataFrame([new_row])], ignore_index=True)

            sl_pips = round(risk_dist * 10000, 1)
            tp_pips = round(abs(sig.take_profit - fill_px) * 10000, 1)
            val_checklist = (
                f"1) Confirm candle body closes {'above' if sig.direction == 'BUY' else 'below'} {sig.cascade.split('-')[2]} structure without deep wick rejection; "
                f"2) Verify spread &lt; 1.2 pips before order fill; "
                f"3) Setup invalidates immediately if price closes {'below' if sig.direction == 'BUY' else 'above'} <code>{sig.stop_loss}</code>."
            )
            send_telegram(
                f"🚨 <b>CONFIRMED SIGNAL #{sig_id} — [FINAL GRADE {html.escape(sig.grade)}]</b>\n"
                f"• Style: <b>{sig.trade_type}</b> ({sig.cascade}) | Session: <b>{sig.session_window}</b>\n"
                f"• Direction: <b>{sig.direction}</b> @ <code>{fill_px}</code> (Order Filled in Paper Ledger)\n"
                f"• Stop Loss: <code>{sig.stop_loss}</code> ({sl_pips} pips)\n"
                f"• TP1 (1.0R Lock): <code>{tp_1r}</code> | TP2 (ERL Target): <code>{sig.take_profit}</code> ({tp_pips} pips | <b>{sig.risk_reward}R</b>)\n\n"
                f"<b>🧠 Thought Process:</b>\n{html.escape(sig.thought_process)}\n\n"
                f"<b>✅ Set-Up Validation Parameters to Watch:</b>\n{val_checklist}"
            )

    if not new_bars.empty:
        WATERMARK_FILE.write_text(str(new_bars.index[-1]))
    paper_df.to_csv(PAPER_LOG_CSV, index=False)
    send_periodic_reviews(paper_df, aligned.index[-1])


if __name__ == "__main__":
    run_cycle()
