"""Sends one 'ENTRY CLOSED' message when a fresh trade signal should no longer be entered."""
import json
from pathlib import Path

import pandas as pd

STATE = Path(__file__).resolve().parent / "cloud_state" / "entry_watch.json"
LEDGER = STATE.parent / "paper_trade_log.csv"
MAX_MINUTES = 15   # entry window, counted from when the signal is first seen
MIN_RR = 1.5       # reward to TP2 versus risk to stop, from the current price
NEW_SIGNAL = 30    # ignore signals older than this when first seen (no backlog spam)


def _yahoo(symbol):
    import yfinance as yf
    df = yf.Ticker(f"{symbol}=X").history(period="1d", interval="1m")
    return df.rename(columns=str.lower)


def closed_reason(row, bars, age_min):
    sign = 1 if row["direction"] == "BUY" else -1
    sl, tp1, tp2 = float(row["stop_loss"]), float(row["tp1_1r"]), float(row["tp2_erl"])
    after = bars[bars.index > pd.Timestamp(row["entry_time_est"])]
    if not after.empty:
        worst = after["low"].min() if sign == 1 else after["high"].max()
        best = after["high"].max() if sign == 1 else after["low"].min()
        if (worst - sl) * sign <= 0:
            return "stop loss was hit"
        if (best - tp1) * sign >= 0:
            return "TP1 was already reached"
        px = float(after["close"].iloc[-1])
        risk, reward = (px - sl) * sign, (tp2 - px) * sign
        if risk > 0 and reward / risk < MIN_RR:
            return f"price moved too far (reward is now {max(reward, 0) / risk:.1f}x risk)"
    if age_min >= MAX_MINUTES:
        return f"the {MAX_MINUTES}-minute entry window ended"
    return None


def check(send_fn, fetch_fn=_yahoo):
    if not LEDGER.exists():
        return
    now = pd.Timestamp.now(tz="UTC")
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for _, row in pd.read_csv(LEDGER).tail(40).iterrows():
        key = f"{row['symbol']}|{row['entry_time_est']}|{row['direction']}"
        item = state.get(key)
        if item is None:
            if now - pd.Timestamp(row["entry_time_est"]) > pd.Timedelta(minutes=NEW_SIGNAL):
                continue
            item = state[key] = {"seen": now.isoformat(), "closed": False}
        if item["closed"]:
            continue
        try:
            bars = fetch_fn(row["symbol"])
        except Exception as exc:
            print(f"[ENTRY WATCH] {row['symbol']}: {type(exc).__name__}")
            bars = pd.DataFrame()
        age = (now - pd.Timestamp(item["seen"])).total_seconds() / 60
        reason = closed_reason(row, bars, age)
        if reason and send_fn(f"<b>ENTRY CLOSED: {row['symbol']} {row['direction']}</b>\n"
                              f"Signal at {row['entry_price']}: {reason}. Do not enter."):
            item["closed"] = True
    STATE.write_text(json.dumps(state, indent=1))
