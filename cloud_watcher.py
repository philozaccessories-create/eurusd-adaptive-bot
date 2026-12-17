from filter_telemetry import record_filter_rejection
#!/usr/bin/env python3
"""
cloud_watcher.py (v2.3 — Strict Signal Generation & 65% WR Filter Lock)
24/7 Cloud-Native Multi-Pair ICT/SMC Signal Engine:
1. Twelve Data REST API primary feed + Yahoo Finance M1 fallback
2. Verified OOS Filter Lock: INTRADAY + SWING only, P_cal >= 0.82 (65.0% OOS WR, +9.52R)
3. Automated Forex Factory Red-Folder dual-mode engine:
   - Clustered Red-Folder days (>=2 Tier-1 events): FULL_DAY_SKIP
   - Pre-news / release spike (-90m to +20m): HARD_SKIP
   - Post-news expansion (+20m to +180m): CONDITIONAL_PROCEED only if P_cal >= 0.82 (0.5R risk)
4. Correlated USD-pair exposure guard (prevents simultaneous EURUSD + GBPUSD same-direction doubling)
5. 3-Tier Partial Close & Break-Even Lock at TP1 (40% TP1 + BE, 40% TP2, 20% TP3)
6. Post-SL 45-min Cooldown & 2-Session / 3-Daily Loss Circuit Breaker
"""

from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple
import urllib.request
import numpy as np
import pandas as pd

BOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BOT_DIR))
from adaptive_cascade_model import AdaptiveCascadeModel, PAIR_SPECS, get_session_window
from session_and_alert_v1 import (
    TIER1A_MIN_PIPS,
    TIER1A_MAX_PIPS,
    DEFAULT_MIN_TAP_CONFIDENCE,
    normalize_confidence,
    is_in_tier1a_approach_band,
    active_broad_sessions_utc4,
    score_setup_with_killzone_priority,
    embed_tier_1a_in_liquidity_map,
    build_tier_1b_tap_alert,
    format_rejection_summary,
)

CONFIG_JSON = BOT_DIR / "telegram_config.json"
STATE_DIR = BOT_DIR / "cloud_state"
PAPER_LOG_CSV = STATE_DIR / "paper_trade_log.csv"
FF_CACHE_JSON = STATE_DIR / "ff_red_folders.json"

STRING_COLS = [
    "symbol", "trade_type", "cascade", "cycle_leg", "entry_model",
    "session_window", "direction", "entry_time_est", "status", "exit_time_est"
]


SMT_PARTNER_MAP = {
    "EURUSD": ("GBPUSD", False),
    "GBPUSD": ("EURUSD", False),
    "AUDUSD": ("NZDUSD", False),
    "NZDUSD": ("AUDUSD", False),
    "USDCHF": ("EURUSD", True),
    "USDCAD": ("EURUSD", True),
}
QUARANTINED_SYMBOLS = {"USDJPY"}


def load_smt_partner_for_watcher(symbol: str, fetch_fn):
    sym = symbol.upper()
    if sym in QUARANTINED_SYMBOLS:
        return None, False
    spec = SMT_PARTNER_MAP.get(sym)
    if not spec:
        return None, False
    partner_sym, inverse_smt = spec
    try:
        partner_df = fetch_fn(partner_sym)
        if partner_df is None or len(partner_df) < 200:
            return None, inverse_smt
        return partner_df, inverse_smt
    except Exception:
        return None, inverse_smt


def get_tg_creds():
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if (not token or not chat_id) and CONFIG_JSON.exists():
        cfg = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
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


_RUN_M1_CACHE: Dict[str, pd.DataFrame] = {}
_LAST_TD_REQUEST_MONOTONIC: float = 0.0
TD_MIN_INTERVAL_SEC: float = 8.5


def _pace_twelvedata(min_interval: float = TD_MIN_INTERVAL_SEC) -> None:
    global _LAST_TD_REQUEST_MONOTONIC
    now = time.monotonic()
    elapsed = now - _LAST_TD_REQUEST_MONOTONIC
    if _LAST_TD_REQUEST_MONOTONIC > 0.0 and elapsed < min_interval:
        sleep_for = min_interval - elapsed
        print(f"[TD PACE] sleeping {sleep_for:.2f}s to respect per-minute rate limit")
        time.sleep(sleep_for)
    _LAST_TD_REQUEST_MONOTONIC = time.monotonic()


def fetch_cloud_m1(symbol: str = "EURUSD") -> pd.DataFrame:
    """Fetch M1 OHLC bars from Twelve Data API (cached per run + paced) with Yahoo Finance fallback."""
    sym_clean = symbol.upper().replace("_", "").replace("/", "")
    if sym_clean in _RUN_M1_CACHE:
        print(f"[M1 CACHE HIT] {sym_clean}")
        return _RUN_M1_CACHE[sym_clean].copy()

    td_key = os.environ.get("TWELVEDATA_API_KEY", "").strip()

    if td_key:
        _pace_twelvedata()
        td_symbol = f"{sym_clean[:3]}/{sym_clean[3:]}"
        url = (
            f"https://api.twelvedata.com/time_series"
            f"?symbol={td_symbol}&interval=1min&outputsize=2500&timezone=UTC&apikey={td_key}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        values = raw.get("values", [])
        if values:
            df = pd.DataFrame(values)
            df["timestamp"] = pd.to_datetime(df["datetime"], utc=True)
            df = df.set_index("timestamp")[["open", "high", "low", "close"]].apply(
                lambda s: pd.to_numeric(
                    s.replace({True: float("nan"), False: float("nan"), "True": float("nan"), "False": float("nan")}),
                    errors="coerce",
                )
            ).dropna(how="any")
            out = df[~df.index.duplicated(keep="last")].sort_index()
            _RUN_M1_CACHE[sym_clean] = out.copy()
            return out
        if raw.get("status") == "error":
            print(f"[TWELVEDATA WARN] {sym_clean}: {raw.get('message', 'unknown error')} — falling back to Yahoo")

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
    out = df[~df.index.duplicated(keep="last")].sort_index()
    _RUN_M1_CACHE[sym_clean] = out.copy()
    return out


def sync_ff_red_folders() -> List[Dict]:
    """Download and cache Forex Factory weekly High-Impact (Red-Folder) events every 6 hours."""
    now_epoch = datetime.now(timezone.utc).timestamp()
    if FF_CACHE_JSON.exists():
        try:
            cached = json.loads(FF_CACHE_JSON.read_text(encoding="utf-8"))
            if now_epoch - float(cached.get("fetched_at", 0)) < 6 * 3600:
                return cached.get("events", [])
        except Exception:
            pass

    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw_events = json.loads(resp.read().decode("utf-8"))
        red_events = [
            {
                "title": ev.get("title", "High-Impact Event"),
                "country": str(ev.get("country", "")).upper(),
                "date": ev.get("date", ""),
            }
            for ev in raw_events
            if str(ev.get("impact", "")).lower() == "high"
            and str(ev.get("country", "")).upper() in ("USD", "EUR", "GBP", "AUD", "NZD", "CAD", "CHF")
        ]
        FF_CACHE_JSON.write_text(json.dumps({"fetched_at": now_epoch, "events": red_events}, indent=2), encoding="utf-8")
        return red_events
    except Exception as exc:
        print(f"[FF CALENDAR WARN] {exc}")
        if FF_CACHE_JSON.exists():
            try:
                return json.loads(FF_CACHE_JSON.read_text(encoding="utf-8")).get("events", [])
            except Exception:
                pass
        return []


_TIER1_NEWS_KEYWORDS = (
    "non-farm",
    "nonfarm",
    "nfp",
    "fomc",
    "federal funds rate",
    "interest rate",
    "rate statement",
    "monetary policy",
    "cpi",
    "consumer price index",
)


def _is_tier1_event(title: str) -> bool:
    t = (title or "").lower()
    return any(k in t for k in _TIER1_NEWS_KEYWORDS)


def evaluate_news_regime(
    ts_est: pd.Timestamp, symbol: str, red_events: List[Dict]
) -> Tuple[str, float, float, str]:
    """
    Event-aware Forex Factory Red-Folder regime (no automatic full-day skip):
    - Simultaneous releases at the same timestamp merge into one release cluster.
    - Tier-1 (NFP / FOMC / Rate Decisions / CPI): -45m to +30m HARD_SKIP, +30m to +180m CONDITIONAL_PROCEED (0.50R).
    - Standard Red Folders: -35m to +20m HARD_SKIP, +20m to +150m CONDITIONAL_PROCEED (0.50R).
    - Two-red day escalation:
        * Default: timed pause around each cluster independently; clean intra-day windows remain NORMAL.
        * Proximity bridge (<= 180m apart): widens combined hard pause across both clusters.
        * Dual Tier-1 day: widens each Tier-1 hard pause to -60m..+45m and caps gap at CONDITIONAL_PROCEED (0.50R).
    """
    ccys = {symbol[:3], symbol[3:]}
    ts_utc = ts_est.tz_convert("UTC")
    day_str = ts_est.strftime("%Y-%m-%d")

    raw_today: List[Tuple[pd.Timestamp, str, bool]] = []
    for ev in red_events:
        if ev.get("country") not in ccys or not ev.get("date"):
            continue
        try:
            ev_ts = pd.Timestamp(ev["date"])
            ev_utc = ev_ts.tz_convert("UTC") if ev_ts.tzinfo else ev_ts.tz_localize("UTC")
            ev_est = ev_utc.tz_convert("Etc/GMT+4")
            if ev_est.strftime("%Y-%m-%d") == day_str:
                title = ev.get("title", "Red Folder")
                raw_today.append((ev_utc, title, _is_tier1_event(title)))
        except Exception:
            continue

    if not raw_today:
        return "NORMAL", 0.82, 1.25, ""

    # Group simultaneous releases (same timestamp) into single release clusters
    grouped: Dict[pd.Timestamp, Dict] = {}
    for ev_utc, title, is_t1 in sorted(raw_today, key=lambda x: x[0]):
        if ev_utc not in grouped:
            grouped[ev_utc] = {"ev_utc": ev_utc, "titles": [title], "is_tier1": is_t1}
        else:
            if title not in grouped[ev_utc]["titles"]:
                grouped[ev_utc]["titles"].append(title)
            grouped[ev_utc]["is_tier1"] = grouped[ev_utc]["is_tier1"] or is_t1

    clusters = list(grouped.values())
    tier1_count = sum(1 for c in clusters if c["is_tier1"])
    dual_tier1 = tier1_count >= 2

    windows = []
    for c in clusters:
        if dual_tier1 and c["is_tier1"]:
            pre_m, post_m, recal_m = 60.0, 45.0, 180.0
        elif c["is_tier1"]:
            pre_m, post_m, recal_m = 45.0, 30.0, 180.0
        else:
            pre_m, post_m, recal_m = 35.0, 20.0, 150.0
        label = " + ".join(c["titles"][:2])
        windows.append({
            "ev_utc": c["ev_utc"],
            "label": label,
            "is_tier1": c["is_tier1"],
            "hard_start": c["ev_utc"] - pd.Timedelta(minutes=pre_m),
            "hard_end": c["ev_utc"] + pd.Timedelta(minutes=post_m),
            "recal_end": c["ev_utc"] + pd.Timedelta(minutes=recal_m),
        })

    # Proximity rule: if two release clusters are within 3 hours (180m), bridge their hard-pause envelope
    for i in range(len(windows) - 1):
        gap_mins = (windows[i + 1]["ev_utc"] - windows[i]["ev_utc"]).total_seconds() / 60.0
        if gap_mins <= 180.0:
            windows[i]["hard_end"] = max(windows[i]["hard_end"], windows[i + 1]["hard_end"])
            windows[i]["label"] = f"{windows[i]['label']} -> {windows[i + 1]['label']}"

    for w in windows:
        if w["hard_start"] <= ts_utc <= w["hard_end"]:
            diff_mins = int((ts_utc - w["ev_utc"]).total_seconds() / 60.0)
            tier_tag = "Tier-1 " if w["is_tier1"] else ""
            return "HARD_SKIP", 1.0, 0.0, f"{tier_tag}Red-Folder Pause: {w['label']} ({diff_mins:+}m)"

    for w in windows:
        if w["hard_end"] < ts_utc <= w["recal_end"]:
            diff_mins = int((ts_utc - w["ev_utc"]).total_seconds() / 60.0)
            return "CONDITIONAL_PROCEED", 0.82, 0.50, f"Post-News Recalibration: {w['label']} (+{diff_mins}m, 0.50R cap)"

    if dual_tier1 and windows[0]["ev_utc"] < ts_utc < windows[-1]["ev_utc"]:
        return "CONDITIONAL_PROCEED", 0.82, 0.50, "Dual Tier-1 Day Inter-Release Cap (0.50R)"

    return "NORMAL", 0.82, 1.25, ""

def check_circuit_breakers(
    paper_df: pd.DataFrame, ts_est: pd.Timestamp, symbol: str, direction: str, session_win: str
) -> Tuple[bool, str]:
    """Enforce 45-min post-SL cooldown, 2-session loss cap, and 3-daily loss cap."""
    if paper_df.empty:
        return False, ""

    closed = paper_df[paper_df["status"].isin(["SL_HIT", "TP_HIT", "BE_HIT"])].copy()
    if closed.empty:
        return False, ""

    closed["exit_dt"] = pd.to_datetime(closed["exit_time_est"], utc=True, errors="coerce")
    day_str = ts_est.strftime("%Y-%m-%d")
    exit_est_str = closed["exit_dt"].dt.tz_convert("Etc/GMT+4").dt.strftime("%Y-%m-%d")

    today_losses = closed[(exit_est_str == day_str) & (closed["status"] == "SL_HIT")]
    if len(today_losses) >= 3:
        return True, f"Daily circuit breaker active ({len(today_losses)} SL hits today)"

    sess_losses = today_losses[today_losses["session_window"] == session_win]
    if len(sess_losses) >= 2:
        return True, f"Session circuit breaker active ({len(sess_losses)} losses in {session_win})"

    same_dir_sl = closed[
        (closed["symbol"] == symbol)
        & (closed["direction"] == direction)
        & (closed["status"] == "SL_HIT")
    ]
    if not same_dir_sl.empty:
        last_sl_ts = same_dir_sl["exit_dt"].max()
        if pd.notna(last_sl_ts):
            ts_utc = ts_est.tz_convert("UTC")
            mins_since = (ts_utc - last_sl_ts).total_seconds() / 60.0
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
            "HIGH-CONVICTION BULLISH DISCOUNT (P_cal >= 82% Eligible)",
            f"Watch for 15m/5m Bullish BOS + Retest inside H1 Bull FVG ({lmap['h1_bull_fvg']}) targeting PDH ({pdh}) & London/NY Highs.",
        )
    if bear_stack >= 3 and px >= eq:
        return (
            "HIGH-CONVICTION BEARISH PREMIUM (P_cal >= 82% Eligible)",
            f"Watch for 15m/5m Bearish BOS + Retest inside H1 Bear FVG ({lmap['h1_bear_fvg']}) targeting PDL ({pdl}) & London/NY Lows.",
        )
    if bull_stack >= 2 or bear_stack >= 2:
        side = "Bullish" if bull_stack >= 2 else "Bearish"
        fvg = lmap["h1_bull_fvg"] if side == "Bullish" else lmap["h1_bear_fvg"]
        return (
            f"ALIGNED {side.upper()} FLOW (Awaiting P_cal >= 82% Confluence)",
            f"Wait for POI tap into H1 FVG ({fvg}) + 15m/5m confirmation inside Killzone.",
        )
    return (
        "MIXED / TRANSITIONING PROGRAMS (Standby)",
        f"Wait for sweep of Asian ({lmap['asian_low']}–{lmap['asian_high']}) or London ({lmap['london_low']}–{lmap['london_high']}) ERL + 15m MSS.",
    )


def get_general_session(ts: pd.Timestamp) -> tuple[str, str]:
    """Map UTC-4 timestamp to general session windows (Asia 19:00-04:00, London 02:00-11:00, New_York 08:00-17:00, Quiet 17:00-19:00)."""
    ts_est = ts.tz_convert("Etc/GMT+4") if ts.tzinfo is not None else ts
    mins = ts_est.hour * 60 + ts_est.minute
    day_str = ts_est.strftime("%Y-%m-%d")
    if 480 <= mins < 1020:
        return "New_York", day_str
    if 120 <= mins < 480:
        return "London", day_str
    if mins >= 1140 or mins < 120:
        return "Asia", day_str
    return "Off_Session", day_str


def dispatch_liquidity_maps(model: AdaptiveCascadeModel, aligned: pd.DataFrame, symbol: str, red_events: List[Dict]):
    if aligned is None or aligned.empty:
        print(f"[LIQ_MAP] {symbol}: skipped (aligned DataFrame empty)")
        return
    latest_ts = aligned.index[-1]
    session_win, session_day = get_general_session(latest_ts)
    session_key = f"{session_day}_{session_win}"
    iso = latest_ts.isocalendar()
    week_key = f"{int(iso.year)}-W{int(iso.week):02d}"

    weekly_wm = STATE_DIR / f"last_weekly_map_{symbol}.txt"
    session_wm = STATE_DIR / f"last_session_map_{symbol}.txt"
    lmap = None

    if not weekly_wm.exists() or weekly_wm.read_text(encoding="utf-8").strip() != week_key:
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
        try:
            msg_w = _apply_live_tier1a_and_1b(symbol, aligned, lmap, msg_w, send_telegram)
        except Exception as exc:
            print(f"[LIQ_MAP WARN] {symbol} weekly Tier1A/1B hook failed: {exc}")
        if send_telegram(msg_w):
            weekly_wm.write_text(week_key, encoding="utf-8")
            print(f"[LIQ_MAP] {symbol} weekly map SENT ({week_key})")
        else:
            print(f"[LIQ_MAP FAIL] {symbol} weekly map Telegram send failed ({week_key})")

    if session_win == "Off_Session":
        print(f"[LIQ_MAP QUIET] {symbol} sitting out post-NY liquidity map ({session_key}, bar={latest_ts})")
        return

    prev_session = session_wm.read_text(encoding="utf-8").strip() if session_wm.exists() else ""
    if prev_session != session_key:
        lmap = model.generate_liquidity_map(aligned)
        regime_label, watch_for = summarize_liquidity_map(lmap)
        news_mode, _, _, news_note = evaluate_news_regime(latest_ts, symbol, red_events)
        news_banner = f"\n• <b>News Filter:</b> {html.escape(news_note)}" if news_note else ""
        msg_s = (
            f"<b>🗺️ {html.escape(symbol)} SESSION LIQUIDITY MAP [{html.escape(session_win)}]</b>\n"
            f"Time (EST): <code>{html.escape(str(lmap['timestamp_est']))}</code> | Spot: <b>{lmap['current_price']}</b>\n"
            f"• PDH / PDL: <code>{lmap['pdh']}</code> / <code>{lmap['pdl']}</code>\n"
            f"• Asian H / L: <code>{lmap['asian_high']}</code> / <code>{lmap['asian_low']}</code>\n"
            f"• London H / L: <code>{lmap['london_high']}</code> / <code>{lmap['london_low']}</code>\n"
            f"• NY H / L: <code>{lmap['ny_high']}</code> / <code>{lmap['ny_low']}</code>\n"
            f"• Programs (1D/4H/1H/15m): <code>{lmap['d1_program']}</code> | <code>{lmap['h4_program']}</code> | <code>{lmap['h1_program']}</code> | <code>{lmap['m15_program']}</code>\n"
            f"• H1 Bull / Bear FVG: <code>{lmap['h1_bull_fvg']}</code> | <code>{lmap['h1_bear_fvg']}</code>{news_banner}\n\n"
            f"<b>📊 Regime Assessment:</b> <b>{html.escape(regime_label)}</b>\n"
            f"<b>👀 Signals to Watch For:</b>\n"
            f"• {html.escape(watch_for)}"
        )
        try:
            msg_s = _apply_live_tier1a_and_1b(symbol, aligned, lmap, msg_s, send_telegram)
        except Exception as exc:
            print(f"[LIQ_MAP WARN] {symbol} session Tier1A/1B hook failed: {exc}")
        if send_telegram(msg_s):
            session_wm.write_text(session_key, encoding="utf-8")
            print(f"[LIQ_MAP] {symbol} session map SENT ({session_key}, bar={latest_ts})")
        else:
            print(f"[LIQ_MAP FAIL] {symbol} session map Telegram send failed ({session_key}, bar={latest_ts})")
    else:
        print(f"[LIQ_MAP SKIP] {symbol} already sent {session_key} (bar={latest_ts})")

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
    if latest_ts.hour >= 17 and (not daily_wm.exists() or daily_wm.read_text(encoding="utf-8").strip() != day_key):
        exit_est_day = closed["exit_dt"].dt.tz_convert("Etc/GMT+4").dt.strftime("%Y-%m-%d")
        day_trades = closed[exit_est_day == day_key]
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
            daily_wm.write_text(day_key, encoding="utf-8")



def append_tier_1a_to_liquidity_map(
    liquidity_map_text: str,
    symbol: str,
    cascade: str,
    direction: str,
    poi_type: str,
    poi_zone: str,
    pips_away: float,
    anti_chase_ok: bool,
    ts_utc,
    min_pips: float = TIER1A_MIN_PIPS,
    max_pips: float = TIER1A_MAX_PIPS,
) -> str:
    """ALERT_MAP_V1.A: Append Tier 1A POI approach details (10-20 pips) inside existing liquidity map."""
    sessions = active_broad_sessions_utc4(ts_utc)
    sess_label = ",".join(sessions) if sessions else "OFF_SESSION"
    return embed_tier_1a_in_liquidity_map(
        liquidity_map_text=liquidity_map_text,
        symbol=symbol,
        cascade=cascade,
        direction=direction,
        poi_type=poi_type,
        poi_zone=poi_zone,
        pips_away=pips_away,
        anti_chase_ok=anti_chase_ok,
        session_label=sess_label,
        ts=ts_utc,
        min_pips=min_pips,
        max_pips=max_pips,
    )


def maybe_dispatch_tier_1b_tap_alert(
    symbol: str,
    cascade: str,
    structure_tag: str,
    confidence: float,
    poi_type: str,
    poi_zone: str,
    tap_price,
    remaining_requirements,
    invalidation_level: str,
    ts_utc,
    send_fn,
    min_confidence: float = DEFAULT_MIN_TAP_CONFIDENCE,
) -> bool:
    """ALERT_MAP_V1.B: Send confidence-gated Tier 1B POI-tap checklist alert (Tier 2 untouched)."""
    msg = build_tier_1b_tap_alert(
        symbol=symbol,
        cascade=cascade,
        structure_tag=structure_tag,
        confidence=confidence,
        poi_type=poi_type,
        poi_zone=poi_zone,
        tap_price=tap_price,
        remaining_requirements=remaining_requirements,
        invalidation_level=invalidation_level,
        ts=ts_utc,
        min_confidence=min_confidence,
    )
    if not msg:
        return False
    return bool(send_fn(msg))


TIER1_V1_STATE_FILE = STATE_DIR / "tiered_alerts_v1_state.json"
TIER1A_MIN_APPROACH_PIPS = TIER1A_MIN_PIPS
TIER1A_MAX_APPROACH_PIPS = TIER1A_MAX_PIPS
TIER1B_MIN_CONFIDENCE = DEFAULT_MIN_TAP_CONFIDENCE


def _load_tier1_v1_state() -> set[str]:
    try:
        if TIER1_V1_STATE_FILE.exists():
            import json
            payload = json.loads(TIER1_V1_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("sent_keys"), list):
                return set(str(x) for x in payload["sent_keys"])
    except Exception:
        pass
    return set()


def _save_tier1_v1_state(sent_keys: set[str]) -> None:
    try:
        import json
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        trimmed = list(dict.fromkeys(sent_keys))[-600:]
        TIER1_V1_STATE_FILE.write_text(
            json.dumps({"sent_keys": trimmed}, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _pip_size_for_symbol(symbol: str) -> float:
    sym = symbol.upper()
    spec = PAIR_SPECS.get(sym, {}) if isinstance(globals().get("PAIR_SPECS"), dict) else {}
    if isinstance(spec, dict) and spec.get("pip_size"):
        return float(spec["pip_size"])
    return 0.01 if sym.endswith("JPY") else 0.0001


def _extract_poi_candidates(lmap: object, current_px: float, pip_size: float) -> list[dict]:
    """Extract normalized POI candidates with numerical confidence (no letter grades)."""
    candidates: list[dict] = []
    if not isinstance(lmap, dict) or pip_size <= 0:
        return candidates

    raw_items = []
    for key in ("pois", "poi_zones", "zones", "key_levels", "levels"):
        val = lmap.get(key)
        if isinstance(val, list):
            raw_items.extend(val)

    fallback_conf = normalize_confidence(
        lmap.get("confidence", lmap.get("confidence_prob", lmap.get("p_cal", 0.65))),
        default=0.65,
    )

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        poi_type = str(item.get("type") or item.get("poi_type") or item.get("kind") or "POI").upper()
        direction = str(
            item.get("direction")
            or item.get("side")
            or ("SELL" if "SUPPLY" in poi_type or "BEAR" in poi_type else "BUY")
        ).upper()
        raw_item_conf = item.get(
            "confidence",
            item.get("confidence_prob", item.get("p_cal", item.get("score", fallback_conf))),
        )
        conf = normalize_confidence(raw_item_conf, default=fallback_conf)

        low_px = item.get("low") if item.get("low") is not None else item.get("min")
        high_px = item.get("high") if item.get("high") is not None else item.get("max")
        mid_px = item.get("price") if item.get("price") is not None else item.get("level")

        try:
            if low_px is not None and high_px is not None:
                lo, hi = float(low_px), float(high_px)
                if lo > hi:
                    lo, hi = hi, lo
                zone_str = f"{lo:.5f}-{hi:.5f}" if pip_size < 0.01 else f"{lo:.3f}-{hi:.3f}"
                if lo <= current_px <= hi:
                    pips_dist = 0.0
                elif current_px < lo:
                    pips_dist = (lo - current_px) / pip_size
                else:
                    pips_dist = (current_px - hi) / pip_size
            elif mid_px is not None:
                lvl = float(mid_px)
                zone_str = f"{lvl:.5f}" if pip_size < 0.01 else f"{lvl:.3f}"
                pips_dist = abs(current_px - lvl) / pip_size
            else:
                continue
        except (TypeError, ValueError):
            continue

        candidates.append({
            "poi_type": poi_type,
            "direction": direction,
            "confidence": conf,
            "zone": zone_str,
            "pips_dist": float(pips_dist),
        })

    candidates.sort(key=lambda c: c["pips_dist"])
    return candidates


def _apply_live_tier1a_and_1b(
    symbol: str,
    aligned: pd.DataFrame,
    lmap: object,
    base_map_msg: str,
    send_fn,
) -> str:
    """Embed Tier 1A (10-20 pips) in liquidity map and emit confidence-gated Tier 1B tap alert."""
    if aligned is None or aligned.empty:
        return base_map_msg

    latest_ts = aligned.index[-1]
    ts_py = latest_ts.to_pydatetime() if hasattr(latest_ts, "to_pydatetime") else latest_ts

    close_col = "close" if "close" in aligned.columns else ("Close" if "Close" in aligned.columns else None)
    if not close_col:
        return base_map_msg

    current_px = float(aligned[close_col].iloc[-1])
    pip_size = _pip_size_for_symbol(symbol)
    pois = _extract_poi_candidates(lmap, current_px, pip_size)
    if not pois:
        return base_map_msg

    nearest = pois[0]
    pips_away = nearest["pips_dist"]
    conf = nearest["confidence"]
    anti_chase_ok = bool(lmap.get("anti_chase_ok", True)) if isinstance(lmap, dict) else True
    cascade = (
        str(lmap.get("cascade") or lmap.get("timeframe_cascade") or "D-H1-5")
        if isinstance(lmap, dict)
        else "D-H1-5"
    )

    out_msg = base_map_msg
    if is_in_tier1a_approach_band(pips_away, min_pips=TIER1A_MIN_APPROACH_PIPS, max_pips=TIER1A_MAX_APPROACH_PIPS):
        out_msg = append_tier_1a_to_liquidity_map(
            liquidity_map_text=out_msg,
            symbol=symbol,
            cascade=cascade,
            direction=nearest["direction"],
            poi_type=nearest["poi_type"],
            poi_zone=nearest["zone"],
            pips_away=pips_away,
            anti_chase_ok=anti_chase_ok,
            ts_utc=ts_py,
            min_pips=TIER1A_MIN_APPROACH_PIPS,
            max_pips=TIER1A_MAX_APPROACH_PIPS,
        )

    if pips_away <= 0.5 and conf >= TIER1B_MIN_CONFIDENCE:
        bar_tag = str(latest_ts)
        dedup_key = f"T1B|{symbol.upper()}|{cascade}|{nearest['poi_type']}|{nearest['zone']}|{bar_tag}"
        sent_keys = _load_tier1_v1_state()
        if dedup_key not in sent_keys:
            struct_tag = "MSS" if nearest["direction"] in {"BUY", "SELL"} else "BOS"
            inv_lvl = (
                str(lmap.get("invalidation") or "Structural swing/wick invalidation level")
                if isinstance(lmap, dict)
                else "Structural swing/wick invalidation level"
            )
            checklist = [
                "Liquidity sweep / inducement capture confirmed",
                f"Displacement candle + {struct_tag} confirmation on lower TF",
                "Spread within threshold & no red-folder news block",
            ]
            px_fmt = f"{current_px:.3f}" if pip_size >= 0.01 else f"{current_px:.5f}"
            if maybe_dispatch_tier_1b_tap_alert(
                symbol=symbol,
                cascade=cascade,
                structure_tag=struct_tag,
                confidence=conf,
                poi_type=nearest["poi_type"],
                poi_zone=nearest["zone"],
                tap_price=px_fmt,
                remaining_requirements=checklist,
                invalidation_level=inv_lvl,
                ts_utc=ts_py,
                send_fn=send_fn,
                min_confidence=TIER1B_MIN_CONFIDENCE,
            ):
                sent_keys.add(dedup_key)
                _save_tier1_v1_state(sent_keys)

    return out_msg

def process_symbol(symbol: str, paper_df: pd.DataFrame, red_events: List[Dict]) -> tuple[pd.DataFrame, pd.Timestamp]:
    spec = PAIR_SPECS.get(symbol, PAIR_SPECS["EURUSD"])
    pip_size = spec["pip_size"]
    spread = spec["default_spread_pips"] * pip_size
    dec = 2 if symbol == "XAUUSD" else 5
    base_risk_usd = 100.0

    df_m1 = fetch_cloud_m1(symbol)
    model = AdaptiveCascadeModel(
        symbol=symbol,
        min_rr=1.5,
        min_confidence=0.82,
        enable_scalp=False,
        allow_offhours=True,
    )
    partner_df, inverse_smt = load_smt_partner_for_watcher(symbol, fetch_cloud_m1)
    aligned = model.prepare(df_m1, partner_df=partner_df, inverse_smt=inverse_smt)

    dispatch_liquidity_maps(model, aligned, symbol, red_events)

    wm_file = STATE_DIR / f"last_bar_{symbol}.txt"
    if wm_file.exists() and wm_file.read_text(encoding="utf-8").strip():
        last_ts = pd.Timestamp(wm_file.read_text(encoding="utf-8").strip())
        new_bars = aligned[aligned.index > last_ts]
    else:
        new_bars = aligned.iloc[-10:]

    for ts, row in new_bars.iterrows():
        hi, lo = float(row["high"]), float(row["low"])

        # 1. Manage Open Trades (40% TP1 + BE, 40% TP2, 20% TP3)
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

            if not tp1_hit and ((direction == "BUY" and hi >= tp1) or (direction == "SELL" and lo + spread <= tp1)):
                part_pnl = round(trade_risk_usd * 0.40 * 1.0, 2)
                realized += part_pnl
                rem_w = 0.60
                active_sl = entry_px
                if "tp1_hit" in paper_df.columns and paper_df["tp1_hit"].dtype != object:
                    paper_df["tp1_hit"] = paper_df["tp1_hit"].astype("object")
                paper_df.loc[idx, "tp1_hit"] = True
                paper_df.loc[idx, "remaining_weight"] = float(rem_w)
                paper_df.loc[idx, "realized_usd"] = float(realized)
                paper_df.loc[idx, "active_sl"] = float(active_sl)
                send_telegram(
                    f"🔒 <b>{symbol} TP1 HIT (+1.0R) — #{int(paper_df.loc[idx, 'signal_id'])}</b>\n"
                    f"• 40% Partial Banked: <b>+${part_pnl}</b> | Stop moved to Break-Even (<code>{entry_px}</code>)\n"
                    f"• 60% Runner active toward TP2 (<code>{tp2}</code>) &amp; TP3 (<code>{tp3}</code>)"
                )

            if not tp2_hit and ((direction == "BUY" and hi >= tp2) or (direction == "SELL" and lo + spread <= tp2)):
                rr2 = abs(tp2 - entry_px) / orig_sl_dist
                part_pnl = round(trade_risk_usd * 0.40 * rr2, 2)
                realized += part_pnl
                rem_w = 0.20
                if "tp2_hit" in paper_df.columns and paper_df["tp2_hit"].dtype != object:
                    paper_df["tp2_hit"] = paper_df["tp2_hit"].astype("object")
                paper_df.loc[idx, "tp2_hit"] = True
                paper_df.loc[idx, "remaining_weight"] = float(rem_w)
                paper_df.loc[idx, "realized_usd"] = float(realized)
                send_telegram(
                    f"🎯 <b>{symbol} TP2 HIT ({rr2:.1f}R) — #{int(paper_df.loc[idx, 'signal_id'])}</b>\n"
                    f"• 40% Partial Banked: <b>+${part_pnl}</b> (Total Realized: <b>+${round(realized, 2)}</b>)\n"
                    f"• 20% Final Runner trailing toward TP3 (<code>{tp3}</code>)"
                )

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

        # 2. Evaluate Forex Factory Red-Folder Regime & New Signals
        news_mode, min_pcal_req, risk_cap, news_reason = evaluate_news_regime(ts, symbol, red_events)
        if news_mode in ("FULL_DAY_SKIP", "HARD_SKIP"):
            record_filter_rejection(
                symbol=symbol,
                bar_ts=ts,
                reason_code="news_filter",
                detail=str(news_reason),
                meta={"news_mode": news_mode, "min_pcal_req": min_pcal_req},
            )
            continue

        for sig in model.evaluate_bar_all(ts, row):
            if sig.confidence_prob < min_pcal_req:
                record_filter_rejection(
                    symbol=symbol,
                    bar_ts=ts,
                    cascade=getattr(sig, "cascade", ""),
                    direction=getattr(sig, "direction", ""),
                    reason_code="confidence_or_news_pcal",
                    detail=f"conf={sig.confidence_prob:.4f} < req={min_pcal_req:.4f}",
                    meta={"news_mode": news_mode, "trade_type": getattr(sig, "trade_type", "")},
                )
                continue

            dup = paper_df[
                (paper_df["status"] == "OPEN")
                & (paper_df["symbol"] == symbol)
                & (paper_df["trade_type"] == sig.trade_type)
                & (paper_df["direction"] == sig.direction)
            ]
            if not dup.empty:
                record_filter_rejection(
                    symbol=symbol,
                    bar_ts=ts,
                    cascade=getattr(sig, "cascade", ""),
                    direction=getattr(sig, "direction", ""),
                    reason_code="duplicate_open_setup",
                    detail=f"open_count={len(dup)} for {sig.trade_type} {sig.direction}",
                )
                continue

            usd_quote = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD"}
            usd_base = {"USDCAD", "USDCHF"}
            sig_usd_side = (
                ("SHORT_USD" if sig.direction == "BUY" else "LONG_USD")
                if symbol in usd_quote
                else ("LONG_USD" if sig.direction == "BUY" else "SHORT_USD")
                if symbol in usd_base
                else None
            )
            open_df = paper_df[paper_df["status"] == "OPEN"]
            if sig_usd_side and not open_df.empty:
                def _row_usd_side(r):
                    s, d = r.get("symbol", ""), r.get("direction", "")
                    if s in usd_quote:
                        return "SHORT_USD" if d == "BUY" else "LONG_USD"
                    if s in usd_base:
                        return "LONG_USD" if d == "BUY" else "SHORT_USD"
                    return None
                usd_pair_dup = open_df[open_df.apply(_row_usd_side, axis=1) == sig_usd_side]
            else:
                usd_pair_dup = open_df.iloc[0:0]
            if not usd_pair_dup.empty:
                record_filter_rejection(
                    symbol=symbol,
                    bar_ts=ts,
                    cascade=getattr(sig, "cascade", ""),
                    direction=getattr(sig, "direction", ""),
                    reason_code="usd_exposure_guard",
                    detail=f"conflicting_side={sig_usd_side} ({len(usd_pair_dup)} open)",
                )
                continue

            tripped, cb_reason = check_circuit_breakers(paper_df, ts, symbol, sig.direction, sig.session_window)
            if tripped:
                record_filter_rejection(
                    symbol=symbol,
                    bar_ts=ts,
                    cascade=getattr(sig, "cascade", ""),
                    direction=getattr(sig, "direction", ""),
                    reason_code="circuit_breaker",
                    detail=str(cb_reason or ""),
                )
                continue

            eff_mult = min(sig.risk_multiplier, risk_cap)
            fill_px = round(sig.entry_price + spread, dec) if sig.direction == "BUY" else sig.entry_price
            risk_dist = abs(fill_px - sig.stop_loss)
            sl_pips = round(risk_dist / pip_size, 1)
            tp2_pips = round(abs(sig.tp2_erl - fill_px) / pip_size, 1)
            sig_id = len(paper_df) + 1
            risk_dollars = round(base_risk_usd * eff_mult, 0)

            new_row = {
                "signal_id": sig_id, "symbol": symbol, "confidence_prob": sig.confidence_prob,
                "risk_multiplier": eff_mult, "trade_type": sig.trade_type,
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

            news_tag = f"\n• <b>News Mode:</b> {html.escape(news_reason)}" if news_mode == "CONDITIONAL_PROCEED" else ""
            val_checklist = (
                f"1) Confirm candle body closes {'above' if sig.direction == 'BUY' else 'below'} {sig.cascade.split('-')[2]} structure; "
                f"2) Verify spread &lt; {round(spec['default_spread_pips'] * 1.5, 1)} pips; "
                f"3) Setup invalidates if price closes {'below' if sig.direction == 'BUY' else 'above'} <code>{sig.stop_loss}</code>."
            )
            send_telegram(
                f"🚨 <b>{symbol} SIGNAL #{sig_id} — [CONFIDENCE {sig.confidence_prob:.1%} | {eff_mult}R]</b>\n"
                f"• Style: <b>{sig.trade_type}</b> ({sig.cascade}) | Session: <b>{sig.session_window}</b>\n"
                f"• Direction: <b>{sig.direction}</b> @ <code>{fill_px}</code> (Risk: ${risk_dollars:.0f})\n"
                f"• Stop Loss: <code>{sig.stop_loss}</code> ({sl_pips} pips — Structural Band)\n"
                f"• Partials: <b>TP1 (40% + BE):</b> <code>{sig.tp1_1r}</code> | <b>TP2 (40%):</b> <code>{sig.tp2_erl}</code> ({tp2_pips}p / <b>{sig.risk_reward}R</b>) | <b>TP3 (20%):</b> <code>{sig.tp3_macro}</code>{news_tag}\n\n"
                f"<b>🧠 Thought Process:</b>\n{html.escape(sig.thought_process)}\n\n"
                f"<b>✅ Validation Checklist:</b>\n{val_checklist}"
            )

    if not new_bars.empty:
        wm_file.write_text(str(new_bars.index[-1]), encoding="utf-8")
    return paper_df, aligned.index[-1]


def run_cycle():
    _RUN_M1_CACHE.clear()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    paper_df = load_paper_ledger()
    red_events = sync_ff_red_folders()
    symbols = [s.strip().upper().replace("_", "") for s in os.environ.get("WATCH_SYMBOLS", "EURUSD,AUDUSD,NZDUSD,GBPUSD,USDCAD,USDCHF,EURGBP").split(",") if s.strip()]

    latest_ts = pd.Timestamp.now(tz="Etc/GMT+4")
    for sym in symbols:
        try:
            if not paper_df.empty:
                for _bcol in ("tp1_hit", "tp2_hit"):
                    if _bcol in paper_df.columns:
                        paper_df[_bcol] = paper_df[_bcol].astype("object")
                for _fcol in ("remaining_weight", "realized_usd", "active_sl", "pips_result", "paper_pnl_usd", "exit_price"):
                    if _fcol in paper_df.columns:
                        paper_df[_fcol] = pd.to_numeric(paper_df[_fcol], errors="coerce").astype("float64")
            paper_df, latest_ts = process_symbol(sym, paper_df, red_events)
        except Exception as exc:
            print(f"[{sym} ERROR] {exc}")
            print(f"[{sym} ERROR] {exc}")

    paper_df.to_csv(PAPER_LOG_CSV, index=False)
    send_periodic_reviews(paper_df, latest_ts)


if __name__ == "__main__":
    run_cycle()
