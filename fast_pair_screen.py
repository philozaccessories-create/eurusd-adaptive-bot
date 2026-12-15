import time
from pathlib import Path
import pandas as pd
from adaptive_cascade_model import AdaptiveCascadeModel, PAIR_SPECS

PAIRS = ["EURUSD", "GBPUSD", "GBPJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "EURGBP"]
ALLOWED_SESSIONS = {"Asian", "London_Open", "Pre_NY", "NY_Open", "London_Close"}
ALLOWED_CASCADES = {"INTRADAY", "SWING"}

def simulate_pair_fast(symbol: str) -> pd.DataFrame:
    t0 = time.time()
    pq_path = Path("data") / f"{symbol}_M1.parquet"
    df_m1 = pd.read_parquet(pq_path)

    model = AdaptiveCascadeModel(symbol=symbol, min_rr=1.5, min_confidence=0.82)
    if symbol.endswith("JPY"):
        model.decimals = 3

    aligned = model.prepare(df_m1)
    spec = PAIR_SPECS.get(symbol, PAIR_SPECS["EURUSD"])
    pip_sz = spec.get("pip_size", spec.get("pip", 0.01 if symbol.upper().endswith("JPY") else 0.0001))
    spread_pips = spec.get("default_spread_pips", 1.8 if symbol.upper().endswith("JPY") else 0.8)
    spread = spread_pips * pip_sz

    split_idx = int(len(aligned) * 0.70)
    split_ts = aligned.index[split_idx]

    # Pre-extract raw arrays & records once to avoid repeated pandas Series creation
    idx_arr = aligned.index
    hi_arr = aligned["high"].to_numpy()
    lo_arr = aligned["low"].to_numpy()
    cl_arr = aligned["close"].to_numpy()
    records = aligned.to_dict("records")

    trades = []
    last_sl_ts = None
    n_bars = len(aligned)

    for i in range(500, n_bars - 1):
        row_dict = records[i]
        # Fast pre-check before calling full cascade evaluator
        if row_dict.get("1D_program") not in ("BUY", "SELL") and row_dict.get("1W_program") not in ("BUY", "SELL"):
            continue

        ts = idx_arr[i]
        sigs = model.evaluate_bar_all(ts, pd.Series(row_dict))
        if not sigs:
            continue

        for sig in sigs:
            if sig.trade_type not in ALLOWED_CASCADES or sig.session_window not in ALLOWED_SESSIONS:
                continue
            if last_sl_ts is not None and (ts - last_sl_ts).total_seconds() < 45 * 60:
                continue

            entry = sig.entry_price + (spread if sig.direction == "BUY" else -spread)
            sl = sig.stop_loss
            risk = abs(entry - sl)
            if risk <= 0:
                continue

            tp1, tp2, tp3 = sig.tp1_1r, sig.tp2_erl, sig.tp3_macro
            hit1 = hit2 = hit3 = False
            pnl_r = 0.0
            cur_sl = sl
            max_bars = 960 if sig.trade_type == "INTRADAY" else 2880

            for j in range(i + 1, min(i + 1 + max_bars, n_bars)):
                h, l = hi_arr[j], lo_arr[j]
                if sig.direction == "BUY":
                    if l <= cur_sl:
                        rem = 1.0 - (0.4 if hit1 else 0.0) - (0.4 if hit2 else 0.0)
                        pnl_r += rem * ((cur_sl - entry) / risk)
                        if not hit1:
                            last_sl_ts = idx_arr[j]
                        break
                    if not hit1 and h >= tp1:
                        hit1 = True
                        pnl_r += 0.4 * ((tp1 - entry) / risk)
                        cur_sl = entry
                    if not hit2 and h >= tp2:
                        hit2 = True
                        pnl_r += 0.4 * ((tp2 - entry) / risk)
                    if not hit3 and h >= tp3:
                        hit3 = True
                        pnl_r += 0.2 * ((tp3 - entry) / risk)
                        break
                else:
                    if h >= cur_sl:
                        rem = 1.0 - (0.4 if hit1 else 0.0) - (0.4 if hit2 else 0.0)
                        pnl_r += rem * ((entry - cur_sl) / risk)
                        if not hit1:
                            last_sl_ts = idx_arr[j]
                        break
                    if not hit1 and l <= tp1:
                        hit1 = True
                        pnl_r += 0.4 * ((entry - tp1) / risk)
                        cur_sl = entry
                    if not hit2 and l <= tp2:
                        hit2 = True
                        pnl_r += 0.4 * ((entry - tp2) / risk)
                    if not hit3 and l <= tp3:
                        hit3 = True
                        pnl_r += 0.2 * ((entry - tp3) / risk)
                        break
            else:
                rem = 1.0 - (0.4 if hit1 else 0.0) - (0.4 if hit2 else 0.0)
                exit_px = cl_arr[min(i + max_bars, n_bars - 1)]
                pnl_r += rem * (((exit_px - entry) if sig.direction == "BUY" else (entry - exit_px)) / risk)

            trades.append({
                "symbol": symbol,
                "split": "OOS" if ts >= split_ts else "IS",
                "session": sig.session_window,
                "cascade": sig.trade_type,
                "pnl_r": pnl_r,
                "win": 1 if pnl_r > 0 else 0,
            })

    df_out = pd.DataFrame(trades)
    print(f"[DONE] {symbol:7s} -> {len(df_out):3d} trades in {time.time() - t0:.1f}s", flush=True)
    return df_out

parts = [simulate_pair_fast(p) for p in PAIRS]
all_df = pd.concat([d for d in parts if not d.empty], ignore_index=True)
all_df.to_csv("data/tournament_trades.csv", index=False)

print("\n=== 1. OVERALL 8-PAIR OOS TOURNAMENT LEADERBOARD ===")
summary = []
for sym in PAIRS:
    sub = all_df[all_df["symbol"] == sym]
    is_sub = sub[sub["split"] == "IS"]
    oos_sub = sub[sub["split"] == "OOS"]
    summary.append({
        "Pair": sym,
        "IS_N": len(is_sub),
        "IS_WR%": round(100 * is_sub["win"].mean(), 1) if len(is_sub) else 0.0,
        "OOS_N": len(oos_sub),
        "OOS_WR%": round(100 * oos_sub["win"].mean(), 1) if len(oos_sub) else 0.0,
        "OOS_NetR": round(oos_sub["pnl_r"].sum(), 2),
    })
print(pd.DataFrame(summary).sort_values(by=["OOS_WR%", "OOS_NetR"], ascending=[False, False]).to_string(index=False))

print("\n=== 2. OOS WIN RATE & NET R BY PAIR x KILLZONE SESSION ===")
oos = all_df[all_df["split"] == "OOS"]
if not oos.empty:
    piv = oos.pivot_table(index="symbol", columns="session", values="pnl_r", aggfunc=lambda x: f"{len(x)}t / {100*(x>0).mean():.0f}% / {x.sum():+.1f}R", fill_value="-")
    print(piv.to_string())
