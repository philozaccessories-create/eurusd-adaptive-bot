"""Non-zero trade-level Killzone vs Broad Session (incl. Asian) + Friction + Monte Carlo stress test."""
import time
import numpy as np
import pandas as pd
import fast_pair_screen as fps
from adaptive_cascade_model import PAIR_SPECS

RNG = np.random.default_rng(42)
KILLZONES = {"Asian", "London_Open", "Pre_NY", "NY_Open", "London_Close"}


def broad_bucket_from_ts(ts) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("Etc/GMT+4")
    else:
        t = t.tz_convert("Etc/GMT+4")
    mins = t.hour * 60 + t.minute
    if mins >= 19 * 60 or mins < 2 * 60:
        return "ASIAN"
    if 2 * 60 <= mins < 7 * 60:
        return "LONDON"
    if 7 * 60 <= mins < 17 * 60:
        return "NY"
    return None


def kz_bucket(kz_label: str) -> str | None:
    s = str(kz_label or "")
    if s not in KILLZONES:
        return None
    if s == "Asian":
        return "ASIAN"
    if "NY" in s:
        return "NY"
    return "LONDON"


def apply_friction_r(df_trades: pd.DataFrame, sym: str, mult: float) -> np.ndarray:
    """Convert raw pnl_r to friction-stressed R using pair spec spread, SL pips, and slippage penalty."""
    if df_trades.empty or "pnl_r" not in df_trades.columns:
        return np.array([], dtype=float)
    r_base = pd.to_numeric(df_trades["pnl_r"], errors="coerce").dropna().to_numpy(dtype=float)
    if mult <= 1.0 or len(r_base) == 0:
        return r_base

    spec = PAIR_SPECS.get(sym, PAIR_SPECS.get("EURUSD", {}))
    is_jpy = sym.upper().endswith("JPY")
    base_spread_pips = float(spec.get("default_spread_pips", 1.8 if is_jpy else 0.8))
    extra_slip_pips = 1.5 if is_jpy else 0.6
    # Extra friction drag in pips relative to baseline spread
    extra_cost_pips = base_spread_pips * (mult - 1.0) + extra_slip_pips

    if "sl_pips" in df_trades.columns:
        sl_p = pd.to_numeric(df_trades["sl_pips"], errors="coerce").fillna(25.0 if is_jpy else 14.0).clip(lower=4.0).to_numpy(dtype=float)
    else:
        sl_p = np.full(len(r_base), 25.0 if is_jpy else 14.0, dtype=float)

    drag_r = np.minimum(extra_cost_pips / sl_p, 0.50)
    stressed = r_base.copy()
    # Winning trades give back spread/slippage drag; losing trades cap at -1.0R
    stressed = np.where(stressed > 0, stressed - drag_r, np.maximum(-1.0, stressed - 0.25 * drag_r))
    return stressed


def dd_stats(r_arr: np.ndarray, n_sims: int = 1000) -> tuple[float, float, float]:
    if len(r_arr) == 0:
        return 0.0, 0.0, 0.0
    eq = np.cumsum(r_arr)
    hist_dd = float((np.maximum.accumulate(eq) - eq).max())
    mc_dds = np.empty(n_sims, dtype=float)
    mc_ends = np.empty(n_sims, dtype=float)
    n = len(r_arr)
    for k in range(n_sims):
        samp = r_arr[RNG.integers(0, n, size=n)]
        seq = np.cumsum(samp)
        mc_dds[k] = float((np.maximum.accumulate(seq) - seq).max())
        mc_ends[k] = float(seq[-1])
    return round(hist_dd, 2), round(float(np.percentile(mc_dds, 95)), 2), round(float(np.percentile(mc_ends, 10)), 2)


def main() -> None:
    t0 = time.time()
    # Keep USDJPY excluded; test GBPJPY + Asian-friendly pairs present in data/
    candidates = ["GBPJPY", "AUDUSD", "NZDUSD", "EURUSD", "GBPUSD"]
    rows = []

    for sym in candidates:
        sim_out = fps.simulate_pair_fast(sym)
        if not isinstance(sim_out, pd.DataFrame) or sim_out.empty:
            print(f"[WARN] No trades returned for {sym}")
            continue

        df = sim_out.copy()
        split_col = df["split"].astype(str).str.upper() if "split" in df.columns else pd.Series(["OOS"] * len(df), index=df.index)
        oos_df = df[split_col == "OOS"].copy()
        if oos_df.empty:
            oos_df = df.iloc[int(len(df) * 0.70):].copy()

        ts_col = next((c for c in ["entry_time", "timestamp", "ts", "time"] if c in oos_df.columns), None)
        sess_col = next((c for c in ["session", "killzone"] if c in oos_df.columns), None)

        # KILLZONE mode: uses session column directly
        if sess_col is not None:
            kz_buckets = oos_df[sess_col].map(kz_bucket)
            kz_mask = kz_buckets.notna()
            kz_sub = oos_df[kz_mask].copy()
            kz_sub["_bucket"] = kz_buckets[kz_mask]
        else:
            kz_sub = oos_df.copy()
            kz_sub["_bucket"] = "LONDON"

        # BROAD mode: uses timestamp if available, otherwise maps known killzone sessions into Asian/London/NY broad buckets
        if ts_col is not None:
            br_buckets = oos_df[ts_col].map(broad_bucket_from_ts)
            br_mask = br_buckets.notna()
            br_sub = oos_df[br_mask].copy()
            br_sub["_bucket"] = br_buckets[br_mask]
        elif sess_col is not None:
            br_buckets = oos_df[sess_col].map(kz_bucket)
            br_mask = br_buckets.notna()
            br_sub = oos_df[br_mask].copy()
            br_sub["_bucket"] = br_buckets[br_mask]
        else:
            br_sub = oos_df.copy()
            br_sub["_bucket"] = "LONDON"

        for mode, sub_df in [("KILLZONE", kz_sub), ("BROAD", br_sub)]:
            for mult in [1.0, 2.5]:
                r_stressed = apply_friction_r(sub_df, sym, mult)
                hist_dd, mc95_dd, mc10_end = dd_stats(r_stressed, n_sims=1000)

                b_series = pd.Series(r_stressed, index=sub_df.index)
                asian_r = float(b_series[sub_df["_bucket"] == "ASIAN"].sum()) if len(r_stressed) else 0.0
                london_r = float(b_series[sub_df["_bucket"] == "LONDON"].sum()) if len(r_stressed) else 0.0
                ny_r = float(b_series[sub_df["_bucket"] == "NY"].sum()) if len(r_stressed) else 0.0

                rows.append({
                    "sym": sym,
                    "mode": mode,
                    "stress": f"{mult:.1f}x",
                    "n": int(len(r_stressed)),
                    "wr%": round(100.0 * float((r_stressed > 0).mean()), 1) if len(r_stressed) else 0.0,
                    "net_r": round(float(r_stressed.sum()), 2) if len(r_stressed) else 0.0,
                    "asian_r": round(asian_r, 2),
                    "london_r": round(london_r, 2),
                    "ny_r": round(ny_r, 2),
                    "max_dd": hist_dd,
                    "mc95_dd": mc95_dd,
                    "mc10_end": mc10_end,
                })

    out_df = pd.DataFrame(rows)
    print("\n=== REAL OOS KILLZONE VS BROAD SESSION (INCL. ASIAN) + FRICTION + MONTE CARLO ===")
    print(out_df.to_string(index=False))
    print(f"\nFinished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
