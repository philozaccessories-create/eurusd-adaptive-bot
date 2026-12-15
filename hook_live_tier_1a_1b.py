"""Hook append_tier_1a_to_liquidity_map and maybe_dispatch_tier_1b_tap_alert into cloud_watcher.py."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

watcher_path = Path("cloud_watcher.py")
src = watcher_path.read_text(encoding="utf-8")

live_hook_block = '''
TIER1_V1_STATE_FILE = STATE_DIR / "tiered_alerts_v1_state.json"
TIER1A_APPROACH_PIPS = 45.0


def _load_tier1_v1_state() -> set[str]:
    try:
        if TIER1_V1_STATE_FILE.exists():
            payload = json.loads(TIER1_V1_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("sent_keys"), list):
                return set(str(x) for x in payload["sent_keys"])
    except Exception:
        pass
    return set()


def _save_tier1_v1_state(sent_keys: set[str]) -> None:
    try:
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
    """Extract normalized POI candidates from generate_liquidity_map output if structured."""
    candidates: list[dict] = []
    if not isinstance(lmap, dict) or pip_size <= 0:
        return candidates

    raw_items = []
    for key in ("pois", "poi_zones", "zones", "key_levels", "levels"):
        val = lmap.get(key)
        if isinstance(val, list):
            raw_items.extend(val)

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        poi_type = str(item.get("type") or item.get("poi_type") or item.get("kind") or "POI").upper()
        direction = str(item.get("direction") or item.get("side") or ("SELL" if "SUPPLY" in poi_type or "BEAR" in poi_type else "BUY")).upper()
        grade = str(item.get("grade") or item.get("quality") or "B").upper()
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
            "grade": grade,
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
    """Embed Tier 1A inside liquidity map text and emit Tier 1B tap alert if inside a valid POI."""
    if aligned is None or aligned.empty:
        return base_map_msg

    latest_ts = aligned.index[-1]
    if hasattr(latest_ts, "to_pydatetime"):
        ts_py = latest_ts.to_pydatetime()
    else:
        ts_py = latest_ts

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
    anti_chase_ok = bool(lmap.get("anti_chase_ok", True)) if isinstance(lmap, dict) else True
    cascade = str(lmap.get("cascade") or lmap.get("timeframe_cascade") or "D-H1-5") if isinstance(lmap, dict) else "D-H1-5"

    out_msg = base_map_msg
    if 0.0 < pips_away <= TIER1A_APPROACH_PIPS:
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
        )

    # Tier 1B: price tapped POI (within 0.5 pip of zone boundary) and grade is A+/A/B
    if pips_away <= 0.5 and nearest["grade"] in {"A+", "A", "B"}:
        bar_tag = str(latest_ts)
        dedup_key = f"T1B|{symbol.upper()}|{cascade}|{nearest['poi_type']}|{nearest['zone']}|{bar_tag}"
        sent_keys = _load_tier1_v1_state()
        if dedup_key not in sent_keys:
            struct_tag = "MSS" if nearest["direction"] in {"BUY", "SELL"} else "BOS"
            inv_lvl = str(lmap.get("invalidation") or "Structural swing/wick invalidation level") if isinstance(lmap, dict) else "Structural swing/wick invalidation level"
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
                grade=nearest["grade"],
                poi_type=nearest["poi_type"],
                poi_zone=nearest["zone"],
                tap_price=px_fmt,
                remaining_requirements=checklist,
                invalidation_level=inv_lvl,
                ts_utc=ts_py,
                send_fn=send_fn,
            ):
                sent_keys.add(dedup_key)
                _save_tier1_v1_state(sent_keys)

    return out_msg
'''

if "def _apply_live_tier1a_and_1b(" not in src:
    anchor = "def append_tier_1a_to_liquidity_map("
    idx = src.find(anchor)
    if idx != -1:
        src = src[:idx] + live_hook_block + "\n" + src[idx:]
    else:
        src = src + "\n" + live_hook_block

# Wire inside dispatch_liquidity_maps around msg_w / msg_s if present
if "_apply_live_tier1a_and_1b(symbol, aligned, lmap," not in src:
    target_w = "if send_telegram(msg_w):"
    if target_w in src:
        src = src.replace(
            target_w,
            'msg_w = _apply_live_tier1a_and_1b(symbol, aligned, lmap, msg_w, send_telegram)\n        ' + target_w,
            1,
        )
    target_s = "if send_telegram(msg_s):"
    if target_s in src:
        src = src.replace(
            target_s,
            'msg_s = _apply_live_tier1a_and_1b(symbol, aligned, lmap, msg_s, send_telegram)\n            ' + target_s,
            1,
        )

ast.parse(src)
watcher_path.write_text(src, encoding="utf-8")
print("Live Tier 1A / Tier 1B hook-up applied and verified with ast.parse.")
