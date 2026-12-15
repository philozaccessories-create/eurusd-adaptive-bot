"""Hook 10-20 pip Tier 1A liquidity map embed and confidence-gated Tier 1B POI tap alerts into cloud_watcher.py."""
from __future__ import annotations

import ast
import json
from pathlib import Path

watcher_path = Path("cloud_watcher.py")
src = watcher_path.read_text(encoding="utf-8")

live_hook_block = '''TIER1_V1_STATE_FILE = STATE_DIR / "tiered_alerts_v1_state.json"
TIER1A_MIN_APPROACH_PIPS = TIER1A_MIN_PIPS
TIER1A_MAX_APPROACH_PIPS = TIER1A_MAX_PIPS
TIER1B_MIN_CONFIDENCE = DEFAULT_MIN_TAP_CONFIDENCE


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

    # Tier 1B: price tapped POI (within 0.5 pip of zone boundary) and confidence meets threshold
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
'''

start_l = src.find("TIER1_V1_STATE_FILE =")
end_l = src.find("def append_tier_1a_to_liquidity_map(")
if start_l != -1 and end_l != -1:
    src = src[:start_l] + live_hook_block + "\n" + src[end_l:]

# Ensure call-site hooks exist once with matching indentation
cleaned_lines = [
    line for line in src.splitlines()
    if "_apply_live_tier1a_and_1b(symbol, aligned, lmap, msg_w, send_telegram)" not in line
    and "_apply_live_tier1a_and_1b(symbol, aligned, lmap, msg_s, send_telegram)" not in line
]
src = "\n".join(cleaned_lines) + ("\n" if src.endswith("\n") else "")

for target in ("if send_telegram(msg_w):", "if send_telegram(msg_s):"):
    msg_var = "msg_w" if "msg_w" in target else "msg_s"
    pos = src.find(target)
    if pos != -1:
        line_start = src.rfind("\n", 0, pos) + 1
        indent = src[line_start:pos]
        hook_line = f"{indent}{msg_var} = _apply_live_tier1a_and_1b(symbol, aligned, lmap, {msg_var}, send_telegram)\n"
        src = src[:line_start] + hook_line + src[line_start:]

ast.parse(src)
watcher_path.write_text(src, encoding="utf-8")
print("Hooked 10-20 pip Tier 1A and confidence-gated Tier 1B cleanly and passed ast.parse.")
