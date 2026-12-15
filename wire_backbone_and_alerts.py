"""Wire session_and_alert_v1.py into cloud_watcher.py while keeping Tier 2 untouched and USDJPY excluded."""
from __future__ import annotations

import ast
from pathlib import Path

watcher_path = Path("cloud_watcher.py")
src = watcher_path.read_text(encoding="utf-8")

src = src.replace("QUARANTINED_SYMBOLS = set()", 'QUARANTINED_SYMBOLS = {"USDJPY"}')

import_block = (
    "from session_and_alert_v1 import (\n"
    "    TIER1A_MIN_PIPS,\n"
    "    TIER1A_MAX_PIPS,\n"
    "    DEFAULT_MIN_TAP_CONFIDENCE,\n"
    "    normalize_confidence,\n"
    "    is_in_tier1a_approach_band,\n"
    "    active_broad_sessions_utc4,\n"
    "    score_setup_with_killzone_priority,\n"
    "    embed_tier_1a_in_liquidity_map,\n"
    "    build_tier_1b_tap_alert,\n"
    "    format_rejection_summary,\n"
    ")\n"
)

if "from session_and_alert_v1 import" in src:
    start_idx = src.find("from session_and_alert_v1 import")
    end_idx = src.find(")\n", start_idx)
    if end_idx != -1:
        src = src[:start_idx] + import_block + src[end_idx + 2 :]
else:
    anchor = "from adaptive_cascade_model import"
    idx = src.find(anchor)
    if idx != -1:
        line_end = src.find("\n", idx)
        src = src[: line_end + 1] + import_block + src[line_end + 1 :]
    else:
        src = import_block + src

helper_block = """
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
    \"\"\"ALERT_MAP_V1.A: Append Tier 1A POI approach details (10-20 pips) inside existing liquidity map.\"\"\"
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
    \"\"\"ALERT_MAP_V1.B: Send confidence-gated Tier 1B POI-tap checklist alert (Tier 2 untouched).\"\"\"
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
"""

start_h = src.find("def append_tier_1a_to_liquidity_map(")
end_h = src.find("def process_symbol(")
if start_h != -1 and end_h != -1:
    src = src[:start_h] + helper_block.lstrip("\n") + "\n" + src[end_h:]
elif end_h != -1:
    src = src[:end_h] + helper_block.lstrip("\n") + "\n" + src[end_h:]

ast.parse(src)
watcher_path.write_text(src, encoding="utf-8")
print("Updated cloud_watcher.py helpers (10-20 pip band + confidence gate) and passed ast.parse.")
