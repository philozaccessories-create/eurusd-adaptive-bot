"""Wire session_and_alert_v1.py into cloud_watcher.py while keeping Tier 2 untouched and USDJPY excluded."""
from pathlib import Path
import ast

watcher_path = Path("cloud_watcher.py")
src = watcher_path.read_text(encoding="utf-8")

# Ensure USDJPY stays excluded if an earlier patch had emptied QUARANTINED_SYMBOLS
src = src.replace("QUARANTINED_SYMBOLS = set()", 'QUARANTINED_SYMBOLS = {"USDJPY"}')

import_block = (
    "from session_and_alert_v1 import (\n"
    "    active_broad_sessions_utc4,\n"
    "    score_setup_with_killzone_priority,\n"
    "    embed_tier_1a_in_liquidity_map,\n"
    "    build_tier_1b_tap_alert,\n"
    "    format_rejection_summary,\n"
    ")\n"
)

if "from session_and_alert_v1 import" not in src:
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
) -> str:
    \"\"\"ALERT_MAP_V1.A: Append Tier 1A POI approach details inside existing liquidity map.\"\"\"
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
    )


def maybe_dispatch_tier_1b_tap_alert(
    symbol: str,
    cascade: str,
    structure_tag: str,
    grade: str,
    poi_type: str,
    poi_zone: str,
    tap_price,
    remaining_requirements,
    invalidation_level: str,
    ts_utc,
    send_fn,
) -> bool:
    \"\"\"ALERT_MAP_V1.B: Send new Tier 1B POI-tap checklist alert when POI is tapped (Tier 2 untouched).\"\"\"
    msg = build_tier_1b_tap_alert(
        symbol=symbol,
        cascade=cascade,
        structure_tag=structure_tag,
        grade=grade,
        poi_type=poi_type,
        poi_zone=poi_zone,
        tap_price=tap_price,
        remaining_requirements=remaining_requirements,
        invalidation_level=invalidation_level,
        ts=ts_utc,
    )
    if not msg:
        return False
    return bool(send_fn(msg))
"""

if "def append_tier_1a_to_liquidity_map(" not in src:
    target_def = "def process_symbol("
    p_idx = src.find(target_def)
    if p_idx != -1:
        src = src[:p_idx] + helper_block + "\n" + src[p_idx:]
    else:
        src = src + "\n" + helper_block

# Validate Python syntax before writing back
ast.parse(src)
watcher_path.write_text(src, encoding="utf-8")
print("Patched cloud_watcher.py and passed ast.parse successfully.")
