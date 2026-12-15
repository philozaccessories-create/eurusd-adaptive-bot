"""SESSION_BACKBONE_V1 & ALERT_MAP_V1 for eurusd-adaptive-bot (signal-only)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

TZ_UTC4 = ZoneInfo("America/New_York")
TZ_EAT = ZoneInfo("Africa/Kampala")

TIER1A_MIN_PIPS = 10.0
TIER1A_MAX_PIPS = 20.0
DEFAULT_MIN_TAP_CONFIDENCE = 0.60

# SESSION_BACKBONE_V1 windows in UTC-4 (minutes from midnight):
# - Asia:     19:00 - 04:00 UTC-4  (02:00 - 11:00 EAT)
# - London:   02:00 - 11:00 UTC-4  (09:00 - 18:00 EAT)
# - New York: 08:00 - 17:00 UTC-4  (15:00 - 00:00 EAT)
KILLZONE_WINDOWS_UTC4: tuple[tuple[str, int, int], ...] = (
    ("Asian", 20 * 60, 24 * 60),
    ("London_Open", 2 * 60, 5 * 60),
    ("Pre_NY", 5 * 60, 7 * 60),
    ("NY_Open", 7 * 60, 10 * 60),
    ("London_Close", 10 * 60, 12 * 60),
)


def _to_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def normalize_confidence(raw_conf: float | int | str | None, default: float = 0.65) -> float:
    """Normalize confidence into [0.0, 1.0] (accepts 0..1 or 0..100 percentages)."""
    if raw_conf is None:
        return max(0.0, min(1.0, float(default)))
    try:
        val = float(str(raw_conf).replace("%", "").strip())
    except (TypeError, ValueError):
        return max(0.0, min(1.0, float(default)))
    if val > 1.0:
        val = val / 100.0
    return round(max(0.0, min(1.0, val)), 4)


def is_in_tier1a_approach_band(
    pips_away: float,
    min_pips: float = TIER1A_MIN_PIPS,
    max_pips: float = TIER1A_MAX_PIPS,
) -> bool:
    """Return True only when distance to POI falls within the 10-20 pip approach band."""
    dist = abs(float(pips_away))
    lo = min(float(min_pips), float(max_pips))
    hi = max(float(min_pips), float(max_pips))
    return lo <= dist <= hi


def active_broad_sessions_utc4(ts: datetime) -> list[str]:
    """Return active SESSION_BACKBONE_V1 windows for a timestamp."""
    dt4 = _to_utc(ts).astimezone(TZ_UTC4)
    mins = dt4.hour * 60 + dt4.minute
    sessions: list[str] = []
    if mins >= 19 * 60 or mins < 4 * 60:
        sessions.append("ASIA_19_04")
    if 2 * 60 <= mins < 11 * 60:
        sessions.append("LONDON_02_11")
    if 8 * 60 <= mins < 17 * 60:
        sessions.append("NY_08_17")
    return sessions


def active_killzones_utc4(ts: datetime) -> list[str]:
    """Return active killzone labels for a timestamp."""
    dt4 = _to_utc(ts).astimezone(TZ_UTC4)
    mins = dt4.hour * 60 + dt4.minute
    return [name for name, start, end in KILLZONE_WINDOWS_UTC4 if start <= mins < end]


def score_setup_with_killzone_priority(
    base_score: float,
    ts: datetime,
    killzone_boost: float = 0.08,
    out_of_session_penalty: float = 0.25,
) -> tuple[float, str, list[str]]:
    """Allow setups throughout SESSION_BACKBONE_V1 while giving in-killzone setups a higher rating."""
    utc_dt = _to_utc(ts)
    broad = active_broad_sessions_utc4(utc_dt)
    kzs = active_killzones_utc4(utc_dt)

    if not broad and not kzs:
        return round(base_score - out_of_session_penalty, 4), "OUT_OF_SESSION", []
    if kzs:
        return round(min(1.0, base_score + killzone_boost), 4), f"KILLZONE_PRIORITY({','.join(kzs)})", kzs
    return round(base_score, 4), f"BROAD_SESSION({','.join(broad)})", []


def embed_tier_1a_in_liquidity_map(
    liquidity_map_text: str,
    symbol: str,
    cascade: str,
    direction: str,
    poi_type: str,
    poi_zone: str,
    pips_away: float,
    anti_chase_ok: bool,
    session_label: str,
    ts: datetime,
    min_pips: float = TIER1A_MIN_PIPS,
    max_pips: float = TIER1A_MAX_PIPS,
) -> str:
    """ALERT_MAP_V1.A: Embed Tier 1A inside existing liquidity map when price is 10-20 pips from POI."""
    cleaned = liquidity_map_text.strip()
    if not is_in_tier1a_approach_band(pips_away, min_pips=min_pips, max_pips=max_pips):
        return cleaned

    utc_dt = _to_utc(ts)
    dt4 = utc_dt.astimezone(TZ_UTC4).strftime("%Y-%m-%d %H:%M UTC-4")
    dte = utc_dt.astimezone(TZ_EAT).strftime("%H:%M EAT")
    chase_status = "OK" if anti_chase_ok else "DO_NOT_CHASE"
    line = (
        f"[TIER 1A | {symbol.upper()} | {cascade} | {direction.upper()} -> {poi_type} @ {poi_zone} | "
        f"{abs(float(pips_away)):.1f} pips away (10-20 band) | Session: {session_label} | "
        f"Anti-Chase: {chase_status} | {dt4} / {dte}]"
    )
    return f"{cleaned}\n{line}" if cleaned else line


def build_tier_1b_tap_alert(
    symbol: str,
    cascade: str,
    structure_tag: str,
    confidence: float | int | str,
    poi_type: str,
    poi_zone: str,
    tap_price: float | str,
    remaining_requirements: Iterable[str],
    invalidation_level: str,
    ts: datetime,
    min_confidence: float = DEFAULT_MIN_TAP_CONFIDENCE,
) -> str | None:
    """ALERT_MAP_V1.B: New Telegram alert on POI tap gated by confidence (no letter grades)."""
    conf = normalize_confidence(confidence)
    threshold = normalize_confidence(min_confidence, default=DEFAULT_MIN_TAP_CONFIDENCE)
    if conf < threshold:
        return None

    utc_dt = _to_utc(ts)
    dt4 = utc_dt.astimezone(TZ_UTC4).strftime("%Y-%m-%d %H:%M UTC-4")
    dte = utc_dt.astimezone(TZ_EAT).strftime("%H:%M EAT")
    steps = "\n".join(f"  - [ ] {req}" for req in remaining_requirements)
    return (
        f"TIER 1B POI TAP | {symbol.upper()} ({cascade} | {structure_tag.upper()} | Conf: {conf:.0%})\n"
        f"Tapped POI: {poi_type} @ {poi_zone} | Tap Price: {tap_price}\n"
        f"Needed For Setup Formation:\n{steps}\n"
        f"Structural Invalidation: {invalidation_level}\n"
        f"Timestamp: {dt4} | {dte} (Signal-only)"
    )


def format_rejection_summary(rejections: dict[str, int]) -> str:
    """Render concise rejection telemetry for blocked candidates."""
    if not rejections:
        return "Rejections: none"
    parts = [f"{k}={v}" for k, v in rejections.items() if v > 0]
    return "Rejections: " + (", ".join(parts) if parts else "none")
