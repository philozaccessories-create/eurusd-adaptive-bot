"""Add SESSION_BACKBONE_V1 (broad UTC-4 sessions + killzone priority rating) and ALERT_MAP_V1 (Tier 1A in liquidity map + new Tier 1B tap alert + untouched Tier 2)."""
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

TZ_UTC4 = ZoneInfo("America/New_York")
TZ_EAT = ZoneInfo("Africa/Kampala")

KILLZONE_WINDOWS_UTC4 = [
    ("Asian", 20 * 60, 24 * 60),
    ("London_Open", 2 * 60, 5 * 60),
    ("Pre_NY", 5 * 60, 7 * 60),
    ("NY_Open", 7 * 60, 10 * 60),
    ("London_Close", 10 * 60, 12 * 60),
]


def active_broad_sessions_utc4(ts_utc: datetime) -> list[str]:
    """SESSION_BACKBONE_V1 windows in UTC-4:
    - Asia: 19:00-04:00
    - London: 02:00-11:00
    - New York: 08:00-17:00
    """
    dt4 = ts_utc.astimezone(TZ_UTC4)
    mins = dt4.hour * 60 + dt4.minute
    active = []
    if mins >= 19 * 60 or mins < 4 * 60:
        active.append("ASIA_19_04")
    if 2 * 60 <= mins < 11 * 60:
        active.append("LONDON_02_11")
    if 8 * 60 <= mins < 17 * 60:
        active.append("NY_08_17")
    return active


def active_killzones_utc4(ts_utc: datetime) -> list[str]:
    dt4 = ts_utc.astimezone(TZ_UTC4)
    mins = dt4.hour * 60 + dt4.minute
    return [name for name, start, end in KILLZONE_WINDOWS_UTC4 if start <= mins < end]


def compute_session_assessment_score(base_score: float, ts_utc: datetime, in_broad_session: bool) -> tuple[float, str, list[str]]:
    """Apply killzone priority rating boost while allowing setups throughout SESSION_BACKBONE_V1."""
    kzs = active_killzones_utc4(ts_utc)
    if not in_broad_session and not kzs:
        return round(base_score - 0.25, 4), "OUT_OF_SESSION", []
    if kzs:
        # Higher assessment rating when inside a killzone
        return round(min(1.0, base_score + 0.08), 4), f"KILLZONE_PRIORITY({','.join(kzs)})", kzs
    return round(base_score, 4), "BROAD_SESSION_BASE", []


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
    ts_utc: datetime,
) -> str:
    """ALERT_MAP_V1.A: Embed Tier 1A directly inside the existing liquidity map."""
    dt4 = ts_utc.astimezone(TZ_UTC4).strftime("%Y-%m-%d %H:%M UTC-4")
    dte = ts_utc.astimezone(TZ_EAT).strftime("%H:%M EAT")
    chase_tag = "OK" if anti_chase_ok else "WARN_ANTI_CHASE"
    tier_1a_line = (
        f"[TIER 1A | {symbol} {cascade} | {direction.upper()} -> {poi_type} @ {poi_zone} | "
        f"{abs(pips_away):.1f} pips away | Session: {session_label} | Chase: {chase_tag} | {dt4} / {dte}]"
    )
    if not liquidity_map_text.strip():
        return tier_1a_line
    return f"{liquidity_map_text.rstrip()}\n{tier_1a_line}"


def build_tier_1b_tap_alert(
    symbol: str,
    cascade: str,
    structure_mode: str,
    grade: str,
    poi_type: str,
    poi_zone: str,
    tap_price: float,
    remaining_checklist: list[str],
    invalidation_level: str,
    ts_utc: datetime,
) -> str:
    """ALERT_MAP_V1.B: New Telegram bot alert when price taps POI and lists what is needed next."""
    if grade not in {"A+", "A", "B"}:
        return ""
    dt4 = ts_utc.astimezone(TZ_UTC4).strftime("%Y-%m-%d %H:%M UTC-4")
    dte = ts_utc.astimezone(TZ_EAT).strftime("%H:%M EAT")
    items = "\n".join(f"- [ ] {step}" for step in remaining_checklist)
    return (
        f"TIER 1B POI TAP | {symbol} ({cascade} | {structure_mode.upper()} | Grade {grade})\n"
        f"Tapped: {poi_type} @ {poi_zone} (Current tap: {tap_price})\n"
        f"Needed For Setup Formation:\n{items}\n"
        f"Structural Kill-Switch / Invalidation: {invalidation_level}\n"
        f"Time: {dt4} | {dte} (Signal-only)"
    )


# Note: Tier 2 (existing Telegram trade signal alert) is intentionally left untouched.
if __name__ == "__main__":
    sample_ts = datetime(2026, 12, 15, 11, 15, tzinfo=timezone.utc)
    lm = embed_tier_1a_in_liquidity_map(
        liquidity_map_text="LIQUIDITY MAP | GBPJPY | IRL <-> ERL active",
        symbol="GBPJPY",
        cascade="D-H1-5",
        direction="SELL",
        poi_type="H1_OB",
        poi_zone="208.05-208.15",
        pips_away=37.0,
        anti_chase_ok=True,
        session_label="NY_08_17",
        ts_utc=sample_ts,
    )
    t1b = build_tier_1b_tap_alert(
        symbol="GBPJPY",
        cascade="D-H1-5",
        structure_mode="MSS",
        grade="A",
        poi_type="H1_OB",
        poi_zone="208.05-208.15",
        tap_price=208.08,
        remaining_checklist=[
            "Sweep intraday liquidity / inducement high",
            "Print displacement candle + M5 MSS confirmation",
            "Confirm spread within limit and no blocking red-folder news",
        ],
        invalidation_level="Above 208.92 swing protection wick",
        ts_utc=sample_ts,
    )
    print(lm)
    print("---")
    print(t1b)
