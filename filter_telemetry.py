from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = REPO_DIR / "cloud_state" / "filter_rejections.csv"

FIELDNAMES = [
    "logged_utc",
    "bar_ts_utc",
    "symbol",
    "cascade",
    "direction",
    "reason_code",
    "detail",
    "meta_json",
]


def record_filter_rejection(
    *,
    symbol: str,
    reason_code: str,
    detail: str = "",
    bar_ts: Any = None,
    cascade: str = "",
    direction: str = "",
    meta: dict[str, Any] | None = None,
    log_path: Path = DEFAULT_LOG_PATH,
) -> None:
    """Append a structured rejection event using UTF-8 and repo-relative paths."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "logged_utc": datetime.now(timezone.utc).isoformat(),
        "bar_ts_utc": "" if bar_ts is None else str(bar_ts),
        "symbol": symbol,
        "cascade": cascade,
        "direction": direction,
        "reason_code": reason_code,
        "detail": detail,
        "meta_json": json.dumps(meta or {}, ensure_ascii=False),
    }
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
