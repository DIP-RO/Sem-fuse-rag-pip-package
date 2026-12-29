"""Fetch public release and download statistics for the SemFuse package."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

_PYPI_STATS_BASE = "https://pypistats.org/api/packages"
_PYPI_JSON_BASE = "https://pypi.org/pypi"


def _fetch_json(url: str, timeout: float) -> dict[str, Any]:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "semfuse-cli"})
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected response from {url}")
    return payload


def _download_total(payload: dict[str, Any]) -> int:
    data = payload.get("data", [])
    if not isinstance(data, list):
        raise ValueError("Unexpected download statistics response")
    return sum(
        int(item["downloads"])
        for item in data
        if isinstance(item, dict) and isinstance(item.get("downloads"), (int, float))
    )


def fetch_package_stats(package: str = "semfuse", timeout: float = 5.0) -> dict[str, Any]:
    """Fetch release and download statistics from public PyPI APIs."""
    package_path = quote(package, safe="")
    recent = _fetch_json(f"{_PYPI_STATS_BASE}/{package_path}/recent", timeout)
    overall = _fetch_json(
        f"{_PYPI_STATS_BASE}/{package_path}/overall?mirrors=false",
        timeout,
    )
    project = _fetch_json(f"{_PYPI_JSON_BASE}/{package_path}/json", timeout)

    recent_data = recent.get("data", {})
    if not isinstance(recent_data, dict):
        raise ValueError("Unexpected recent download statistics response")

    return {
        "package": package,
        "latest_version": project.get("info", {}).get("version"),
        "downloads": {
            "last_day": int(recent_data.get("last_day", 0)),
            "last_week": int(recent_data.get("last_week", 0)),
            "last_month": int(recent_data.get("last_month", 0)),
            "last_180_days": _download_total(overall),
        },
        "lifetime_downloads": None,
        "lifetime_downloads_url": f"https://pepy.tech/project/{package_path}",
        "lifetime_downloads_note": (
            "PyPI does not publish an official lifetime total; see the Pepy page for an estimate."
        ),
        "source": "https://pypistats.org/api/",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
