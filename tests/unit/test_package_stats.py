from __future__ import annotations

import json

from semfuse.cli import package_stats
from semfuse.cli.main import main


def test_fetch_package_stats_aggregates_downloads(monkeypatch):
    responses = {
        "/recent": {
            "data": {"last_day": 2, "last_week": 9, "last_month": 20},
        },
        "/overall": {
            "data": [
                {"date": "2026-01-01", "downloads": 4},
                {"date": "2026-01-02", "downloads": 6},
            ],
        },
        "/json": {"info": {"version": "0.10.1"}},
    }

    def fake_fetch(url, timeout):
        del timeout
        return next(value for key, value in responses.items() if key in url)

    monkeypatch.setattr(package_stats, "_fetch_json", fake_fetch)

    result = package_stats.fetch_package_stats(timeout=1)

    assert result["latest_version"] == "0.10.1"
    assert result["downloads"] == {
        "last_day": 2,
        "last_week": 9,
        "last_month": 20,
        "last_180_days": 10,
    }
    assert result["lifetime_downloads"] is None


def test_package_stats_cli_outputs_installed_version(monkeypatch, capsys):
    monkeypatch.setattr(
        package_stats,
        "fetch_package_stats",
        lambda timeout: {"package": "semfuse", "downloads": {}, "timeout": timeout},
    )

    assert main(["package-stats", "--timeout", "2"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["package"] == "semfuse"
    assert output["installed_version"] == "0.10.2"
    assert output["timeout"] == 2
