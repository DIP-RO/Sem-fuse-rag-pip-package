"""Serialization and rich-display helpers for SemFuse result objects.

These keep the typed dataclasses (``SearchResult``, ``RAGResponse``, etc.)
serializable to plain dicts / JSON and renderable as HTML in Jupyter
notebooks, so researchers can ``display(result)`` or ``result.to_json()``
without writing boilerplate.

Everything here is zero-dependency (stdlib ``json`` + ``html`` only).
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


def _default(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def to_dict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass instance to a JSON-safe dict (enums -> values)."""
    if not is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"{type(obj).__name__} is not a dataclass instance")
    return json.loads(json.dumps(asdict(obj), default=_default))


def to_json(obj: Any, *, indent: int = 2) -> str:
    """Serialize a dataclass instance to a JSON string."""
    return json.dumps(to_dict(obj), default=_default, indent=indent, ensure_ascii=False)


def save_json(obj: Any, path: str | Path) -> None:
    """Write a dataclass instance (or any JSON-serializable value) to ``path``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, default=_default, indent=2, ensure_ascii=False), encoding="utf-8")


def _esc(text: Any) -> str:
    """HTML-escape a value for safe embedding in Jupyter HTML repr."""
    return html.escape(str(text))


def html_table(rows: list[dict[str, Any]], *, max_text: int = 80) -> str:
    """Render a list of dicts as a compact HTML table (Jupyter-friendly)."""
    if not rows:
        return "<p><em>(no rows)</em></p>"
    headers = list(rows[0].keys())
    out = ['<table style="border-collapse:collapse;font-size:13px">']
    out.append("<tr>" + "".join(
        f'<th style="border:1px solid #ddd;padding:4px 8px;text-align:left;'
        f'background:#f5f5f5">{_esc(h)}</th>'
        for h in headers
    ) + "</tr>")
    for row in rows:
        cells = []
        for h in headers:
            val = row.get(h, "")
            sval = _esc(val)
            if len(sval) > max_text:
                sval = sval[: max_text - 1] + "…"
            cells.append(
                f'<td style="border:1px solid #ddd;padding:4px 8px;'
                f'vertical-align:top">{sval}</td>'
            )
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</table>")
    return "".join(out)


def html_kv(pairs: list[tuple[str, Any]], *, max_text: int = 100) -> str:
    """Render key/value pairs as a two-column HTML table."""
    out = ['<table style="border-collapse:collapse;font-size:13px">']
    for key, val in pairs:
        sval = _esc(val)
        if len(sval) > max_text:
            sval = sval[: max_text - 1] + "…"
        out.append(
            f'<tr><th style="border:1px solid #ddd;padding:4px 8px;text-align:left;'
            f'background:#f5f5f5">{_esc(key)}</th>'
            f'<td style="border:1px solid #ddd;padding:4px 8px">{sval}</td></tr>'
        )
    out.append("</table>")
    return "".join(out)
