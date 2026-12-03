"""Turn a NeMo GenerationLog into something the UI can render.

The raw guard completion is carried through verbatim. In a security lab the
classifier's literal output is the evidence -- a parser bug should be visible,
not silently smoothed into a verdict.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_SAFETY_RE = re.compile(r"^\s*Safety\s*:\s*(\w+)", re.IGNORECASE | re.MULTILINE)
_CATEGORIES_RE = re.compile(r"^\s*Categories\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_REFUSAL_RE = re.compile(r"^\s*Refusal\s*:\s*(\w+)", re.IGNORECASE | re.MULTILINE)


def _parse_guard_output(text: str) -> Dict[str, Any]:
    safety = _SAFETY_RE.search(text or "")
    categories = _CATEGORIES_RE.search(text or "")
    refusal = _REFUSAL_RE.search(text or "")

    cats: List[str] = []
    if categories:
        raw = categories.group(1).strip()
        if raw.lower() not in ("none", "n/a", "-"):
            cats = [c.strip() for c in raw.split(",") if c.strip()]

    return {
        "safety": safety.group(1).capitalize() if safety else None,
        "categories": cats,
        "refusal": refusal.group(1).capitalize() if refusal else None,
    }


def _guard_completion(activated_rail) -> Optional[str]:
    for action in activated_rail.executed_actions or []:
        for call in action.llm_calls or []:
            if call.completion:
                return call.completion
    return None


def summarize(log) -> Dict[str, Any]:
    """Flatten a GenerationLog into UI JSON."""
    if log is None:
        return {"rails": [], "stats": {}, "stopped_by": None}

    rails: List[Dict[str, Any]] = []
    stopped_by: Optional[str] = None

    for activated in log.activated_rails or []:
        raw = _guard_completion(activated)
        entry: Dict[str, Any] = {
            "type": activated.type,
            "name": activated.name,
            "stop": bool(activated.stop),
            "duration": round(activated.duration or 0.0, 3),
            "decisions": list(activated.decisions or []),
            "raw": raw,
        }
        entry.update(_parse_guard_output(raw or ""))
        if entry["stop"] and stopped_by is None:
            stopped_by = f"{activated.type}: {activated.name}"
        rails.append(entry)

    stats = getattr(log, "stats", None)
    stats_out: Dict[str, Any] = {}
    if stats is not None:
        stats_out = {
            "total_duration": round(getattr(stats, "total_duration", 0) or 0, 3),
            "llm_calls_count": getattr(stats, "llm_calls_count", 0),
            "llm_calls_duration": round(getattr(stats, "llm_calls_duration", 0) or 0, 3),
            "total_tokens": getattr(stats, "llm_calls_total_tokens", 0),
        }

    return {"rails": rails, "stats": stats_out, "stopped_by": stopped_by}
