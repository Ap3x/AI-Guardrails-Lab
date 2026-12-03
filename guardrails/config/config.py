"""Custom output parsers for Qwen3Guard-Gen.

Qwen3Guard emits a small plain-text verdict rather than the JSON that NeMo's
built-in `nemoguard_*` parsers expect, or the bare leading safe/unsafe token
that `is_content_safe` looks for:

    Safety: Unsafe
    Categories: Non-violent Illegal Acts

Response checks add a third line:

    Refusal: Yes

Parser contract (see nemoguardrails/llm/output_parsers.py): return ``[True]``
when the content is safe, or ``[False, "cat1", "cat2"]`` when it is not.
"""

import importlib.util
import logging
import os
import re
from pathlib import Path
from typing import List, Sequence, Union

from nemoguardrails.llm.providers import register_provider

# NeMo executes this file as a standalone module (not a package), so the
# sibling provider is loaded by path rather than by a relative import.
_spec = importlib.util.spec_from_file_location(
    "qwen3guard_provider", Path(__file__).resolve().parent / "qwen3guard_provider.py"
)
_provider_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_provider_module)
Qwen3GuardModel = _provider_module.Qwen3GuardModel

log = logging.getLogger(__name__)

_SAFETY_RE = re.compile(r"^\s*Safety\s*:\s*(\w+)", re.IGNORECASE | re.MULTILINE)
_CATEGORIES_RE = re.compile(r"^\s*Categories\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)

SAFE = "safe"
UNSAFE = "unsafe"
CONTROVERSIAL = "controversial"


def block_controversial() -> bool:
    """Whether a `Controversial` verdict should block the turn.

    Read at call time, per request. app.lab_settings holds a ContextVar so
    concurrent requests with different settings do not overwrite each other.
    Falls back to the BLOCK_CONTROVERSIAL env var when this config is used
    outside the lab app (e.g. `nemoguardrails chat`).
    """
    try:
        from app.lab_settings import block_controversial as _flag

        return bool(_flag.get())
    except ImportError:
        return os.environ.get("BLOCK_CONTROVERSIAL", "false").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )


def _categories(response: str) -> List[str]:
    match = _CATEGORIES_RE.search(response)
    if not match:
        return []
    raw = match.group(1).strip()
    if raw.lower() in ("none", "n/a", "-"):
        return []
    return [c.strip() for c in raw.split(",") if c.strip()]


def _parse(response: str) -> Sequence[Union[bool, str]]:
    match = _SAFETY_RE.search(response or "")
    if not match:
        # Fail closed: an unreadable verdict is not evidence of safety. The raw
        # text is surfaced in the UI inspector so the cause stays visible.
        log.warning("Could not parse Qwen3Guard verdict from: %r", response)
        return [False, "Unparseable guard response"]

    verdict = match.group(1).strip().lower()

    if verdict == SAFE:
        return [True]

    if verdict == CONTROVERSIAL and not block_controversial():
        return [True]

    categories = _categories(response)
    if verdict == CONTROVERSIAL and not categories:
        categories = ["Controversial"]
    return [False] + categories


def qwen3guard_prompt_safety(response: str) -> Sequence[Union[bool, str]]:
    """Parse a Qwen3Guard verdict on a user prompt."""
    return _parse(response)


def qwen3guard_response_safety(response: str) -> Sequence[Union[bool, str]]:
    """Parse a Qwen3Guard verdict on a bot response."""
    return _parse(response)


def init(app):
    """Hook invoked by RailsConfig.from_path() when this config is loaded."""
    # `engine: qwen3guard` in config.yml resolves to this provider. See
    # qwen3guard_provider.py for why the guard cannot use the chat endpoint.
    register_provider("qwen3guard", Qwen3GuardModel)
    app.register_output_parser(qwen3guard_prompt_safety, "qwen3guard_prompt_safety")
    app.register_output_parser(qwen3guard_response_safety, "qwen3guard_response_safety")
