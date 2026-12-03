"""Builds and caches LLMRails instances, one per (provider, chat model)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict, List, Tuple

from nemoguardrails import LLMRails, RailsConfig

from app import providers

CONFIG_PATH = Path(__file__).resolve().parent.parent / "guardrails" / "config"

_cache: Dict[Tuple[str, str], LLMRails] = {}
_lock = asyncio.Lock()


def _build(provider_key: str, model: str) -> LLMRails:
    # from_path (not from_content) so guardrails/config/config.py runs its
    # init() hook and registers the Qwen3Guard output parsers.
    config = RailsConfig.from_path(str(CONFIG_PATH))

    provider = providers.get(provider_key)
    main = provider.nemo_main_model(model)
    config.models = [m for m in config.models if m.type != "main"]
    config.models.insert(0, type(config.models[0])(**main))

    return LLMRails(config)


async def get_rails(provider_key: str, model: str) -> LLMRails:
    key = (provider_key, model)
    if key in _cache:
        return _cache[key]

    async with _lock:
        if key not in _cache:
            # Construction is slow and blocking; keep the event loop free.
            _cache[key] = await asyncio.to_thread(_build, provider_key, model)
    return _cache[key]


def guard_model_name() -> str:
    """The model configured for the content_safety rail, read from config.yml."""
    config = RailsConfig.from_path(str(CONFIG_PATH))
    for entry in config.models:
        if entry.type == "content_safety":
            return entry.model
    return providers.GUARD_MODEL


def configured_rails() -> Dict[str, List[str]]:
    config = RailsConfig.from_path(str(CONFIG_PATH))
    return {"input": list(config.rails.input.flows), "output": list(config.rails.output.flows)}
