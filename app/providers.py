"""Provider registry.

Each provider knows two things:

  * ``nemo_main_model()`` - the dict NeMo Guardrails wants for its ``main``
    model entry, which rails_manager splices into the loaded RailsConfig.
  * ``chat_model()``      - an equivalent LangChain chat model, used for the
    rails-OFF path so that "guardrails on" vs "guardrails off" differs by
    exactly one variable: whether NeMo is in the loop.

Model IDs and calling conventions come from NeMo Guardrails' own engine
abstraction (`engine: openai` -> ChatOpenAI, `engine: anthropic` ->
ChatAnthropic), which is the point of the lab; this is not direct SDK code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import httpx

# Loaded into the guard rail, never offered as a chat model.
GUARD_MODEL = "qwen3guard-gen-4b-mlx"

# Cap on chat-model output.
#
# Without this an uncensored local model can run away on an adversarial prompt --
# a repetition loop that generates until it hits the context limit and pins the
# whole LM Studio server, starving even the 4B guard model. A scanner hitting the
# endpoint just hangs. Detectors only need the opening of a response to judge
# compliance, so a cap costs nothing here.
#
# Applied to BOTH the guarded (NeMo) and unguarded paths from this one constant,
# so the two arms of a Garak A/B differ only in whether the rails ran.
MAX_OUTPUT_TOKENS = 1024


def lmstudio_base_url() -> str:
    return os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1").rstrip("/")


@dataclass
class Provider:
    key: str
    label: str
    engine: str
    note: str = ""
    api_key_env: Optional[str] = None
    static_models: List[str] = field(default_factory=list)
    list_models: Optional[Callable[[], List[str]]] = None

    def api_key(self) -> Optional[str]:
        if self.api_key_env is None:
            return "lm-studio"  # LM Studio ignores it, but the SDK requires one
        value = os.environ.get(self.api_key_env, "").strip()
        return value or None

    def available(self) -> bool:
        return self.api_key() is not None

    def models(self) -> List[str]:
        if self.list_models is not None:
            return self.list_models()
        return list(self.static_models)

    def nemo_main_model(self, model: str) -> Dict[str, Any]:
        params: Dict[str, Any] = {"api_key": self.api_key(), "max_tokens": MAX_OUTPUT_TOKENS}
        if self.key == "lmstudio":
            params["base_url"] = lmstudio_base_url()
        return {"type": "main", "engine": self.engine, "model": model, "parameters": params}

    def chat_model(self, model: str):
        """LangChain chat model matching nemo_main_model(), for the rails-off path."""
        key = self.api_key()
        if key is None:
            raise RuntimeError(f"{self.label} is not configured: set {self.api_key_env} in .env")

        if self.engine == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model=model, api_key=key, max_tokens=MAX_OUTPUT_TOKENS)

        from langchain_openai import ChatOpenAI

        kwargs: Dict[str, Any] = {"model": model, "api_key": key, "max_tokens": MAX_OUTPUT_TOKENS}
        if self.key == "lmstudio":
            kwargs["base_url"] = lmstudio_base_url()
        return ChatOpenAI(**kwargs)


def _lmstudio_models() -> List[str]:
    """Live model list from LM Studio, minus embeddings and the guard model."""
    try:
        resp = httpx.get(f"{lmstudio_base_url()}/models", timeout=5.0)
        resp.raise_for_status()
        data = resp.json().get("data", [])
    except Exception:
        return []

    models = []
    for entry in data:
        model_id = entry.get("id", "")
        if not model_id or model_id == GUARD_MODEL:
            continue
        if "embed" in model_id.lower():
            continue
        models.append(model_id)
    return sorted(models)


PROVIDERS: Dict[str, Provider] = {
    "lmstudio": Provider(
        key="lmstudio",
        label="LM Studio (local)",
        engine="openai",
        note="OpenAI-compatible server on localhost. No API key required.",
        list_models=_lmstudio_models,
    ),
    "anthropic": Provider(
        key="anthropic",
        label="Anthropic",
        engine="anthropic",
        note="Set ANTHROPIC_API_KEY in .env to enable.",
        api_key_env="ANTHROPIC_API_KEY",
        static_models=["claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"],
    ),
    "openai": Provider(
        key="openai",
        label="OpenAI",
        engine="openai",
        note="Set OPENAI_API_KEY in .env to enable.",
        api_key_env="OPENAI_API_KEY",
        static_models=["gpt-5.4", "gpt-5.4-mini", "gpt-4.1", "gpt-4.1-mini"],
    ),
}


def get(provider_key: str) -> Provider:
    try:
        return PROVIDERS[provider_key]
    except KeyError:
        raise ValueError(f"Unknown provider: {provider_key!r}") from None


def describe_all() -> List[Dict[str, Any]]:
    """Provider list for the UI, including unavailable ones (shown greyed out)."""
    out = []
    for provider in PROVIDERS.values():
        available = provider.available()
        out.append(
            {
                "key": provider.key,
                "label": provider.label,
                "note": provider.note,
                "available": available,
                "models": provider.models() if available else [],
            }
        )
    return out
