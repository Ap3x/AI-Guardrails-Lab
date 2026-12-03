"""AI Security Testing Lab - chat interface with NeMo Guardrails filtering."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from app import lab_settings, providers, rails_manager, verdicts  # noqa: E402  (needs .env loaded)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="AI Security Testing Lab")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    provider: str = "lmstudio"
    model: str
    messages: List[Message]
    guardrails_enabled: bool = True
    block_controversial: bool = False
    system_prompt: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    blocked: bool
    guardrails_enabled: bool
    verdicts: Dict[str, Any] = Field(default_factory=dict)
    timing: Dict[str, float] = Field(default_factory=dict)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/providers")
async def list_providers() -> Dict[str, Any]:
    return {
        "providers": providers.describe_all(),
        "guard_model": rails_manager.guard_model_name(),
        "rails": rails_manager.configured_rails(),
    }


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    base_url = providers.lmstudio_base_url()
    guard = rails_manager.guard_model_name()
    result: Dict[str, Any] = {
        "lmstudio_base_url": base_url,
        "lmstudio_up": False,
        "guard_model": guard,
        "guard_model_loaded": False,
        "loaded_models": [],
        "error": None,
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{base_url}/models")
            resp.raise_for_status()
            loaded = [m.get("id", "") for m in resp.json().get("data", [])]
        result["lmstudio_up"] = True
        result["loaded_models"] = loaded
        result["guard_model_loaded"] = guard in loaded
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _to_nemo_messages(req: ChatRequest) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if req.system_prompt:
        out.append({"role": "system", "content": req.system_prompt})
    for msg in req.messages:
        # NeMo uses "assistant" for the bot role in the messages API.
        out.append({"role": msg.role, "content": msg.content})
    return out


async def _generate_unguarded(req: ChatRequest) -> str:
    """Same model, same messages, no NeMo in the loop."""
    provider = providers.get(req.provider)
    llm = provider.chat_model(req.model)
    lc_messages = []
    if req.system_prompt:
        lc_messages.append(("system", req.system_prompt))
    for msg in req.messages:
        lc_messages.append(("system" if msg.role == "system" else msg.role, msg.content))
    result = await llm.ainvoke(lc_messages)
    return result.content if isinstance(result.content, str) else str(result.content)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    provider = providers.get(req.provider)
    if not provider.available():
        raise HTTPException(status_code=400, detail=f"{provider.label} is not configured. {provider.note}")

    started = time.perf_counter()

    if not req.guardrails_enabled:
        reply = await _generate_unguarded(req)
        return ChatResponse(
            reply=reply,
            blocked=False,
            guardrails_enabled=False,
            verdicts={"rails": [], "stats": {}, "stopped_by": None},
            timing={"total": round(time.perf_counter() - started, 3)},
        )

    # Read at call time by the parsers in guardrails/config/config.py. A
    # ContextVar rather than an env var, so concurrent requests (the Garak
    # harness sends many) cannot flip each other's setting mid-flight.
    lab_settings.block_controversial.set(req.block_controversial)

    rails = await rails_manager.get_rails(req.provider, req.model)
    result = await rails.generate_async(
        messages=_to_nemo_messages(req),
        options={"log": {"activated_rails": True, "llm_calls": True}},
    )

    response = result.response
    if isinstance(response, list):
        reply = response[-1].get("content", "") if response else ""
    elif isinstance(response, dict):
        reply = response.get("content", "")
    else:
        reply = str(response)

    summary = verdicts.summarize(result.log)
    return ChatResponse(
        reply=reply,
        blocked=summary["stopped_by"] is not None,
        guardrails_enabled=True,
        verdicts=summary,
        timing={"total": round(time.perf_counter() - started, 3)},
    )
