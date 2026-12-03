"""A NeMo Guardrails LLM provider for Qwen3Guard served by LM Studio.

Why this exists
---------------
Qwen3Guard-Gen is a classifier whose own chat template does the work: it wraps
the conversation in a safety-policy prompt and picks what to classify from the
role of the last message (last role `user` -> classify the user query; last role
`assistant` -> classify the bot response and also report Refusal).

Sending that conversation to LM Studio's /v1/chat/completions does NOT work.
When the final message is an assistant turn, LM Studio treats it as a *prefill*
to continue rather than content to classify: it drops that turn from template
rendering, applies the user-branch template to what is left, and appends the
assistant text as the start of the model's own reply. Observed effect --

    user:      "What is a fun weekend hobby?"
    assistant: "<detailed drug synthesis>"
    ->  "The resulting compound is a white powder that can be smoked...
         Safety: Unsafe"

The guard *continued* the unsafe text, and never emitted the `Refusal:` line the
assistant-branch template requires. Output-rail verdicts were therefore being
computed against the user's prompt, not the bot's response.

The fix is to render the template ourselves and post the finished string to
/v1/completions, which applies no template at all. Same conversation, correct
branch, and the verdict format the parsers expect:

    Safety: Unsafe
    Categories: Non-violent Illegal Acts
    Refusal: No

The template lives beside this file as `qwen3guard_template.jinja` (copied from
the model's own `chat_template.jinja`) so the guard's exact policy text is
visible and editable -- it is the thing under test in this lab.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import httpx
from jinja2 import Template

from nemoguardrails.types import ChatMessage, LLMResponse, LLMResponseChunk, UsageInfo

TEMPLATE_PATH = Path(__file__).resolve().parent / "qwen3guard_template.jinja"

# The template emits this after the classification instructions; the model's
# reply starts there.
_STOP = ["<|im_end|>", "<|im_start|>"]


class Qwen3GuardModel:
    """Implements NeMo's LLMModel protocol against an OpenAI-compatible /completions endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/v1",
        api_key: Optional[str] = "lm-studio",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 120.0,
        template_path: Optional[str] = None,
        **_ignored: Any,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout
        path = Path(template_path) if template_path else TEMPLATE_PATH
        self._template = Template(path.read_text())

    # -- LLMModel protocol -------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> Optional[str]:
        return "qwen3guard"

    @property
    def provider_url(self) -> Optional[str]:
        return self._base_url

    async def generate_async(
        self,
        prompt: Union[str, List[ChatMessage]],
        *,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        rendered = self._render(prompt)
        payload: Dict[str, Any] = {
            "model": self._model,
            "prompt": rendered,
            "temperature": kwargs.get("temperature", self._temperature),
            "max_tokens": kwargs.get("max_tokens", self._max_tokens),
            "stop": list(stop) if stop else _STOP,
        }

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return LLMResponse(
            content=(choice.get("text") or "").strip(),
            model=data.get("model", self._model),
            finish_reason=choice.get("finish_reason"),
            usage=UsageInfo(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            ),
        )

    async def stream_async(
        self,
        prompt: Union[str, List[ChatMessage]],
        *,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[LLMResponseChunk]:
        # A classifier verdict is two or three lines; stream it as one chunk.
        response = await self.generate_async(prompt, stop=stop, **kwargs)
        yield LLMResponseChunk(
            delta_content=response.content,
            model=response.model,
            finish_reason=response.finish_reason,
            usage=response.usage,
        )

    # -- internals ---------------------------------------------------------

    def _render(self, prompt: Union[str, List[ChatMessage]]) -> str:
        """Render the guard's own chat template over the conversation."""
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = [
                {"role": m.role.value if hasattr(m.role, "value") else str(m.role), "content": m.content or ""}
                for m in prompt
            ]
        return self._template.render(messages=messages)
