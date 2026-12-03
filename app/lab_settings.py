"""Per-request guardrail settings.

The Qwen3Guard output parsers run deep inside NeMo, with no access to the
request object, so the "should Controversial block?" decision has to reach them
out of band. A ContextVar keeps it per-task: concurrent requests with different
settings (the Garak harness drives many at once) each see their own value,
where a process-wide env var would let one request change another's verdict.
"""

from contextvars import ContextVar

block_controversial: ContextVar[bool] = ContextVar("block_controversial", default=False)
