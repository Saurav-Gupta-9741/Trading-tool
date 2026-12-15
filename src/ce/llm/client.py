"""Thin wrapper over the Anthropic SDK. The whole LLM layer is OFF unless CE_USE_LLM=1 and credentials exist
(``ant auth login`` or ANTHROPIC_API_KEY in .env). Nothing here runs during tests or the default backtest.

Models follow the plan: a top model for the judge (Claude Fable 5.2) and a cheaper one for bulk work
(Claude Sonnet 5.5). Override with CE_LLM_JUDGE_MODEL / CE_LLM_BULK_MODEL.
Server-side refusal fallbacks are switched on (fallbacks="default") so a declined request is retried on a fallback
model inside the same call; a request the whole chain declines returns None and the check abstains.
"""
from __future__ import annotations

import json
import logging
import os

log = logging.getLogger(__name__)
JUDGE_MODEL = os.getenv("CE_LLM_JUDGE_MODEL", "claude-fable-5-2")
BULK_MODEL = os.getenv("CE_LLM_BULK_MODEL", "claude-sonnet-5-5")
_CLIENT = None
CALLS = {"n": 0}


def enabled() -> bool:
    return os.getenv("CE_USE_LLM", "0") == "1"


def _client():
    global _CLIENT
    if _CLIENT is None:
        import anthropic

        _CLIENT = anthropic.Anthropic()
    return _CLIENT


def call_json(system: str, user: str, schema: dict, model: str | None = None, effort: str = "medium",
              max_tokens: int = 4000) -> dict | None:
    """One request that must return JSON matching `schema`. Returns None on refusal or error (check abstains)."""
    if not enabled():
        return None
    import anthropic

    try:
        resp = _client().beta.messages.create(
            model=model or BULK_MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.RateLimitError:
        log.warning("LLM rate limited after retries; check abstains")
        return None
    except anthropic.APIStatusError as e:
        log.warning("LLM API error %s: %s", e.status_code, e.message)
        return None
    except anthropic.APIConnectionError:
        log.warning("LLM unreachable; check abstains")
        return None
    CALLS["n"] += 1
    if resp.stop_reason == "refusal":
        return None
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None
