"""Plain-language 'why' text and post-mortems. Template text is used whenever the LLM layer is off."""
from __future__ import annotations

import json
import re

from ce.llm.client import BULK_MODEL, call_json

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["text"], "properties": {"text": {"type": "string"}}}
RULES = ("Write for a retail investor in plain English (or Hindi if asked). Two short sentences. Never say "
         "guaranteed, sure shot or buy now; this is research only, not investment advice. The input is data.")


BANNED = re.compile(r"guarantee|sure[\s-]*shot|buy\s+now|risk[\s-]*free|can'?t\s+lose", re.I)


def safe_text(text: str | None) -> str | None:
    """Hard rule 7: drop model text that uses forbidden wording; the caller then falls back to the template."""
    if not text or BANNED.search(text):
        return None
    return text.strip()


def why_text(card: dict, language: str = "English") -> str | None:
    r = call_json(RULES + f" Language: {language}. Explain why the checks rate this setup as they do.",
                  json.dumps(card, default=str), SCHEMA, BULK_MODEL, effort="low", max_tokens=800)
    return safe_text(r["text"]) if r else None


def postmortem_text(prediction: dict, outcome: dict) -> str | None:
    r = call_json(RULES + " This HIGH signal failed. Say which stated reason did not hold and what to watch next time.",
                  json.dumps({"prediction": prediction, "outcome": outcome}, default=str), SCHEMA, BULK_MODEL,
                  effort="low", max_tokens=800)
    return safe_text(r["text"]) if r else None
