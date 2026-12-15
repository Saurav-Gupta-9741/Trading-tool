"""LLM layer with a stand-in client: no network, no key. Checks parsing, abstaining, self-consistency and wording."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic")

from ce.llm import client, consistency, debate, explain  # noqa: E402


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        stop, text = self.replies.pop(0)
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


@pytest.fixture
def fake(monkeypatch):
    def make(*replies):
        msgs = FakeMessages(replies)
        monkeypatch.setenv("CE_USE_LLM", "1")
        monkeypatch.setattr(client, "_CLIENT", SimpleNamespace(beta=SimpleNamespace(messages=msgs)))
        return msgs
    return make


def test_off_by_default_makes_no_call(monkeypatch):
    monkeypatch.delenv("CE_USE_LLM", raising=False)
    monkeypatch.setattr(client, "_CLIENT", None)
    assert client.call_json("s", "u", {"type": "object"}) is None


def test_parses_json_and_sends_fallbacks(fake):
    msgs = fake(("end_turn", '{"mood": 0.4, "material": false, "summary": "ok"}'))
    assert client.call_json("sys", "user", {"type": "object"}) == {"mood": 0.4, "material": False, "summary": "ok"}
    kw = msgs.calls[0]
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("reply", [("refusal", ""), ("end_turn", "not json")])
def test_refusal_or_bad_json_abstains(fake, reply):
    fake(reply)
    assert client.call_json("s", "u", {"type": "object"}) is None


def _judge_stub(verdicts):
    it = iter(verdicts)

    def call_json(system, user, schema, model=None, **kw):
        if "verdict" in schema["properties"]:
            v = next(it)
            return {"verdict": v, "confidence": 0.7, "why": "x"}
        return {"points": ["p"], "strength": 0.5}
    return call_json


def test_unanimous_judge_stops_after_five(monkeypatch):
    monkeypatch.setattr(debate, "call_json", _judge_stub(["support"] * 10))
    out = consistency.judge_vote({"symbol": "ABC"}, None)
    assert out == {"vote": 1, "score": pytest.approx(0.2), "runs": 5, "agreement": 1.0}


def test_split_judge_runs_ten_and_stays_neutral(monkeypatch):
    monkeypatch.setattr(debate, "call_json", _judge_stub(["support", "against"] * 5))
    out = consistency.judge_vote({"symbol": "ABC"}, None)
    assert out["runs"] == 10 and out["vote"] == 0 and out["agreement"] == 0.5


def test_refused_debate_abstains(monkeypatch):
    monkeypatch.setattr(debate, "call_json", lambda *a, **k: None)
    assert consistency.judge_vote({"symbol": "ABC"}, None)["vote"] == 0


def test_facts_card_is_plain_json():
    card = json.loads(debate.facts_card({"symbol": "ABC", "close": 10.0, "secret": "x"}, None))
    assert card["symbol"] == "ABC" and "secret" not in card


@pytest.mark.parametrize("text, ok", [("Momentum and sector trend support it.", True),
                                      ("This is a sure shot, buy now!", False),
                                      ("Guaranteed gains.", False),
                                      ("", False)])
def test_wording_guard(fake, text, ok):
    fake(("end_turn", json.dumps({"text": text})))
    assert (explain.why_text({"symbol": "ABC"}) is not None) is ok
