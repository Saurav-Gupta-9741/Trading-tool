"""Check 4 folded into check 3: adaptive self-consistency of the judge.

Plan v1.0 ran the judge 20 times. v1.1: run 5; stop if all 5 agree; otherwise extend to 10. The vote counts once
(as the LLM judge), and needs >= 80% agreement (the plan's 16/20) to be anything but neutral.
"""
from __future__ import annotations

from collections import Counter

from ce.llm.debate import debate, judge_once


def judge_vote(row: dict, news: dict | None, first: int = 5, most: int = 10, need: float = 0.8) -> dict:
    deb = debate(row, news)
    if deb is None:
        return {"vote": 0, "score": 0.0, "runs": 0, "agreement": None}
    verdicts, confs = [], []
    while len(verdicts) < most:
        j = judge_once(deb)
        if j is None:
            break
        verdicts.append(j["verdict"])
        confs.append(float(j["confidence"]))
        if len(verdicts) == first and len(set(verdicts)) == 1:
            break
    if not verdicts:
        return {"vote": 0, "score": 0.0, "runs": 0, "agreement": None}
    top, k = Counter(verdicts).most_common(1)[0]
    agree = k / len(verdicts)
    vote = {"support": 1, "against": -1}.get(top, 0) if agree >= need else 0
    return {"vote": vote, "score": sum(confs) / len(confs) - 0.5, "runs": len(verdicts), "agreement": agree}
