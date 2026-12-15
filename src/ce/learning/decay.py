"""Auto-drop rule for decayed models and checks (plan section 9, made statistically sound).

A check is set to weight 0 when, with at least `min_n` live outcomes on its supportive votes, the Beta-binomial
posterior says P(live hit rate < backtest hit rate - 5 points) > 90%. It comes back only after review (live) or,
in the backtest simulation, after `review_folds` folds if it has recovered.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scipy.stats import beta as beta_dist


def prob_below(wins: int, n: int, level: float) -> float:
    return float(beta_dist.cdf(level, 1 + wins, 1 + n - wins))


@dataclass
class DecayState:
    backtest_rate: dict = field(default_factory=dict)
    dropped: dict = field(default_factory=dict)  # name -> fold/time it was dropped
    history: list = field(default_factory=list)

    def evaluate(self, name: str, wins: int, n: int, when, min_n: int = 30, gap: float = 0.05,
                 conf: float = 0.90) -> bool:
        bt = self.backtest_rate.get(name)
        if bt is None or n < min_n:
            return name in self.dropped
        pb = prob_below(wins, n, bt - gap)
        if name not in self.dropped and pb > conf:
            self.dropped[name] = when
            self.history.append({"when": str(when), "check": name, "event": "dropped", "live_rate": wins / n,
                                 "backtest_rate": bt, "p_below": pb, "n": n})
        elif name in self.dropped and pb < 0.5:
            self.history.append({"when": str(when), "check": name, "event": "restored", "live_rate": wins / n,
                                 "backtest_rate": bt, "p_below": pb, "n": n})
            del self.dropped[name]
        return name in self.dropped
