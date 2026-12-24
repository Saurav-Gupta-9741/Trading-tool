"""Central settings. Every number that shapes a backtest lives here so a report can print it.

Research only. Not investment advice.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:  # dotenv optional at runtime
        pass


_load_env()

DISCLAIMER = "Research only. Not investment advice. Paper trading only; no real money."
_DATA_DIR = Path(os.getenv("CE_DATA_DIR", ROOT / "data"))


@dataclass(frozen=True)
class Settings:
    # --- paths
    data_dir: Path = _DATA_DIR
    reports_dir: Path = Path(os.getenv("CE_REPORTS_DIR", ROOT / "reports"))
    # the ledger follows CE_DATA_DIR unless CE_LEDGER_PATH says otherwise (it used to stay under the code folder)
    ledger_path: Path = Path(os.getenv("CE_LEDGER_PATH", _DATA_DIR / "ledger" / "ledger.jsonl"))
    # Market of the live loop ("" = the original single-market layout). Set by ``for_market``: each market then has
    # its own ledger, live model and cards, so India and the US never share a model, a retrain date or a track record.
    market: str = ""
    # Where the live models live (None = data_dir/models). `ce autopilot --live-dir` points it at the live folder, so
    # the clean price data can stay in data_dir while ledgers, models and cards are read and written in the live folder.
    model_root: Path | None = None

    # --- universe
    universe_size: int = 100            # point-in-time top-N by traded value
    liquidity_window: int = 60          # trading days of traded value for ranking
    min_history: int = 260              # days of history before a stock can be traded
    universe_members_file: str = ""     # point-in-time index membership CSV (date,tickers or date,symbol): rank only that day's members ("" = off)
    universe_members_changes: str = ""  # optional ticker-change CSV mapping old member tickers to today's symbols (see ce.data.members)

    # --- label (triple barrier)
    horizon: int = 20                   # trading days
    target_atr: float = 2.0             # +2 x ATR
    stop_atr: float = 1.0               # -1 x ATR
    label_lock_aware: bool = False      # circuit-locked days: no label if entry day locked, exits wait for next unlocked open
    atr_window: int = 14
    max_overnight_gap: float = 0.35     # log jump with no corporate action = bad data: trades across it are not scored
    gap_revert_days: int = 5            # an unexplained jump is a bad print if within this many closes (gap day incl.)
    gap_revert_share: float = 0.7       # ... price comes back at least this share of the way to the pre-gap close
    gap_min_volume_mult: float = 1.5    # ... or volume AND traded value on the gap day/next day stay below this x their
                                        # prior 20-day median. A jump that holds on heavy volume is a real move: kept

    # --- costs (round trip, fraction). 0.3% is the plan's floor; 0.4% is the v1.1 base case.
    cost_round_trip: float = 0.004
    cost_sensitivity: tuple = (0.003, 0.004, 0.005)

    # --- walk-forward
    train_years_min: int = 4            # first training window
    test_months: int = 6                # each test block
    embargo_days: int = 20              # gap after each test block; at least `horizon` is used (walkforward.effective_embargo)
    holdout_months: int = 12            # locked; never used before the final check

    # --- signals
    high_frac: float = 5 / 6            # share of active checks that must agree for HIGH
    low_frac: float = 3 / 6             # share for LOW
    min_prob_high: float = 0.0          # extra floor on calibrated probability (0 = set by precision target)
    target_precision: float | None = None  # if set, HIGH threshold chosen so lower bound of precision >= this
    candidates_per_day: int = 15        # cascade: expensive checks only on top-K by primary model

    # --- learned signal rules (walk-forward, no look-ahead). When on, the HIGH margin and the vote shares above
    # are only fall-backs: each fold picks them from the grids below on outcomes already resolved before it starts.
    tune_levels: bool = True
    tune_margins: tuple = (0.0, 0.03, 0.06, 0.10, 0.15)
    tune_high_fracs: tuple = (0.5, 2 / 3, 5 / 6, 1.0)   # share of active checks that must agree (0 would drop it)
    tune_low_fracs: tuple = (1 / 3, 0.5, 2 / 3)
    # Market-mood filters the tuner may pick from. Tested on real NSE data 2015-2025: picking a mood from past
    # results did NOT carry forward (it chased last year's market), so only "any" is on. Add the others to retest.
    tune_regimes: tuple = ("any",)
    recalibrate_min_n: int = 1000       # resolved past signals needed before odds are re-mapped to the real record
    tune_min_signals: int = 40          # a rule needs this many past signals before it can be picked
    tune_lookback_days: int = 750       # trading days of resolved outcomes used for tuning

    # --- learned checks. When on, smart money and cross-market are small logistic "specialists" fitted per fold on
    # training rows only (signs and weights from the data, not hand-set), and every check's vote margin is
    # vote_margin_sd x the SD of its scores on the fold's calibration candidates (no labels used). Off = the old
    # hand-set rules and fixed 0.03 margin. Tested on real NSE data 2015-2025 (v7 vs v6): learned checks were WORSE
    # (HIGH avg R -0.19 vs +0.04, ECE 3.8 vs 3.4 pp; labels also changed slightly between the runs), so off by default.
    learned_checks: bool = False
    # Skill gate: before each test block, measure on past out-of-sample signals whose outcomes were already known
    # whether higher odds really hit more often (AUC lower bound above a coin flip's 0.5). If not, HIGH/LOW become
    # NO TRADE for that block. Too little resolved history -> the fold's own calibration block is used instead.
    skill_gate: bool = False
    # Market-relative modelling (features/relative.py): xs_features adds within-day ranks of the stock features,
    # residual (net-of-index) 1- and 5-day reversal and 12-1 month momentum; train_target "relative" trains the primary
    # model to rank stocks against the day's median forward return instead of on the barrier hit; "xs_rank" makes the
    # primary a regressor on the within-day rank of the volatility-normalised forward return (fwd_ret / (ATR% x
    # sqrt(horizon))), so it learns stock picking, not market timing, and its score also ranks the ranked portfolio.
    # The embargo used is max(embargo_days, horizon), so a longer horizon widens it (the purge follows label_end).
    xs_features: bool = True          # on since 17 Dec 2026: better odds error and HIGH results in India and the US
    train_target: str = "barrier"
    # Event features (features/events.py): the stock's largest volume spike in the last event_window days and, where
    # a results calendar exists, the reaction to and drift since its last result (within results_window days).
    event_features: bool = False
    event_window: int = 20
    results_window: int = 63
    # Peer-group relative strength and market breadth (features/sector.py). Peers are learned every peer_every days
    # from the peer_k most correlated of the peer_pool most traded stocks (residual returns over peer_lookback days),
    # because the India sector map is today's Nifty 100 and would leak future index membership. peer_source "map"
    # uses the static meta sector instead. Breadth is measured over the breadth_pool most traded stocks each day.
    # Tested 18 Dec 2026 (reports/sig_features_plan.md): neither peers alone nor peers + breadth beat the baseline in
    # both markets (breadth turned the model into a market timer: worse HIGH signals, deeper falls), so both stay off.
    # rs_sector_60 uses a static map of today's index members (a look-ahead); off unless the map is point-in-time.
    static_sector_feature: bool = False
    sector_features: bool = False
    breadth_features: bool = False
    sector_windows: tuple = (20, 60)
    peer_source: str = "peers"
    peer_k: int = 10
    peer_lookback: int = 250
    peer_every: int = 20
    peer_pool: int = 200
    peer_min_group: int = 3
    breadth_ma: tuple = (50, 200)
    breadth_ad_window: int = 20
    breadth_disp_window: int = 20
    breadth_pool: int = 300
    # Model ensembles (models/ensemble.py). A tuple of member names: "lgbm", "catboost", "logit" (L2 linear on the
    # within-day ranked features); a repeated name gets its own seed (bagging). Empty = today's single LightGBM. When
    # set, the primary classifier AND the forward-return regressor (fwd_mid: price range, ranked portfolio) become
    # averages; classifier members are each Platt-calibrated on the fold's calibration block first (never on test rows).
    # Tested 18 Dec 2026 on India and the US (reports/sig_ensemble_plan.md): 5 LightGBM seeds and lgbm x2 + catboost +
    # logit both LOWERED the pooled AUC (~0.015) with within-day ranking unchanged, and the ranked top-10 did not beat
    # the basket by more in both markets, so off by default. ensemble_calibrate=False with 5 seeds (18 Dec 2026, round 2,
    # reports/leads_plan.md) won the AUC back but only matched the single model (India a bit better, US a bit worse).
    ensemble: tuple = ()
    ensemble_calibrate: bool = True
    ev_filter: bool = False             # HIGH only when the predicted forward return beats cost_round_trip
    skill_min_n: int = 300              # fewest resolved rows before the measurement counts at all
    skill_z: float = 1.645              # one-sided 95% lower bound
    vote_margin_sd: float = 0.5         # a check votes when its score is >= half its own spread away from base
    specialist_Cs: tuple = (0.001, 0.01, 0.1, 1.0)  # L2 strengths; picked on a time-ordered, embargoed split
    specialist_winsor_q: float = 0.01   # features clipped at the training rows' 1st / 99th percentiles
    specialist_val_share: float = 0.25  # later share of training dates used to pick the L2 strength

    # --- path sampler (check 1)
    paths_initial: int = 200
    paths_max: int = 1000

    # --- risk layer (paper portfolio)
    capital: float = 1_000_000.0
    risk_per_trade: float = 0.01
    max_positions: int = 8
    max_per_sector: int = 2
    vix_pause_pct: float = 0.90
    results_blackout_days: int = 2   # no new signal when results are due within this many trading days
    rank_n: int = 10                  # ranked portfolio: hold the top-n stocks by predicted forward return (fixed a priori)
    rank_every: int = 20              # ranked portfolio: re-rank every this many trading days (fixed a priori)
    rank_model: bool = False          # also fit a ranker on market-relative forward returns; the ranked portfolio uses it
    rank_buffer: float = 2.0          # ranked portfolio: keep a holding while it ranks within top buffer x n (fixed a priori)
    rank_min_coverage: float = 0.5    # ranked portfolio: skip decision dates with < this share of the median names scored
    rank_regime: bool = False         # ranked portfolio: hold cash while the index is below its 200-day average
    rank_blend: str = "mom_12_1"      # ranked portfolio: rank by the average percentile of the score and these columns
                                      # ("a,-b*0.5": "-" lower is better, "*w" weight; price factors vol_60, vol_250,
                                      # beta_250, amihud_250, resmom_12_1 are computed from prices when needed)
                                      # ("" = score alone). 12-1 momentum beat score-alone in both India and the US
                                      # after costs (reports/sig_portfolio_results.md); equal weights, nothing tuned
    # --- your own risk plan on the daily page (ce.risk.plan). Both unset by default: the page then shows the stop and
    # target only. Set them in config/risk.toml (see docs/DAILY_RUN.md) or with `ce daily` / `ce page` flags.
    account_size: float | None = None          # money in the paper account, in the market's own currency
    max_loss_per_trade: str | None = None      # most one stop-out may lose: an amount ("500") or a share ("1%")
    risk_cost_round_trip: float = 0.003        # costs counted in the share count (0.3% round trip)
    hedge_lookback: int = 250         # days of past returns used to size the market hedge in the market-neutral test

    # --- switches (off until keys / budget are supplied)
    use_kronos: bool = os.getenv("CE_USE_KRONOS", "0") == "1"
    use_chronos: bool = os.getenv("CE_USE_CHRONOS", "0") == "1"
    use_llm: bool = os.getenv("CE_USE_LLM", "0") == "1"
    kronos_device: str = os.getenv("CE_KRONOS_DEVICE", "cpu")

    seed: int = 7

    def for_market(self, source: str) -> "Settings":
        """Settings for one market's live loop. ``real`` keeps the original paths (ledger.jsonl, models/, cards/);
        any other source gets ledger_<source>.jsonl next to it, models/<source>/ and cards/<source>/."""
        from dataclasses import replace

        if self.market == (source if source not in ("", "real") else ""):
            return self
        lp, suf = self.ledger_path, f"_{self.market}"
        base = lp.with_name(lp.stem[: -len(suf)] + lp.suffix) if self.market and lp.stem.endswith(suf) else lp
        if not source or source == "real":
            return replace(self, market="", ledger_path=base)
        return replace(self, market=source, ledger_path=base.with_name(f"{base.stem}_{source}{base.suffix}"))

    @property
    def model_dir(self) -> Path:
        root = self.model_root if self.model_root is not None else self.data_dir / "models"
        return root / self.market if self.market else root

    @property
    def cards_dir(self) -> Path:
        return self.reports_dir / "cards" / self.market if self.market else self.reports_dir / "cards"

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


SETTINGS = Settings()
