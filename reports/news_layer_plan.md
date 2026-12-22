# Offline news layer: checked 22 Dec 2026, closed as tested, not used

Goal: score dated news per stock with an open, offline finance model (FinBERT, ProsusAI/finbert, Apache-2.0) and keep
the layer only if it helps the monthly rank model on unseen years after costs, with news used only from the day after
it was published.

What was checked:
- **Model:** huggingface.co is now reachable; the FinBERT files download. It runs on an ordinary CPU (about 110M
  parameters; a few hundred headlines a day take minutes on a laptop, no graphics card needed).
- **News history:** GDELT's DOC 2.0 API is the only free dated source allowed here. From this machine every request
  was cut off by the network tunnel (3 tries, about 20 s apart, within GDELT's one-request-per-5-seconds limit), so no
  article list came back. GDELT's own notes say the DOC 2.0 article search covers a rolling recent window (months up to
  about 1.5 years), not 2015 to 2025. That window falls inside the locked last 12 months, so it cannot be tested on
  unseen years without touching the holdout. GDELT's full GKG archive since 2015 sits on data.gdeltproject.org, which
  is not allowed here and is terabytes in size.

Verdict: the layer cannot be tested properly with what is reachable, so it is not added. To revisit: a dated news
archive covering 2015 onward for the stocks traded (for example GDELT GKG bulk files on the user's own computer), then
the same pre-declared test as reports/free_events_plan.md.
