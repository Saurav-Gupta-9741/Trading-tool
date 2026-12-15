# config/

`nifty100_sectors.csv` maps NSE symbols to a sector label and says whether the stock was in the Nifty 50, the
Nifty Next 50, or is a former constituent kept so that older bhavcopy rows still get a sector.

**Verify before relying on it.** The list was written from memory as of 2025 and Nifty indices are rebalanced every
six months (for example the 2025 Tata Motors demerger changed the TATAMOTORS symbol). Check it against NSE's official
constituent files (Nifty 100 and Nifty Next 50 "index constituent" CSVs on niftyindices.com) and edit this file;
`data/sectors.csv`, if present, overrides it.

How it is used:

* The universe itself is point-in-time (top N by 60-day traded value from the full bhavcopy), so this file does not
  pick stocks. It only supplies the sector for the max-2-per-sector rule and the sector relative-strength feature.
  A symbol missing from the file gets the sector `UNKNOWN`.
* If NSE is unreachable, `ce download` uses the NIFTY50 and NEXT50 rows as the yfinance fallback list. That list is
  survivorship-biased, and reports say so.
* Sector labels that match an index in `ce.data.download.SECTOR_TICKERS` (BANK, IT, AUTO, PHARMA, FMCG, METAL,
  ENERGY, INFRA, REALTY, FIN_SERVICES) get the `rs_sector_60` feature; other labels leave it empty.
