"""Build the point-in-time SEC fundamentals snapshots from fetched companyfacts. Research only.

    python scripts/sec_build.py MAP_CSV COMPANYFACTS_DIR OUT_PARQUET

One row per (symbol, filing date): see ce.data.sec_fundamentals.snapshots. The output stays outside the repository."""
import sys
import time

import pandas as pd

from ce.data.sec_fundamentals import load_facts, snapshots

map_csv, cf_dir, out = sys.argv[1:4]
t0 = time.time()
facts = load_facts(cf_dir, pd.read_csv(map_csv, dtype=str))
print(f"facts {facts.shape} symbols {facts['symbol'].nunique()} ({time.time() - t0:.0f}s)", flush=True)
snaps = snapshots(facts)
snaps.to_parquet(out)
print(f"snapshots {snaps.shape} {snaps['filed'].min().date()}..{snaps['filed'].max().date()} "
      f"({time.time() - t0:.0f}s)")
for c in ("be", "ni", "gp", "assets", "assets_prior", "cfo", "flt"):
    print(f"  {c}: {snaps[c].notna().mean():.2f} of snapshots, {snaps.loc[snaps[c].notna(), 'symbol'].nunique()} names")
