"""Fetch SEC EDGAR XBRL companyfacts (and submissions, for the name check) for a CIK list. Research only.

    python scripts/sec_fetch.py MAP_CSV OUT_DIR

MAP_CSV has columns symbol, cik. Files go to OUT_DIR/companyfacts/CIK##########.json and OUT_DIR/submissions/...;
existing files are skipped. SEC fair access: a generic client name and at most ~4 requests a second. Raw data stays
outside the repository."""
import json
import os
import sys
import time
import urllib.request

import pandas as pd

UA = "ConfidenceEngine research script"
DELAY = 0.25


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(map_csv: str, out: str) -> None:
    m = pd.read_csv(map_csv, dtype=str)
    ciks = sorted(set(m["cik"].str.zfill(10)))
    for kind, url in (("companyfacts", "https://data.sec.gov/api/xbrl/companyfacts/CIK{}.json"),
                      ("submissions", "https://data.sec.gov/submissions/CIK{}.json")):
        os.makedirs(f"{out}/{kind}", exist_ok=True)
        for i, c in enumerate(ciks):
            path = f"{out}/{kind}/CIK{c}.json"
            if os.path.exists(path):
                continue
            t = time.time()
            try:
                body = get(url.format(c))
                json.loads(body)
                with open(path, "wb") as f:
                    f.write(body)
            except Exception as e:  # noqa: BLE001 - report and go on
                print(f"{kind} {c}: {e}", flush=True)
            time.sleep(max(0.0, DELAY - (time.time() - t)))
            if i % 25 == 0:
                print(f"{kind} {i}/{len(ciks)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
