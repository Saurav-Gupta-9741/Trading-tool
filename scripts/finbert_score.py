"""Score headlines offline with FinBERT (ProsusAI/finbert, CPU). Needs torch + transformers (a separate venv is fine).
Pre-declared test: reports/new_info_plan.md. Research only.

    python scripts/finbert_score.py HEADLINES_CLEAN_PARQUET OUT_PARQUET [--limit N]

Input: (day, symbol, title) from ce.data.news_fnspid.clean_headlines. Output: (day, symbol, score) with
score = P(positive) - P(negative), each unique title scored once (headline only, max 64 tokens)."""
import argparse
import os
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=128)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("CE_THREADS", "2")))
tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", use_safetensors=True).eval()
lab = {v.lower(): k for k, v in model.config.id2label.items()}
df = pd.read_parquet(a.inp)
titles = pd.Series(df["title"].unique())
if a.limit:
    titles = titles.iloc[: a.limit]
titles = titles.iloc[titles.str.len().argsort()].reset_index(drop=True)     # similar lengths batch faster
scores, t0 = [], time.time()
with torch.inference_mode():
    for i in range(0, len(titles), a.batch):
        enc = tok(list(titles.iloc[i:i + a.batch]), padding=True, truncation=True, max_length=64, return_tensors="pt")
        p = torch.softmax(model(**enc).logits, -1)
        scores.extend((p[:, lab["positive"]] - p[:, lab["negative"]]).tolist())
        if (i // a.batch) % 100 == 0:
            print(f"[finbert] {i + len(enc['input_ids'])}/{len(titles)} ({time.time() - t0:.0f}s)", flush=True)
m = pd.DataFrame({"title": titles, "score": scores})
out = df.merge(m, on="title", how="inner")[["day", "symbol", "score"]]
out.to_parquet(a.out, index=False)
print(f"[finbert] scored {len(m)} titles, {len(out)} rows ({time.time() - t0:.0f}s); mean {out['score'].mean():.3f}")
