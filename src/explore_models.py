"""Classifica i modelli di disco per numero di dischi e di guasti.

Serve a scegliere 1-2 modelli con abbastanza guasti per addestrare un modello,
ma non cosi' tanti dischi da rendere i dati ingestibili.

Uso:
    python src/explore_models.py                 # tutti gli zip presenti in data/raw
    python src/explore_models.py Q2_2026         # solo un trimestre (piu' veloce)
Output: reports/model_ranking.csv
"""
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from config import QUARTERS, REPORTS_DIR, zip_path
from zipcsv import iter_days

COLS = ["date", "serial_number", "model", "failure"]


def scan(quarter: str) -> pd.DataFrame:
    drives, failures = [], []
    for day, t in iter_days(zip_path(quarter), COLS):
        drives.append(t.select(["model", "serial_number"]).to_pandas())
        failed = t.filter(pc.equal(t["failure"], 1))
        if failed.num_rows:
            failures.append(failed.select(["model", "serial_number"]).to_pandas())
        print(f"\r{quarter} {day}", end="", flush=True)
    print()
    d = pd.concat(drives).drop_duplicates()
    f = pd.concat(failures).drop_duplicates() if failures else d.iloc[:0]
    out = d.groupby("model").serial_number.nunique().rename("drives").to_frame()
    out["failures"] = f.groupby("model").serial_number.nunique()
    out["quarter"] = quarter
    return out.fillna({"failures": 0}).reset_index()


if __name__ == "__main__":
    quarters = sys.argv[1:] or [q for q in QUARTERS if zip_path(q).exists()]
    if not quarters:
        sys.exit("Nessuno zip in data/raw: lancia prima src/download.py")
    per_q = pd.concat([scan(q) for q in quarters])
    rank = (
        per_q.groupby("model")
        .agg(drives=("drives", "max"), failures=("failures", "sum"),
             quarters_present=("quarter", "nunique"))
        .assign(failure_rate_pct=lambda x: 100 * x.failures / x.drives)
        .sort_values("failures", ascending=False)
    )
    REPORTS_DIR.mkdir(exist_ok=True)
    rank.to_csv(REPORTS_DIR / "model_ranking.csv")
    print(rank.head(20).to_string())
    print(f"\nClassifica completa in {REPORTS_DIR / 'model_ranking.csv'}")
