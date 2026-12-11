"""Estrae dagli zip solo i modelli scelti e scrive un Parquet per trimestre.

Uso:
    python src/build_subset.py
Prerequisito: config.MODELS non vuoto.
Output: data/interim/smart_<trimestre>.parquet (tutte le colonne SMART).
"""
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from config import INTERIM_DIR, MODELS, QUARTERS, zip_path
from zipcsv import iter_days


def build(quarter: str) -> None:
    out = INTERIM_DIR / f"smart_{quarter}.parquet"
    if out.exists():
        print(f"[skip] {out.name} gia' presente")
        return
    keep = pa.array(MODELS)
    parts = []
    for day, t in iter_days(zip_path(quarter)):
        t = t.filter(pc.is_in(t["model"], value_set=keep))
        # Le colonne SMART cambiano tra trimestri: si tengono solo quelle
        # anagrafiche + smart_*, cosi' i Parquet restano allineabili per nome.
        cols = [c for c in t.column_names if c in
                ("date", "serial_number", "model", "capacity_bytes", "failure")
                or c.startswith("smart_")]
        parts.append(t.select(cols))
        print(f"\r{quarter} {day}  righe tenute: {sum(p.num_rows for p in parts):,}", end="", flush=True)
    print()
    table = pa.concat_tables(parts, promote_options="permissive")
    pq.write_table(table, out, compression="zstd")
    print(f"[ok  ] {out.name}: {table.num_rows:,} righe, {table.num_columns} colonne")


if __name__ == "__main__":
    if not MODELS:
        sys.exit("Imposta config.MODELS dopo aver guardato reports/model_ranking.csv")
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    for q in sys.argv[1:] or QUARTERS:
        if not zip_path(q).exists():
            print(f"[warn] manca {zip_path(q).name}, salto")
            continue
        build(q)
