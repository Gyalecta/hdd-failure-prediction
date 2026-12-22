"""Crea un campione piccolo del dataset da usare per l'EDA.

Uso: python -m hdd.campione
"""
import duckdb
import pandas as pd

from hdd import config
from hdd.ingest import DAILY_DIR
from hdd.label import DISCHI_PATH, aggiungi_etichetta

N_SANI = 5000
# ci fermiamo a marzo: i mesi dopo li teniamo da parte per il test
DATA_FINE = "2026-03-31"
CAMPIONE_PATH = config.PROCESSED_DIR / "campione_eda.parquet"


if __name__ == "__main__":
    dischi = pd.read_parquet(DISCHI_PATH)

    # tutti i dischi guasti + alcuni dischi sani presi a caso
    guasti = dischi[dischi["guasto"]]
    sani = dischi[~dischi["guasto"]].sample(N_SANI, random_state=42)
    scelti = pd.concat([guasti, sani])[["serial_number"]]

    df = duckdb.sql(f"""
        SELECT *
        FROM read_parquet('{DAILY_DIR}/*.parquet')
        WHERE date <= DATE '{DATA_FINE}'
          AND serial_number IN (SELECT serial_number FROM scelti)
        ORDER BY serial_number, date
    """).df()

    df = aggiungi_etichetta(df, dischi)
    df.to_parquet(CAMPIONE_PATH, index=False)

    print("Righe:", len(df))
    print("Dischi:", df["serial_number"].nunique())
    print("Righe positive:", df["label"].sum())
    print("Dimensione:", round(CAMPIONE_PATH.stat().st_size / 1e6, 1), "MB")
