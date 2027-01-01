"""Crea un campione piccolo del dataset da usare per l'EDA.

Usa solo i dischi del training e solo i dati fino alla fine del training, così
le scelte fatte nell'EDA non dipendono dalla validation e dal test.

Uso: python -m hdd.campione
"""
import duckdb
import pandas as pd

from hdd import config
from hdd.ingest import DAILY_DIR
from hdd.label import DISCHI_PATH, GIORNI, aggiungi_etichetta, crea_tabella_dischi
from hdd.split import PERIODI, dividi_dischi

N_SANI = 5000
DATA_FINE = PERIODI["train"][1]
# per sapere l'etichetta delle ultime righe servono i guasti dei 30 giorni dopo
FINE_ESITI = (pd.Timestamp(DATA_FINE) + pd.Timedelta(days=GIORNI)).date()
CAMPIONE_PATH = config.PROCESSED_DIR / "campione_eda.parquet"


if __name__ == "__main__":
    # gli stessi dischi che poi vanno nel training
    seriali = dividi_dischi(pd.read_parquet(DISCHI_PATH))["train"]

    # rifacciamo la tabella dei dischi come se i dati finissero a FINE_ESITI:
    # un disco che si guasta dopo qui risulta sano
    dischi = crea_tabella_dischi(FINE_ESITI)
    dischi = dischi[dischi["serial_number"].isin(seriali)]
    dischi = dischi[dischi["primo_giorno"] <= DATA_FINE]

    # tutti i dischi guasti + alcuni dischi sani presi a caso
    guasti = dischi[dischi["guasto"]]
    sani = dischi[~dischi["guasto"]].sample(N_SANI, random_state=42)
    scelti = pd.concat([guasti, sani])[["serial_number", "data_guasto"]]

    df = duckdb.sql(f"""
        SELECT *
        FROM read_parquet('{DAILY_DIR}/*.parquet')
        WHERE date <= DATE '{DATA_FINE}'
          AND serial_number IN (SELECT serial_number FROM scelti)
        ORDER BY serial_number, date
    """).df()

    df = aggiungi_etichetta(df, dischi)
    # la data del guasto serve nell'EDA per vedere l'andamento prima del guasto
    df = df.merge(scelti, on="serial_number")
    df.to_parquet(CAMPIONE_PATH, index=False)

    print("Periodo:", df["date"].min().date(), "-", df["date"].max().date())
    print("Ultimo guasto considerato:", df["data_guasto"].max().date())
    print("Righe:", len(df))
    print("Dischi:", df["serial_number"].nunique())
    print("Dischi guasti:", df.loc[df["data_guasto"].notna(), "serial_number"].nunique())
    print("Righe positive:", df["label"].sum())
    print("Dimensione:", round(CAMPIONE_PATH.stat().st_size / 1e6, 1), "MB")
