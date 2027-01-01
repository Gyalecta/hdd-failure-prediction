"""Costruisce l'etichetta: il disco si guasta nei prossimi 30 giorni?

Uso: python -m hdd.label
"""
import duckdb
import pandas as pd

from hdd import config
from hdd.ingest import DAILY_DIR

GIORNI = 30
DISCHI_PATH = config.INTERIM_DIR / "dischi.parquet"


def crea_tabella_dischi(data_fine="2026-06-30"):
    """Crea una tabella con una riga per disco: primo giorno, ultimo giorno, guasto sì/no.

    Con data_fine si ignora tutto quello che succede dopo quel giorno.
    """
    query = f"""
        SELECT serial_number,
               min(model) AS model,
               min(date) AS primo_giorno,
               max(date) AS ultima_data,
               min(CASE WHEN failure = 1 THEN date END) AS data_guasto
        FROM read_parquet('{DAILY_DIR}/*.parquet')
        WHERE date <= DATE '{data_fine}'
        GROUP BY serial_number
        ORDER BY serial_number
    """
    dischi = duckdb.sql(query).df()

    dischi["guasto"] = dischi["data_guasto"].notna()
    # per i dischi guasti la storia finisce al primo guasto
    # (alcuni ricompaiono dopo, ma quelle righe non le usiamo)
    dischi["ultimo_giorno"] = dischi["data_guasto"].fillna(dischi["ultima_data"])
    return dischi


def aggiungi_etichetta(df, dischi):
    """Aggiunge la colonna label e toglie le righe di cui non conosciamo la risposta."""
    fine_dataset = dischi["ultima_data"].max()
    df = df.merge(dischi[["serial_number", "guasto", "ultimo_giorno"]], on="serial_number")
    giorni_rimasti = (df["ultimo_giorno"] - df["date"]).dt.days

    # righe successive al primo guasto
    dopo_guasto = giorni_rimasti < 0
    # negli ultimi 30 giorni del dataset non possiamo vedere cosa succede dopo
    troppo_recente = df["date"] > fine_dataset - pd.Timedelta(days=GIORNI)
    # dischi spariti senza guasto: i loro ultimi 30 giorni sono incerti
    sparito = ~df["guasto"] & (giorni_rimasti < GIORNI)

    # failure = 1 è l'ultimo giorno in cui il disco funziona, quindi vale ancora come positivo
    df["label"] = (df["guasto"] & (giorni_rimasti < GIORNI)).astype("int8")

    df = df[~(dopo_guasto | troppo_recente | sparito)]
    return df.drop(columns=["guasto", "ultimo_giorno"]).reset_index(drop=True)


if __name__ == "__main__":
    dischi = crea_tabella_dischi()
    dischi.to_parquet(DISCHI_PATH, index=False)
    print("Dischi:", len(dischi))
    print("Dischi guasti:", dischi["guasto"].sum())

    # contiamo le etichette leggendo un giorno alla volta
    righe = 0
    tenute = 0
    positive = 0
    for file in sorted(DAILY_DIR.glob("*.parquet")):
        df = pd.read_parquet(file, columns=["date", "serial_number"])
        righe += len(df)
        df = aggiungi_etichetta(df, dischi)
        tenute += len(df)
        positive += df["label"].sum()

    print("Righe totali:", righe)
    print("Righe con etichetta:", tenute)
    print("Righe positive:", positive)
    print(f"Percentuale di positivi: {positive / tenute * 100:.3f}%")
