"""Aggiunge le feature temporali: quanto sono cambiati i contatori in 7 e 30 giorni.

Uso: python -m hdd.features
"""
import pandas as pd

from hdd import config
from hdd.preprocess import ATTRIBUTI_VARIAZIONE, PULITI_DIR

FEATURE_DIR = config.INTERIM_DIR / "feature"


def leggi_passato(giorno, giorni):
    """Legge i contatori di `giorni` giorni prima. Restituisce None se il file non c'è."""
    data = giorno - pd.Timedelta(days=giorni)
    file = PULITI_DIR / f"{data.date()}.parquet"
    if not file.exists():
        return None
    return pd.read_parquet(file, columns=["serial_number"] + ATTRIBUTI_VARIAZIONE)


def aggiungi_variazioni(df, passato, giorni):
    """Aggiunge una colonna per attributo: valore di oggi - valore di `giorni` giorni prima."""
    # con how="left" le righe restano nello stesso ordine di df, e i dischi
    # che quel giorno non c'erano hanno NaN
    prima = df[["serial_number"]].merge(passato, on="serial_number", how="left")
    for n in ATTRIBUTI_VARIAZIONE:
        nome = n.replace("_raw", f"_var{giorni}")
        df[nome] = df[n].to_numpy() - prima[n].to_numpy()
    return df


if __name__ == "__main__":
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    righe = 0
    positive = 0
    senza_storia = 0
    for file in sorted(PULITI_DIR.glob("*.parquet")):
        giorno = pd.Timestamp(file.stem)
        passato_7 = leggi_passato(giorno, 7)
        passato_30 = leggi_passato(giorno, 30)
        # i primi 30 giorni del dataset non hanno abbastanza storia, li saltiamo
        if passato_7 is None or passato_30 is None:
            continue

        df = pd.read_parquet(file)
        df = aggiungi_variazioni(df, passato_7, 7)
        df = aggiungi_variazioni(df, passato_30, 30)
        df.to_parquet(FEATURE_DIR / file.name, index=False)

        righe += len(df)
        positive += df["label"].sum()
        # smart_5 è registrato da tutti i produttori
        senza_storia += df["smart_5_var30"].isna().sum()
        print(f"{file.stem}: {len(df)} righe")

    print("Righe:", righe)
    print("Righe positive:", positive)
    print(f"Righe senza il valore di 30 giorni prima: {senza_storia / righe * 100:.2f}%")
