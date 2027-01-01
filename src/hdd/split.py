"""Divide i dati in training, validation e test, per disco e per periodo.

Uso: python -m hdd.split
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from hdd import config
from hdd.features import FEATURE_DIR
from hdd.label import DISCHI_PATH

SEED = 42

# Tra un gruppo e l'altro saltiamo un mese (gennaio e aprile): le etichette dipendono
# dai guasti dei 30 giorni dopo, che non devono cadere nel periodo del gruppo successivo
PERIODI = {
    "train": ("2025-07-31", "2025-12-31"),
    "val": ("2026-02-01", "2026-03-31"),
    "test": ("2026-05-01", "2026-05-31"),
}

# Nel training ci sono circa 1000 righe negative per ogni positiva: ne teniamo il 5%
FRAZIONE_NEGATIVI = 0.05


def dividi_dischi(dischi):
    """Assegna ogni disco a un solo gruppo (60% train, 20% val, 20% test)."""
    # stratify: la percentuale di dischi guasti è la stessa nei tre gruppi
    train, altri = train_test_split(
        dischi, test_size=0.4, stratify=dischi["guasto"], random_state=SEED)
    val, test = train_test_split(
        altri, test_size=0.5, stratify=altri["guasto"], random_state=SEED)
    return {
        "train": train["serial_number"],
        "val": val["serial_number"],
        "test": test["serial_number"],
    }


def crea_train(seriali):
    """Tutte le righe positive e una parte di quelle negative, prese a caso."""
    generatore = np.random.default_rng(SEED)
    parti = []
    for giorno in pd.date_range(*PERIODI["train"]):
        df = pd.read_parquet(FEATURE_DIR / f"{giorno.date()}.parquet")
        df = df[df["serial_number"].isin(seriali)]
        positivi = df[df["label"] == 1]
        negativi = df[df["label"] == 0].sample(frac=FRAZIONE_NEGATIVI, random_state=generatore)
        parti += [positivi, negativi]
    return pd.concat(parti, ignore_index=True)


def crea_valutazione(nome, seriali):
    """Validation o test: tutti i dischi del gruppo, un giorno alla settimana (il lunedì).

    Qui non togliamo negativi, così la percentuale di guasti resta quella reale.
    """
    parti = []
    for giorno in pd.date_range(*PERIODI[nome], freq="W-MON"):
        df = pd.read_parquet(FEATURE_DIR / f"{giorno.date()}.parquet")
        parti.append(df[df["serial_number"].isin(seriali)])
    return pd.concat(parti, ignore_index=True)


if __name__ == "__main__":
    dischi = pd.read_parquet(DISCHI_PATH)
    gruppi = dividi_dischi(dischi)

    for nome in ["train", "val", "test"]:
        if nome == "train":
            df = crea_train(gruppi["train"])
        else:
            df = crea_valutazione(nome, gruppi[nome])
        df.to_parquet(config.PROCESSED_DIR / f"{nome}.parquet", index=False)

        positive = df["label"].sum()
        guasti = df.loc[df["label"] == 1, "serial_number"].nunique()
        print(f"{nome}: {len(df)} righe, {positive} positive ({positive / len(df) * 100:.2f}%), "
              f"{df['serial_number'].nunique()} dischi, {guasti} vicini al guasto")
