"""Pulisce i dati giornalieri e prepara le feature per i modelli.

Uso: python -m hdd.preprocess
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hdd import config
from hdd.ingest import DAILY_DIR
from hdd.label import DISCHI_PATH, aggiungi_etichetta

PULITI_DIR = config.INTERIM_DIR / "puliti"

# Contatori: quasi sempre 0 e con pochi valori enormi, a questi applichiamo il logaritmo
CONTATORI = ["smart_4_raw", "smart_5_raw", "smart_187_raw", "smart_188_raw",
             "smart_191_raw", "smart_192_raw", "smart_193_raw", "smart_197_raw",
             "smart_198_raw", "smart_199_raw", "smart_241_raw", "smart_242_raw"]

# Tutte le altre misure (temperatura, ore di accensione, elio, ...)
# smart_1 e smart_7 sono le uniche normalized, per le altre usiamo la raw (vedi EDA)
MISURE = ["smart_1_normalized", "smart_2_raw", "smart_3_raw", "smart_7_normalized",
          "smart_8_raw", "smart_9_raw", "smart_22_raw", "smart_194_raw",
          "smart_220_raw", "smart_226_raw", "smart_240_raw"]

COLONNE_SMART = CONTATORI + MISURE
FEATURE_NUMERICHE = COLONNE_SMART + ["capacity_tb"]

# Contatori di cui guardiamo anche la variazione a 7 e 30 giorni (calcolata in features.py)
ATTRIBUTI_VARIAZIONE = ["smart_4_raw", "smart_5_raw", "smart_187_raw",
                        "smart_188_raw", "smart_197_raw", "smart_198_raw"]
VARIAZIONI = []
for n in ATTRIBUTI_VARIAZIONE:
    VARIAZIONI.append(n.replace("_raw", "_var7"))
    VARIAZIONI.append(n.replace("_raw", "_var30"))

# Tutte le feature numeriche che diamo ai modelli
FEATURE_MODELLO = FEATURE_NUMERICHE + VARIAZIONI

# Attributi che contengono più contatori da 16 bit nello stesso numero
CODIFICATI = ["smart_22_raw", "smart_188_raw"]


def trova_produttore(modello):
    for prefisso, produttore in config.MANUFACTURER_PREFIXES.items():
        if modello.startswith(prefisso):
            return produttore


def pulisci(df):
    """Corregge i valori codificati e tiene solo le colonne che servono."""
    # righe senza nessun valore SMART: il disco non risponde più, non c'è niente da imparare
    df = df.dropna(subset=COLONNE_SMART, how="all").copy()

    # il contatore più a destra è il resto della divisione per 2^16
    for colonna in CODIFICATI:
        df[colonna] = df[colonna] % 65536

    df["produttore"] = df["model"].map(trova_produttore)
    df["capacity_tb"] = df["capacity_bytes"] / 1e12

    # ora che i valori codificati sono a posto float32 basta e occupa la metà
    df[FEATURE_NUMERICHE] = df[FEATURE_NUMERICHE].astype("float32")
    return df[["date", "serial_number", "model", "produttore"] + FEATURE_NUMERICHE + ["label"]]


# Le funzioni qui sotto si usano dopo lo split: mediane, medie e deviazioni standard
# vanno calcolate solo sul training set, altrimenti avremmo data leakage.

def calcola_mediane(train):
    """Mediana di ogni feature per ogni produttore."""
    gruppi = train.groupby("produttore")[FEATURE_MODELLO]
    mediane = gruppi.median()

    # se quasi nessun disco del produttore registra l'attributo la mediana
    # non ha senso, allora usiamo 0
    presenti = gruppi.count().div(gruppi.size(), axis=0)
    return mediane.where(presenti >= 0.5, 0)


def riempi_mancanti(df, mediane):
    """Riempie i valori mancanti con la mediana dello stesso produttore."""
    df = df.copy()
    for produttore in mediane.index:
        righe = df["produttore"] == produttore
        df.loc[righe, FEATURE_MODELLO] = (
            df.loc[righe, FEATURE_MODELLO].fillna(mediane.loc[produttore])
        )
    return df


def logaritmo(x):
    """log(1 + x) che funziona anche con i numeri negativi (le variazioni possono esserlo)."""
    return np.sign(x) * np.log1p(np.abs(x))


def crea_trasformazioni():
    """Logaritmo e standardizzazione, per i modelli sensibili alla scala."""
    log = FunctionTransformer(logaritmo, feature_names_out="one-to-one")
    return ColumnTransformer([
        ("contatori", make_pipeline(log, StandardScaler()), CONTATORI + VARIAZIONI),
        ("misure", StandardScaler(), MISURE + ["capacity_tb"]),
        ("produttore", OneHotEncoder(), ["produttore"]),
    ])


if __name__ == "__main__":
    PULITI_DIR.mkdir(parents=True, exist_ok=True)
    dischi = pd.read_parquet(DISCHI_PATH)

    righe = 0
    vuote = 0
    positive = 0
    for file in sorted(DAILY_DIR.glob("*.parquet")):
        df = pd.read_parquet(file)
        df = aggiungi_etichetta(df, dischi)
        # negli ultimi 30 giorni non c'è nessuna riga con l'etichetta
        if len(df) == 0:
            continue

        puliti = pulisci(df)
        puliti.to_parquet(PULITI_DIR / file.name, index=False)

        righe += len(puliti)
        vuote += len(df) - len(puliti)
        positive += puliti["label"].sum()
        print(f"{file.stem}: {len(puliti)} righe")

    print("Righe tenute:", righe)
    print("Righe senza valori SMART (tolte):", vuote)
    print("Righe positive:", positive)
