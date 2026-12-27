"""Modello finale: Random Forest, calibrazione delle probabilità e soglia.

Uso: python -m hdd.modello
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from hdd import config
from hdd.preprocess import FEATURE_MODELLO
from hdd.split import FRAZIONE_NEGATIVI

MODELLO_PATH = config.PROJECT_ROOT / "models" / "modello.joblib"

# Ipotesi: non accorgersi di un guasto costa 10 volte un controllo inutile
COSTO_GUASTO_PERSO = 10
COSTO_FALSO_ALLARME = 1
SOGLIA = COSTO_FALSO_ALLARME / (COSTO_FALSO_ALLARME + COSTO_GUASTO_PERSO)


def crea_modello():
    """Random Forest con i parametri scelti nel notebook 06."""
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=20, max_samples=0.2,
                                  max_features="sqrt", n_jobs=-1, random_state=42)


def correggi_campionamento(p):
    """Corregge le probabilità per i negativi tolti dal training.

    Con il 5% dei negativi il rapporto guasti/sani è 20 volte più alto di quello vero.
    """
    return FRAZIONE_NEGATIVI * p / (FRAZIONE_NEGATIVI * p + 1 - p)


def log_odds(p):
    """log(p / (1 - p)), come colonna: è l'ingresso della sigmoide."""
    p = np.clip(p, 1e-6, 1 - 1e-6)   # evita il logaritmo di 0
    return np.log(p / (1 - p)).reshape(-1, 1)


def calcola_probabilita(foresta, sigmoide, df):
    """Probabilità calibrata che ogni disco si guasti nei prossimi 30 giorni."""
    p = foresta.predict_proba(df[FEATURE_MODELLO])[:, 1]
    p = correggi_campionamento(p)
    return sigmoide.predict_proba(log_odds(p))[:, 1]


if __name__ == "__main__":
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")

    foresta = crea_modello().fit(train[FEATURE_MODELLO], train["label"])

    # la sigmoide si addestra sulla validation, che ha la percentuale reale di guasti
    p = correggi_campionamento(foresta.predict_proba(val[FEATURE_MODELLO])[:, 1])
    sigmoide = LogisticRegression().fit(log_odds(p), val["label"])

    joblib.dump({"foresta": foresta, "sigmoide": sigmoide}, MODELLO_PATH, compress=3)

    prob = calcola_probabilita(foresta, sigmoide, val)
    print(f"Modello salvato in {MODELLO_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Validation: righe positive attese {prob.sum():.0f}, vere {val['label'].sum()}")
    print(f"Soglia {SOGLIA:.3f}: {(prob >= SOGLIA).sum()} righe segnalate")
