"""Funzioni per valutare i modelli, uguali per tutti così i risultati sono confrontabili."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def soglia_migliore(y, punteggi):
    """Soglia con la F1 più alta. Va scelta sulla validation, mai sul test."""
    precision, recall, soglie = precision_recall_curve(y, punteggi)
    # l'ultimo punto della curva non ha una soglia; 1e-12 evita la divisione per zero
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return soglie[np.argmax(f1[:-1])]


def valuta(y, punteggi, soglia):
    """Metriche di un modello. Un disco è segnalato se il punteggio è >= soglia."""
    segnalati = punteggi >= soglia
    return {
        "PR-AUC": average_precision_score(y, punteggi),
        "ROC-AUC": roc_auc_score(y, punteggi),
        "precision": precision_score(y, segnalati, zero_division=0),
        "recall": recall_score(y, segnalati),
        "F1": f1_score(y, segnalati),
        "segnalati": segnalati.sum(),
    }
