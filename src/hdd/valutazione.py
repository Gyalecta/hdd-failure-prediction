"""Funzioni per valutare i modelli, uguali per tutti così i risultati sono confrontabili."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def soglia_migliore(y, punteggi):
    """Soglia con la F1 più alta. Va scelta sulla validation, mai sul test."""
    precision, recall, soglie = precision_recall_curve(y, punteggi)
    # l'ultimo punto della curva non ha una soglia; 1e-12 evita la divisione per zero
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return soglie[np.argmax(f1[:-1])]


def valuta(y, punteggi, soglia):
    """Metriche di un modello. Un disco è segnalato se il punteggio è >= soglia."""
    y = np.asarray(y)
    segnalati = np.asarray(punteggi) >= soglia
    trovati = (segnalati & (y == 1)).sum()

    precision = trovati / max(segnalati.sum(), 1)
    recall = trovati / (y == 1).sum()
    return {
        "PR-AUC": average_precision_score(y, punteggi),
        "ROC-AUC": roc_auc_score(y, punteggi),
        "precision": precision,
        "recall": recall,
        "F1": 2 * precision * recall / max(precision + recall, 1e-12),
        "segnalati": segnalati.sum(),
    }
