# Previsione dei guasti degli hard disk dai dati SMART

Progetto del corso di Machine Learning (UNISA, a.a. 2025-26).

**Domanda:** dato lo stato di un disco e la sua evoluzione recente, qual è la probabilità che si guasti entro 30 giorni? E quali dischi conviene sostituire questa settimana, dato il costo di una sostituzione rispetto a quello di un guasto?

Dati: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), snapshot giornaliero di ogni disco del datacenter con oltre 70 attributi SMART. Fonte dei dati: Backblaze.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline dati

Gli zip trimestrali pesano 1-2 GB ciascuno (circa 12 GB se estratti). Gli script leggono i CSV direttamente dallo zip, quindi non serve estrarli.

| Passo | Comando | Output |
|---|---|---|
| 1. Scarica un trimestre per esplorare | `python src/download.py Q1_2026` | `data/raw/data_Q1_2026.zip` |
| 2. Classifica i modelli di disco | `python src/explore_models.py Q1_2026` | `reports/model_ranking.csv` |
| 3. Scegli 1-2 modelli | modifica `MODELS` in `src/config.py` | |
| 4. Scarica gli altri trimestri | `python src/download.py` | 4 zip in `data/raw/` |
| 5. Estrai il sottoinsieme | `python src/build_subset.py` | `data/interim/smart_<trimestre>.parquet` |
| 6. Controlla dimensioni e missing | `python src/check_subset.py` | `reports/missing_by_model.csv` |

Periodo: Q3 2025 - Q2 2026. Q2 2026 resta come test "nel futuro" (split temporale). Dopo il passo 5 gli zip si possono cancellare.

## Prossimi passi

- Etichette: positivo = giorni nei 30 precedenti il guasto; esclusione degli ultimi 30 giorni (censura).
- Split temporale e per `serial_number`.
- Feature su finestre di 7/14/30 giorni.
- Baseline a regola, albero, Random Forest, gradient boosting.
- Soglia scelta sul costo, analisi degli errori, test su un modello di disco mai visto.
- Dashboard Streamlit della "salute della flotta".
