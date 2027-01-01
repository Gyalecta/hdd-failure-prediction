# HDD Failure Prediction

Stimare la **probabilità che un hard disk si guasti nei prossimi 30 giorni** a partire dai suoi dati SMART.

Progetto per il corso di **Machine Learning**, A.A. 2026-27 (Prof. Giuseppe Polese, Prof.ssa Loredana Caruccio).

## Il problema

In un data center con centinaia di migliaia di dischi i guasti sono inevitabili. Ogni guasto improvviso comporta rischio di perdita di dati, ricostruzioni RAID e interventi non pianificati. Prevedere quali dischi stanno per guastarsi permette di sostituirli **prima** che si rompano.

Il task è modellato come una **classificazione binaria con output probabilistico**: per ogni disco, in un dato giorno, il modello stima la probabilità che il disco si guasti entro i 30 giorni successivi.

## Dataset

[Backblaze Hard Drive Test Data](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)

| | |
|---|---|
| Periodo | Q3 2025 – Q2 2026 |
| File | 365 CSV giornalieri (~48 GB decompressi) |
| Dischi | ~350.000 al giorno |
| Colonne | 197: identificativi (`serial_number`, `model`, `capacity_bytes`, ...), `failure` e 186 attributi SMART (`smart_N_raw` / `smart_N_normalized`) |

Il dataset presenta due sfide principali:

- **classi estremamente sbilanciate**: pochi guasti al giorno su centinaia di migliaia di dischi;
- **molti valori mancanti**: più della metà degli attributi SMART è quasi sempre vuota, perché ogni produttore registra attributi diversi.

> **I dati non sono inclusi nel repository.** Scarica i file trimestrali e mettili in `data/raw/`:
> `data_Q3_2025.zip`, `data_Q4_2025.zip`, `data_Q1_2026.zip`, `data_Q2_2026.zip`

## Struttura del progetto

```
hdd-failure-prediction/
├── data/
│   ├── raw/          zip originali Backblaze (non versionati)
│   ├── interim/      dati convertiti in Parquet (non versionati)
│   └── processed/    dataset finale per il training (non versionato)
├── notebooks/        analisi esplorativa e valutazione dei modelli
├── src/hdd/          codice della pipeline
├── reports/figures/  grafici per report e presentazione
└── models/           modelli addestrati (non versionati)
```

## Setup

Requisiti: Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Pipeline

1. `python -m hdd.ingest`: converte i CSV negli zip in un Parquet al giorno (solo HDD e colonne scelte)
2. `python -m hdd.label`: crea la tabella dei dischi e controlla l'etichetta a 30 giorni
3. `python -m hdd.campione`: crea un campione piccolo per l'EDA, solo con i dischi e i mesi del training
4. `python -m hdd.preprocess`: pulisce i dati, aggiunge l'etichetta e salva un Parquet al giorno in `data/interim/puliti/`
5. `python -m hdd.features`: aggiunge le variazioni a 7 e 30 giorni dei contatori e salva in `data/interim/feature/`
6. `python -m hdd.split`: crea `train.parquet`, `val.parquet` e `test.parquet` in `data/processed/`, divisi per disco e per periodo (gennaio e aprile restano vuoti)
7. `python -m hdd.modello`: addestra il modello finale, calibra le probabilità e lo salva in `models/`

I notebook in `notebooks/` contengono le analisi: `01` audit delle colonne, `02` EDA, `03` split e baseline, `04` Naive Bayes e Decision Tree, `05` tecniche per lo sbilanciamento, `06` Random Forest e Gradient Boosting, `07` calibrazione e soglia, `08` analisi degli errori e test finale. Il notebook `01` usa anche `dischi.parquet`, quindi va eseguito dopo il passo 2.

## Risultati

Il modello finale è una Random Forest con le probabilità calibrate. Segnaliamo un disco quando la probabilità di guasto è almeno del 9%.

| | PR-AUC | Precision | Recall | Dischi vicini al guasto trovati |
|---|---|---|---|---|
| Validation (febbraio-marzo 2026) | 0,171 | 0,23 | 0,32 | 113 su 253 |
| Test (maggio 2026) | 0,165 | 0,20 | 0,36 | 66 su 138 |

Precision e recall sono calcolate sulle righe (un disco in un certo lunedì), l'ultima colonna sui dischi. Un modello che va a caso avrebbe una PR-AUC di circa 0,001.

Il test è stato valutato con modello e soglia già scelti. Nella prima versione comprendeva anche aprile (PR-AUC 0,184, 139 dischi su 266), ma le etichette di fine marzo dipendono dai guasti di aprile e quindi si sovrapponeva alla validation. Ora aprile resta vuoto, senza cambiare il modello. Maggio era già dentro la prima prova, quindi è un controllo fatto a posteriori e non un test nuovo.

## Autori

- Domenico Avino
- Simone Boccia
