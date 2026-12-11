"""Configurazione condivisa del progetto (percorsi, trimestri, modelli di disco)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"          # zip trimestrali di Backblaze (non versionati)
INTERIM_DIR = ROOT / "data" / "interim"  # sottoinsieme filtrato in Parquet
REPORTS_DIR = ROOT / "reports"

BASE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"

# Periodo di studio: un anno di dati.
# Q3 2025 - Q1 2026 per training/validazione, Q2 2026 come test "nel futuro".
QUARTERS = ["Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026"]

# Modelli di disco da studiare. Lasciare vuoto finche' explore_models.py non
# ha prodotto la classifica, poi inserire 1-2 modelli (es. "ST12000NM0008").
MODELS: list[str] = ["ST12000NM0008", "HGST HUH721212ALN604"]

# Colonne anagrafiche sempre conservate (le SMART vengono tenute tutte
# e il pruning delle colonne vuote si fa in fase di analisi).
ID_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]


def zip_path(quarter: str) -> Path:
    return RAW_DIR / f"data_{quarter}.zip"


def zip_url(quarter: str) -> str:
    return f"{BASE_URL}/data_{quarter}.zip"
