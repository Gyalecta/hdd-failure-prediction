"""Percorsi e costanti del progetto."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

ID_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]

# Prefisso del modello -> produttore (solo HDD, gli SSD li escludiamo)
# alcuni WDC compaiono senza "WDC " davanti, per questo c'è anche "WUH"
MANUFACTURER_PREFIXES = {
    "ST": "Seagate",
    "WDC": "WDC",
    "WUH": "WDC",
    "HGST": "HGST",
    "TOSHIBA": "Toshiba",
}

# Attributi SMART scelti nel notebook 01_audit_colonne
SMART_ATTRIBUTES = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 22, 23, 24,
                    187, 188, 190, 191, 192, 193, 194, 196, 197, 198, 199,
                    220, 222, 226, 240, 241, 242]

# per ogni attributo teniamo sia il valore raw che quello normalized
SMART_COLUMNS = []
for a in SMART_ATTRIBUTES:
    SMART_COLUMNS.append(f"smart_{a}_raw")
    SMART_COLUMNS.append(f"smart_{a}_normalized")
