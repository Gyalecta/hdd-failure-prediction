"""Converte i CSV giornalieri di Backblaze (dentro gli zip) in file Parquet.

Uso: python -m hdd.ingest
"""
import zipfile
from pathlib import Path

import pandas as pd

from hdd import config

DAILY_DIR = config.INTERIM_DIR / "daily"

# I valori raw restano in float64: alcuni (es. smart_188) sono numeri molto grandi
# e con float32 perderebbero le ultime cifre. I normalized sono piccoli, basta float32.
TIPI = {"failure": "int8"}
for colonna in config.SMART_COLUMNS:
    if colonna.endswith("_raw"):
        TIPI[colonna] = "float64"
    else:
        TIPI[colonna] = "float32"


def leggi_giorno(zf, nome_csv):
    """Legge il CSV di un giorno e tiene solo gli HDD e le colonne scelte."""
    with zf.open(nome_csv) as f:
        df = pd.read_csv(
            f,
            usecols=config.ID_COLUMNS + config.SMART_COLUMNS,
            dtype=TIPI,
            parse_dates=["date"],
        )

    # gli SSD non iniziano con nessuno dei prefissi degli HDD
    prefissi = tuple(config.MANUFACTURER_PREFIXES.keys())
    df = df[df["model"].str.startswith(prefissi)]
    return df.reset_index(drop=True)


def converti_tutto():
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    convertiti = 0
    saltati = 0

    for zip_path in sorted(config.RAW_DIR.glob("*.zip")):
        print(zip_path.name)

        with zipfile.ZipFile(zip_path) as zf:
            for nome_csv in sorted(zf.namelist()):
                if not nome_csv.endswith(".csv"):
                    continue

                giorno = Path(nome_csv).stem   # es. "2025-07-01"
                output = DAILY_DIR / f"{giorno}.parquet"

                # se il giorno è già stato convertito lo saltiamo
                if output.exists():
                    saltati += 1
                    continue

                df = leggi_giorno(zf, nome_csv)

                # scriviamo prima su un file temporaneo, così se il programma
                # si interrompe non resta un Parquet a metà
                temporaneo = DAILY_DIR / f"{giorno}.tmp"
                df.to_parquet(temporaneo, index=False)
                temporaneo.rename(output)

                convertiti += 1
                print(f"  {giorno}: {len(df)} dischi, {df['failure'].sum()} guasti")

    print("Giorni convertiti:", convertiti)
    print("Giorni già presenti:", saltati)


if __name__ == "__main__":
    converti_tutto()
