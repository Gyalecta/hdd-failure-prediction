"""Lettura dei CSV giornalieri direttamente dallo zip, senza estrarlo su disco.

Un trimestre estratto occupa ~12 GB; leggendo un giorno alla volta dallo zip
basta lo spazio dello zip stesso (~1-2 GB).
"""
import re
import zipfile
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.csv as pacsv

DAY_RE = re.compile(r"(\d{4}-\d{2}-\d{2})\.csv$")


def daily_members(zf: zipfile.ZipFile) -> list[str]:
    """Nomi dei CSV giornalieri nello zip, in ordine di data (ignora __MACOSX)."""
    names = [
        n for n in zf.namelist()
        if DAY_RE.search(n) and "__MACOSX" not in n and not Path(n).name.startswith("._")
    ]
    return sorted(names, key=lambda n: DAY_RE.search(n).group(1))


def iter_days(zip_file: Path, columns: list[str] | None = None) -> Iterator[tuple[str, pa.Table]]:
    """Restituisce (data, tabella) per ogni giorno del trimestre.

    columns: se indicato, legge solo queste colonne (quelle assenti vengono ignorate).
    """
    with zipfile.ZipFile(zip_file) as zf:
        for name in daily_members(zf):
            day = DAY_RE.search(name).group(1)
            with zf.open(name) as fh:
                header = fh.readline().decode("utf-8").strip().split(",")
            include = [c for c in columns if c in header] if columns else None
            # Tutte le SMART come float: alcuni giorni hanno colonne vuote che
            # pyarrow altrimenti tipizzerebbe come null/stringa.
            types = {c: pa.float64() for c in header if c.startswith("smart_")}
            types.update({"failure": pa.int8(), "capacity_bytes": pa.int64()})
            with zf.open(name) as fh:
                table = pacsv.read_csv(
                    fh,
                    convert_options=pacsv.ConvertOptions(
                        column_types=types, include_columns=include,
                        strings_can_be_null=True,
                    ),
                )
            yield day, table
