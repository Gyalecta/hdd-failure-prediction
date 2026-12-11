"""Primo controllo del sottoinsieme: dimensioni, guasti, valori mancanti.

Uso:
    python src/check_subset.py
Output: reports/missing_by_model.csv (percentuale di NaN per colonna e modello),
utile per distinguere mancanza strutturale (100% per un modello) da casuale.
"""
import duckdb

from config import INTERIM_DIR, REPORTS_DIR

con = duckdb.connect()
src = f"read_parquet('{INTERIM_DIR.as_posix()}/smart_*.parquet', union_by_name=true)"
con.execute(f"CREATE VIEW smart AS SELECT * FROM {src}")

print(con.sql("""
    SELECT model,
           COUNT(*)                      AS righe,
           COUNT(DISTINCT serial_number) AS dischi,
           SUM(failure)                  AS guasti,
           MIN(date) AS dal, MAX(date) AS al
    FROM smart GROUP BY model ORDER BY guasti DESC
"""))

cols = [r[0] for r in con.sql("DESCRIBE smart").fetchall() if r[0].startswith("smart_")]
exprs = ", ".join(f"ROUND(100 * AVG(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END), 1) AS {c}" for c in cols)
miss = con.sql(f"SELECT model, {exprs} FROM smart GROUP BY model").df().set_index("model").T
miss.index.name = "colonna"
REPORTS_DIR.mkdir(exist_ok=True)
miss.to_csv(REPORTS_DIR / "missing_by_model.csv")

always_empty = miss[(miss == 100).all(axis=1)].index.tolist()
partial = miss[((miss > 0) & (miss < 100)).any(axis=1)]
print(f"Colonne SMART totali: {len(cols)}")
print(f"Sempre vuote per tutti i modelli (da scartare): {len(always_empty)}")
print(f"Colonne con mancanza parziale (da analizzare):\n{partial.to_string()}")
