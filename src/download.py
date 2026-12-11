"""Scarica gli zip trimestrali di Backblaze Drive Stats in data/raw/.

Uso:
    python src/download.py              # tutti i trimestri in config.QUARTERS
    python src/download.py Q2_2026      # solo quelli indicati

Fonte dei dati: Backblaze Drive Stats
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
"""
import sys
import urllib.request

from config import QUARTERS, RAW_DIR, zip_path, zip_url


def download(quarter: str) -> None:
    dest = zip_path(quarter)
    if dest.exists():
        print(f"[skip] {dest.name} gia' presente")
        return
    tmp = dest.with_suffix(".part")
    url = zip_url(quarter)
    print(f"[get ] {url}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e9:5.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp.rename(dest)


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for q in sys.argv[1:] or QUARTERS:
        download(q)
