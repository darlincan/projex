"""Télécharge le Mermaid Underwater Dataset depuis SEANOE dans data/raw/ (pratique sur Colab et Kaggle).

    python scripts/download_data.py              # images (3,7 Go) + poses de vérité terrain
    python scripts/download_data.py --keep-zip   # garder l'archive après extraction

Source : https://www.seanoe.org/data/00868/97987/  (CC BY-NC-ND 4.0, citer Avanthey & Beaudoin 2023)
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.seanoe.org/data/00868/97987/data"
FILES = {"107177.xml": "poses de vérité terrain", "107179.zip": "1244 images (3,7 Go)"}


def fetch(url: str, dest: Path):
    if dest.exists():
        print(f"déjà présent : {dest.relative_to(ROOT)}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{dest.name} : {done / 1e9:.2f} / {total / 1e9:.2f} Go", end="", flush=True)
    part.rename(dest)
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    img_dir = raw / "SR202204_LDM-S_D01"
    if img_dir.is_dir() and len(list(img_dir.glob("*.JPG"))) == 1244:
        print("Images déjà extraites.")
        fetch(f"{BASE}/107177.xml", raw / "107177.xml")
        return
    for name, what in FILES.items():
        print(f"Téléchargement : {what}")
        fetch(f"{BASE}/{name}", raw / name)
    print("Extraction...")
    with zipfile.ZipFile(raw / "107179.zip") as z:
        z.extractall(raw, members=[m for m in z.namelist() if not m.startswith("__MACOSX")])
    if not args.keep_zip:
        (raw / "107179.zip").unlink()
    print(f"{len(list(img_dir.glob('*.JPG')))} images dans {img_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
