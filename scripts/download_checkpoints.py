"""Télécharge les poids pré-entraînés officiels (NAVER LABS) dans checkpoints/.

    poetry run python scripts/download_checkpoints.py --method mast3r      # seulement le sien
    poetry run python scripts/download_checkpoints.py --method all

Licences : usage NON COMMERCIAL uniquement (CC BY-NC-SA 4.0). Les poids MUSt3R imposent en plus
d'accepter les licences des jeux de données d'entraînement : voir third_party/must3r/NOTICE.
Un fichier déjà présent est sauté. Le téléchargement reprend là où il s'était arrêté en cas de coupure.
"""
import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://download.europe.naverlabs.com/ComputerVision"
CHECKPOINTS = {
    "dust3r": [f"{BASE}/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"],
    "mast3r": [f"{BASE}/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"],
    "must3r": [f"{BASE}/MUSt3R/MUSt3R_512.pth"],
}


def download(url: str, dest: Path):
    if dest.exists():
        print(f"déjà présent : {dest.relative_to(ROOT)}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with urllib.request.urlopen(req) as r, open(part, "ab" if start else "wb") as f:
        total = start + int(r.headers.get("Content-Length", 0))
        done = start
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{dest.name} : {done / 1e9:.2f} / {total / 1e9:.2f} Go", end="", flush=True)
    part.rename(dest)
    print(f"\n-> {dest.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=[*CHECKPOINTS, "all"], required=True)
    args = ap.parse_args()
    out = ROOT / "checkpoints"
    out.mkdir(exist_ok=True)
    for m in CHECKPOINTS if args.method == "all" else [args.method]:
        for url in CHECKPOINTS[m]:
            download(url, out / url.rsplit("/", 1)[-1])


if __name__ == "__main__":
    main()
