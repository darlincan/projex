"""MODÈLE pour ajouter une NOUVELLE méthode au benchmark (DUSt3R, MASt3R et MUSt3R sont déjà intégrés).

1. Ajouter le code officiel en sous-module :  git submodule add <url> third_party/<methode>
2. Copier ce fichier en scripts/run_<methode>.py et remplir `reconstruct()`.
3. Lancer :  poetry run python scripts/run_benchmark.py --method <methode>

Tout le reste (séquences, ordre des images, chronométrage, mémoire GPU, nettoyage, format de
sortie, évaluation, comparaison) est géré par src/uw_recon/runner.py, de façon identique pour tous.
Exemples complets : scripts/run_mast3r.py et scripts/run_must3r.py.

Règles du protocole : images de benchmark/<SEQ>/<variante>/ uniquement, 512 px sur le côté long,
JAMAIS de poses de vérité terrain données au modèle.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD = "nouvelle_methode"   # = nom du fichier run_<METHOD>.py et du dossier third_party/<METHOD>
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / METHOD))
from uw_recon.runner import run  # noqa: E402


def add_args(p):
    """Options propres à la méthode (transmises par run_benchmark.py --extra "...")."""
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "poids.pth"))


def reconstruct(files: list[str], args, cfg) -> dict:
    """files : chemins des images, DANS L'ORDRE du benchmark. Doit renvoyer :
        poses_c2w   (N,4,4) caméra->monde, convention OpenCV, même ordre que `files`
        intrinsics  (N,3,3) en pixels de l'image de taille image_size
        image_size  (W, H) des images vues par le réseau (ex. (512, 384))
        points      (P,3) et colors (P,3) uint8 : nuage de points final
        metric      True si la méthode prédit une échelle réelle
    """
    raise NotImplementedError


if __name__ == "__main__":
    run(METHOD, reconstruct, __doc__, add_args)
