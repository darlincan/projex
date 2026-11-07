"""Vérifie que l'arborescence du projet est correcte AVANT de lancer le benchmark.

    poetry run python scripts/check_setup.py                  # données + benchmark
    poetry run python scripts/check_setup.py --method mast3r  # + script et sorties de la méthode

Chaque ligne affiche [OK] ou [MANQUE], avec la commande pour corriger le problème.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402

ok_all = True


def check(cond: bool, what: str, fix: str = ""):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'OK' if cond else 'MANQUE'}] {what}" + ("" if cond or not fix else f"\n           -> {fix}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default=None, choices=["dust3r", "mast3r", "must3r"])
    args = ap.parse_args()
    cfg = load_config()

    print("Données brutes (à télécharger depuis https://www.seanoe.org/data/00868/97987/)")
    img_dir = Path(cfg["dataset"]["images_dir"])
    n = len(list(img_dir.glob("*.JPG"))) if img_dir.is_dir() else 0
    check(n == 1244, f"{img_dir.relative_to(ROOT)}/ : {n}/1244 images .JPG", "python scripts/download_data.py")
    xml = Path(cfg["dataset"]["gt_poses_xml"])
    check(xml.is_file(), f"{xml.relative_to(ROOT)} (poses de vérité terrain)", "python scripts/download_data.py")

    print("Benchmark commun")
    root = Path(cfg["benchmark"]["root"])
    for seq in cfg["sequences"]:
        d = root / seq
        missing = [v for v in cfg["preprocessing"] if not (d / v).is_dir()]
        check((d / "gt_poses.npy").is_file() and not missing,
              f"benchmark/{seq}/" + (f" (variantes manquantes : {missing})" if missing else ""),
              f"poetry run python scripts/prepare_benchmark.py --sequences {seq}")

    print("Outils communs")
    for f in ["src/uw_recon/io.py", "src/uw_recon/metrics.py", "scripts/evaluate.py",
              "scripts/compare.py", "scripts/run_benchmark.py"]:
        check((ROOT / f).is_file(), f, "récupérer la dernière version du dépôt commun (git pull)")

    if args.method:
        from download_checkpoints import CHECKPOINTS  # même dossier scripts/
        print(f"Méthode « {args.method} »")
        script = ROOT / "scripts" / f"run_{args.method}.py"
        check(script.is_file(), f"scripts/run_{args.method}.py", "git pull (le script fait partie du dépôt)")
        tp = ROOT / "third_party" / args.method / args.method
        check(tp.is_dir(), f"third_party/{args.method}/ (code officiel, sous-module git)",
              "git submodule update --init --recursive")
        if args.method != "dust3r":
            sub = ROOT / "third_party" / args.method / "dust3r" / "dust3r"
            check(sub.is_dir(), f"third_party/{args.method}/dust3r/ (copie de dust3r propre à {args.method})",
                  "git submodule update --init --recursive")
        for url in CHECKPOINTS.get(args.method, []):
            f = ROOT / "checkpoints" / url.rsplit("/", 1)[-1]
            check(f.is_file(), f"checkpoints/{f.name}",
                  f"python scripts/download_checkpoints.py --method {args.method}")

    print("\nTout est prêt." if ok_all else "\nCorrige les points [MANQUE] ci-dessus.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
