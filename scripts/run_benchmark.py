"""Lance AUTOMATIQUEMENT tout le benchmark pour une méthode : reconstruction, évaluation, comparaison.

    poetry run python scripts/run_benchmark.py --method mast3r                     # plan par défaut
    poetry run python scripts/run_benchmark.py --method must3r --sequences S20 --variants raw uwcc
    poetry run python scripts/run_benchmark.py --method dust3r --sequences SIRENE --variants undist_uwcc \
        --name adapted --extra "--retrieval-k 3 --focal prior --clean"
    poetry run python scripts/run_benchmark.py --method mast3r --dry-run           # affiche sans exécuter

Pour chaque (séquence, variante) :
    1. scripts/run_<method>.py --sequence SEQ --variant VAR --name <name>_<VAR> [extra]
       -> outputs/<method>/<SEQ>/<name>_<VAR>/
    2. scripts/evaluate.py sur ce dossier -> metrics.json, trajectory.png
Puis scripts/compare.py -> results/comparison.{csv,md}

Un run déjà évalué (metrics.json présent) est sauté : on peut relancer après une interruption.
Le seul prérequis est scripts/run_<method>.py, qui accepte --sequence, --variant et --name
(voir scripts/run_method_template.py).
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402

# Plan d'expériences COMMUN (le même pour les 3 méthodes), du moins cher au plus cher.
DEFAULT_PLAN = [
    ("S20", ["raw", "wb", "clahe", "uwcc", "undist", "undist_uwcc"]),   # ablation des prétraitements
    ("M50", ["raw", "undist_uwcc"]),                                     # comparaison principale
    ("SIRENE", ["raw", "undist_uwcc"]),                                  # objet d'intérêt + boucles
    ("L200", ["undist_uwcc"]),                                           # longue séquence
]


def run(cmd: list[str], dry: bool, log: Path | None = None) -> bool:
    print("  $", " ".join(shlex.quote(c) for c in cmd))
    if dry:
        return True
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"  !! échec (code {r.returncode})" + (f", voir {log}" if log else ""))
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="dust3r, mast3r ou must3r (=> scripts/run_<method>.py)")
    ap.add_argument("--sequences", nargs="*", default=None, help="Par défaut : le plan commun")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--name", default="base", help="Préfixe du nom des runs")
    ap.add_argument("--extra", default="", help="Options spécifiques à la méthode, entre guillemets")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    script = ROOT / "scripts" / f"run_{args.method}.py"
    if not script.is_file():
        raise SystemExit(f"{script} introuvable : cp scripts/run_method_template.py {script.relative_to(ROOT)}")
    cfg = load_config()
    if args.sequences:
        plan = [(s, args.variants or cfg["preprocessing"]) for s in args.sequences]
    else:
        plan = [(s, args.variants or v) for s, v in DEFAULT_PLAN]

    py = sys.executable
    t0 = time.time()
    failures = []
    for seq, variants in plan:
        if not (Path(cfg["benchmark"]["root"]) / seq / "gt_poses.npy").exists():
            run([py, "scripts/prepare_benchmark.py", "--sequences", seq], args.dry_run)
        for v in variants:
            name = f"{args.name}_{v}"
            out = ROOT / "outputs" / args.method / seq / name
            print(f"\n=== {args.method} | {seq} | {v} -> {out.relative_to(ROOT)}")
            if (out / "metrics.json").exists():
                print("  déjà fait (metrics.json présent) : sauté")
                continue
            cmd = [py, str(script), "--sequence", seq, "--variant", v, "--name", name, *shlex.split(args.extra)]
            if not run(cmd, args.dry_run, ROOT / "outputs" / "logs" / f"{args.method}_{seq}_{name}.log"):
                failures.append(f"{seq}/{v}")
                continue
            run([py, "scripts/evaluate.py", str(out)], args.dry_run)

    if not args.dry_run:
        run([py, "scripts/compare.py"], False)
    print(f"\nTerminé en {(time.time() - t0) / 60:.1f} min." + (f" Échecs : {failures}" if failures else ""))


if __name__ == "__main__":
    main()
