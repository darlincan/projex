"""Squelette COMMUN des scripts run_<methode>.py.

Chaque méthode fournit seulement une fonction :

    def reconstruct(files: list[str], args, cfg) -> dict:
        return {"poses_c2w": (N,4,4), "intrinsics": (N,3,3), "image_size": (W, H),
                "points": (P,3), "colors": (P,3) uint8, "metric": bool,
                "runtime_s": {...} (optionnel), "params": {...} (optionnel)}

et éventuellement ses options propres (`add_args(parser)`). Tout le reste
(séquence, ordre des images, chronométrage, mémoire GPU, nettoyage,
écriture au format standard) est géré ici, de façon identique pour tous.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .cloud import clean_cloud
from .config import PROJECT_ROOT, load_config
from .dataset import Sequence
from .io import Prediction, save_prediction

IMG_EXT = {".jpg", ".jpeg", ".png"}


def base_parser(method: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sequence", help="Séquence du benchmark (T5, S20, M50, SIRENE, L200)")
    src.add_argument("--images", type=Path, help="Dossier d'images quelconque (pas d'évaluation possible)")
    p.add_argument("--variant", default="raw", help="Prétraitement : raw, wb, clahe, uwcc, undist, undist_uwcc")
    p.add_argument("--name", default="run", help="Nom du run (sous-dossier de sortie)")
    p.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "outputs" / method)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--size", type=int, default=512, help="Résolution réseau (côté long)")
    p.add_argument("--min-conf", type=float, default=None, help="Seuil de confiance des points (défaut propre à la méthode)")
    p.add_argument("--clean", action="store_true", help="Nettoyage statistique du nuage final")
    return p


def resolve_inputs(args, cfg) -> tuple[list[str], list[str], str]:
    if args.sequence:
        seq = Sequence(Path(cfg["benchmark"]["root"]) / args.sequence)
        return seq.image_paths(args.variant), seq.labels, seq.name
    files = sorted(str(f) for f in args.images.iterdir()
                   if f.suffix.lower() in IMG_EXT and not f.name.startswith("."))
    return files, [Path(f).stem for f in files], args.images.name


def run(method: str, reconstruct: Callable, description: str, add_args: Callable | None = None):
    parser = base_parser(method, description)
    if add_args:
        add_args(parser)
    args = parser.parse_args()
    cfg = load_config()
    files, labels, seq_name = resolve_inputs(args, cfg)
    out_dir = args.out_root / seq_name / args.name
    print(f"[{method}] {args.device} | {seq_name} / {args.variant} ({len(files)} images) -> {out_dir}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    r = reconstruct(files, args, cfg)
    total = time.time() - t0

    pts, cols = r.get("points"), r.get("colors")
    if args.clean and pts is not None and len(pts):
        pts, cols = clean_cloud(pts, cols)
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    params.update(r.get("params", {}))
    pred = Prediction(
        poses_c2w=np.asarray(r["poses_c2w"], dtype=np.float64),
        intrinsics=np.asarray(r["intrinsics"], dtype=np.float64),
        labels=labels, method=method, sequence=seq_name,
        variant=args.variant if args.sequence else "custom",
        intrinsics_image_size=tuple(int(v) for v in r["image_size"]),
        metric=bool(r.get("metric", False)),
        runtime_s={**r.get("runtime_s", {}), "total": round(total, 1)},
        peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None,
        params=json.loads(json.dumps(params, default=str)),
        points=pts, colors=cols,
    )
    save_prediction(pred, out_dir)
    if "save_extra" in r:   # fichiers propres à la méthode (ex. views.npz de MUSt3R)
        r["save_extra"](out_dir)
    n = 0 if pts is None else len(pts)
    print(f"[{method}] {n:,} points, {total:.0f} s -> {out_dir}")
    if args.sequence:
        print(f"Évaluer : poetry run python scripts/evaluate.py {out_dir.relative_to(PROJECT_ROOT)}")
