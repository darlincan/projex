"""Refusionne les cartes de points d'un run (views.npz) en un nouveau nuage, avec d'autres poses
ou d'autres filtres. Produit un run au format standard (évaluable, utilisable par build_twin.py).

    # filtres plus stricts sur le nuage d'origine
    poetry run python scripts/fuse_views.py outputs/must3r/ZONE/twin_views --min-conf 2 --name strict
    # poses affinées par ajustement de faisceaux (scripts/refine_poses.py) : l'échelle de chaque carte
    # de profondeur est alors recalée sur les points SfM (sparse_depths.npz, à côté des poses)
    poetry run python scripts/fuse_views.py outputs/must3r/ZONE/twin_views \
        --poses outputs/must3r/ZONE/twin_undist_ref1_ba/poses_c2w.npy --name twin_ba
    # statue seule (vues de la séquence STATUE)
    poetry run python scripts/fuse_views.py outputs/must3r/ZONE/twin_views --only-sequence STATUE --name statue

Le run d'origine doit avoir été lancé avec --save-views (MUSt3R).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.fusion import fuse, load_views, sparse_depth_scales  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--poses", type=Path, default=None, help="poses_c2w.npy à utiliser (défaut : celles du run)")
    ap.add_argument("--name", required=True, help="nom du nouveau run (à côté du run d'origine)")
    ap.add_argument("--min-conf", type=float, default=1.5)
    ap.add_argument("--edge-rel", type=float, default=0.03, help="0 = pas de filtre des « rideaux »")
    ap.add_argument("--edge-dilate", type=int, default=2)
    ap.add_argument("--max-depth", type=float, default=None, help="profondeur max (unité du modèle)")
    ap.add_argument("--only-sequence", default=None,
                    help="ne fusionner que les vues de cette séquence (ex. STATUE : vues proches de la statue)")
    ap.add_argument("--no-depth-scale", action="store_true",
                    help="ne pas recaler l'échelle de chaque vue sur les points SfM (sparse_depths.npz)")
    args = ap.parse_args()

    run = args.run.resolve()
    out = run.parent / args.name
    out.mkdir(exist_ok=True)
    views = load_views(run / "views.npz")
    poses = np.load(args.poses if args.poses else run / "poses_c2w.npy")
    assert len(poses) == len(views["pts_cam"]), (poses.shape, views["pts_cam"].shape)
    meta = json.loads((run / "meta.json").read_text())
    scales, scale_info = None, None
    sparse = args.poses.parent / "sparse_depths.npz" if args.poses else None
    if sparse is not None and sparse.exists() and not args.no_depth_scale:
        scales, scale_info = sparse_depth_scales(views, sparse)
        print("échelle par vue (SfM / modèle) :", {k: round(v, 3) if isinstance(v, float) else v
                                                  for k, v in scale_info.items()})
    if args.only_sequence:   # sous-ensemble de vues : on garde l'ordre du run d'origine
        from uw_recon.config import load_config
        from uw_recon.dataset import Sequence
        keep = set(Sequence(Path(load_config()["benchmark"]["root"]) / args.only_sequence).labels)
        sel = [i for i, lab in enumerate(meta["labels"]) if lab in keep]
        print(f"{len(sel)} vues sur {len(poses)} (séquence {args.only_sequence})")
        views = {k: v[sel] for k, v in views.items()}
        poses = poses[sel]
        scales = scales[sel] if scales is not None else None
    pts, cols = fuse(views, poses, args.min_conf, args.edge_rel or None, args.edge_dilate, args.max_depth,
                     depth_scales=scales)

    np.save(out / "poses_c2w.npy", np.load(args.poses if args.poses else run / "poses_c2w.npy"))
    shutil.copy(run / "intrinsics.npy", out / "intrinsics.npy")
    meta["params"]["fusion"] = {"source_run": str(run.relative_to(ROOT)), "poses": str(args.poses),
                                "min_conf": args.min_conf, "edge_rel": args.edge_rel,
                                "edge_dilate": args.edge_dilate, "max_depth": args.max_depth,
                                "only_sequence": args.only_sequence, "depth_scale": scale_info}
    meta["n_points"] = int(len(pts))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    trimesh.PointCloud(pts, colors=cols).export(out / "cloud.ply")
    for f in out.glob("metrics.json"):   # anciennes métriques périmées
        f.unlink()
    print(f"{len(pts):,} points -> {out.relative_to(ROOT)}")
    print(f"Évaluer : poetry run python scripts/evaluate.py {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
