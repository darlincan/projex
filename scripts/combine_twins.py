"""Combine deux jumeaux de la même zone : un PRINCIPAL précis mais troué (MVS) et un jumeau de
REMPLISSAGE complet mais plus bruité (MUSt3R). Les trous du principal sont bouchés avec le remplissage.

    poetry run python scripts/combine_twins.py \
        --primary outputs/kaggle_phase4/outputs/must3r/ZONE/twin_views_ba_mvs/twin \
        --fill outputs/must3r/ZONE/statue_ba/twin --out outputs/must3r/ZONE/statue_mvs_fill/twin

Étapes (tout est en mètres, dans le repère de la navigation, comme twin_cloud.ply) :
  1. recalage fin du remplissage sur le principal (ICP point-à-plan, sur la partie commune) : les deux
     jumeaux viennent de runs différents, donc ils peuvent être décalés de quelques cm ;
  2. on ne garde du remplissage que les points à plus de --hole cm de tout point du principal
     (= les trous) : là où le principal existe, c'est lui qui fait foi ;
  3. les couleurs du remplissage sont ramenées à celles du principal (correction linéaire par canal,
     estimée sur les paires de points voisins), pour éviter un patchwork de teintes ;
  4. maillage de Poisson du nuage combiné (même réglage que build_twin.py).
Sortie : <out>/twin_cloud.ply, twin_mesh.ply/.glb, twin_report.json, twin_views.png
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_twin", ROOT / "scripts" / "build_twin.py")
bt = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(bt)


def load(twin: Path):
    pc = trimesh.load(twin / "twin_cloud.ply")
    p = np.asarray(pc.vertices, dtype=np.float64)
    c = np.asarray(pc.colors)[:, :3].astype(np.float64)
    return p, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primary", type=Path, required=True, help="dossier twin/ précis (MVS)")
    ap.add_argument("--fill", type=Path, required=True, help="dossier twin/ de remplissage (MUSt3R)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hole", type=float, default=0.06, help="distance (m) au-delà de laquelle c'est un trou")
    ap.add_argument("--icp-dist", type=float, default=0.05, help="distance max des paires ICP (m)")
    ap.add_argument("--icp", action="store_true", help="recalage ICP du remplissage (désactivé par défaut :"
                    " les deux jumeaux sont déjà dans le repère de la navigation)")
    ap.add_argument("--smooth", type=int, default=30,
                    help="lissage du remplissage : projection sur le plan local de k voisins (0 = aucun)")
    ap.add_argument("--statue-guard", type=float, default=0.5,
                    help="pas de remplissage à moins de R m (horizontalement) de la statue, au-dessus du fond :"
                         " la statue vient du MVS seul (Poisson comble ses petits trous)")
    ap.add_argument("--poisson-depth", type=int, default=10)
    ap.add_argument("--density-quantile", type=float, default=0.05)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    P, Pc = load(args.primary)
    F, Fc = load(args.fill)
    print(f"principal {len(P):,} points | remplissage {len(F):,} points")

    # 1. ICP point-à-plan remplissage -> principal
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(F))
    d0, _ = cKDTree(P).query(F, workers=-1)
    T = np.eye(4)
    for dist in ((args.icp_dist * 2, args.icp_dist) if args.icp else ()):
        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, dist, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        T = reg.transformation
    F = F @ T[:3, :3].T + T[:3, 3]
    d1, idx = cKDTree(P).query(F, workers=-1)
    shift = float(np.linalg.norm(T[:3, :3] @ bt.STATUE_GT + T[:3, 3] - bt.STATUE_GT))  # déplacement à la statue
    fitness = float(reg.fitness) if args.icp else None
    print(f"ICP : décalage {shift * 100:.1f} cm, rotation {np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))):.2f}°,"
          f" écart médian {np.median(d0) * 100:.1f} -> {np.median(d1) * 100:.1f} cm")

    # 2. trous (hors statue), puis lissage des points de remplissage gardés
    hole = d1 > args.hole
    if args.statue_guard:
        r = np.linalg.norm(P[:, :2] - bt.STATUE_GT[:2], axis=1)
        seabed_z = np.median(P[(r > 0.7) & (r < 1.5), 2])                # fond autour de la statue (z vers le haut)
        on_statue = (np.linalg.norm(F[:, :2] - bt.STATUE_GT[:2], axis=1) < args.statue_guard) & (F[:, 2] > seabed_z + 0.15)
        hole &= ~on_statue
    if args.smooth:
        _, nb = cKDTree(F).query(F[hole], k=args.smooth, workers=-1)
        Q = F[nb]; mu = Q.mean(1); X = Q - mu[:, None]
        n = np.linalg.svd(X, full_matrices=False)[2][:, -1]          # normale = plus petite direction
        F = F.copy(); F[hole] -= ((F[hole] - mu) * n).sum(1, keepdims=True) * n
    near = d1 < 0.02
    # 3. couleurs : c_principal ≈ a * c_remplissage + b, par canal, sur les paires proches
    Fc2 = Fc.copy()
    for ch in range(3):
        A = np.c_[Fc[near, ch], np.ones(near.sum())]
        a, b = np.linalg.lstsq(A, Pc[idx[near], ch], rcond=None)[0]
        Fc2[:, ch] = a * Fc[:, ch] + b
    Fc2 = np.clip(Fc2, 0, 255)
    p = np.vstack([P, F[hole]]); c = np.vstack([Pc, Fc2[hole]]).astype(np.uint8)
    print(f"remplissage : {hole.sum():,} points ajoutés ({hole.mean() * 100:.0f} % du jumeau MUSt3R, "
          f"{hole.sum() / len(p) * 100:.0f} % du nuage combiné)")
    trimesh.PointCloud(p, colors=c).export(args.out / "twin_cloud.ply")

    # 4. maillage
    mesh, spacing = bt.poisson_mesh(p, c, args.poisson_depth, args.density_quantile)
    mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(str(args.out / "twin_mesh.ply"), mesh)
    trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                    vertex_colors=(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8),
                    process=False).export(args.out / "twin_mesh.glb")
    print(f"maillage : {len(mesh.vertices):,} sommets, {len(mesh.triangles):,} triangles")
    bt.views_png(p, c, np.zeros((0, 3)), args.out / "twin_views.png", "MVS + remplissage MUSt3R (m)")

    rep = {"primary": str(args.primary), "fill": str(args.fill), "hole_m": args.hole,
           "icp_shift_m": shift, "icp_fitness": fitness,
           "median_gap_before_m": float(np.median(d0)), "median_gap_after_m": float(np.median(d1)),
           "n_primary": int(len(P)), "n_fill_added": int(hole.sum()), "n_points": int(len(p)),
           "n_mesh_triangles": int(len(mesh.triangles)), "mean_point_spacing_m": float(spacing),
           "seabed_layer_thickness": bt.layer_thickness(p, exclude_center=bt.STATUE_GT),
           "seabed_layer_thickness_primary": bt.layer_thickness(P, exclude_center=bt.STATUE_GT)}
    print("épaisseur du fond : combiné", {k: round(v, 3) for k, v in rep["seabed_layer_thickness"].items()},
          "| MVS seul", {k: round(v, 3) for k, v in rep["seabed_layer_thickness_primary"].items()})
    (args.out / "twin_report.json").write_text(json.dumps(rep, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
