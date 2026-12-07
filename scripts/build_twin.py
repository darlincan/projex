"""PHASE 2 : construit le jumeau numérique (nuage propre + maillage) à partir d'un run.

    poetry run python scripts/build_twin.py outputs/must3r/ZONE/twin_undist
    poetry run python scripts/build_twin.py <run> --compare outputs/mastr3r/ZONE/control   # accord entre 2 méthodes

Entrée : un dossier de run au format standard (cloud.ply, poses_c2w.npy, meta.json), déjà évalué
(scripts/evaluate.py). Sortie dans <run>/twin/ :
    twin_cloud.ply     nuage nettoyé, en mètres, dans le repère de la navigation
    twin_mesh.ply/.glb maillage de Poisson du même nuage (.glb : ouvrable dans un navigateur, Blender...)
    twin_cloud_model_frame.ply  le même nuage dans le repère et l'échelle propres du modèle
    twin_report.json   chiffres du jumeau (taille, densité, échelle, accord entre méthodes)
    twin_views.png     vues de dessus et de côté

Mise à l'échelle : la forme vient uniquement des images ; l'échelle et le repère viennent des poses
de navigation du jeu de données (une similitude Sim(3) estimée sur les centres des caméras), comme en
photogrammétrie sous-marine où l'on géoréférence avec la navigation ou des repères. Raison : l'échelle
propre des modèles varie de x0,3 à x1,5 selon la séquence (voir le rapport, sections 7 à 9).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
import trimesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.cloud import clean_cloud  # noqa: E402
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.io import load_prediction  # noqa: E402
from uw_recon.metrics import apply_sim3, cloud_metrics, umeyama  # noqa: E402

STATUE_GT = np.array([-1.98, 3.06, -4.17])  # position triangulée de la statue (repère GT, m)


def load_run(run: Path):
    meta, poses, _ = load_prediction(run)
    pc = trimesh.load(run / "cloud.ply")
    pts = np.asarray(pc.vertices, dtype=np.float64)
    cols = np.asarray(pc.colors)[:, :3].astype(np.uint8) if pc.colors is not None and len(pc.colors) else None
    return meta, poses, pts, cols


def gt_sim3(run: Path, meta: dict, poses: np.ndarray):
    """Sim(3) modèle -> GT estimée sur les centres des caméras (même calcul que evaluate.py)."""
    cfg = load_config()
    seq = Sequence(Path(cfg["benchmark"]["root"]) / meta["sequence"])
    return umeyama(poses[:, :3, 3], seq.gt_poses[:, :3, 3], with_scale=True)


def crop_near_cameras(pts, cols, cam_centers, max_dist):
    """Retire les points plus loin que max_dist de toute caméra (fond lointain, eau, bruit)."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(cam_centers).query(pts, k=1, workers=-1)
    keep = d <= max_dist
    return pts[keep], (cols[keep] if cols is not None else None)


def poisson_mesh(pts, cols, depth: int, density_quantile: float):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    if cols is not None:
        pcd.colors = o3d.utility.Vector3dVector(cols / 255.0)
    spacing = float(np.mean(pcd.compute_nearest_neighbor_distance()))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6 * spacing, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(15)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, density_quantile))  # surfaces inventées
    mesh = mesh.crop(pcd.get_axis_aligned_bounding_box())
    mesh.remove_unreferenced_vertices()
    return mesh, spacing


def layer_thickness(pts, cell=0.10, exclude_center=None, exclude_radius=1.0, min_pts=30):
    """Épaisseur apparente du fond : pour chaque case de 10 cm (vue de dessus), écart entre les
    percentiles 10 et 90 de l'altitude. Un fond reconstruit d'un seul tenant donne quelques cm ; des
    passages mal recalés entre eux donnent plusieurs couches, donc une épaisseur bien plus grande.
    La statue (relief vertical réel) est exclue."""
    p = pts
    if exclude_center is not None:
        p = p[np.linalg.norm(p[:, :2] - exclude_center[:2], axis=1) > exclude_radius]
    ij = np.floor(p[:, :2] / cell).astype(np.int64)
    key = (ij[:, 0] - ij[:, 0].min()) * 1_000_003 + (ij[:, 1] - ij[:, 1].min())
    order = np.argsort(key); key, z = key[order], p[order, 2]
    cuts = np.flatnonzero(np.diff(key)) + 1
    th = [np.percentile(g, 90) - np.percentile(g, 10) for g in np.split(z, cuts) if len(g) >= min_pts]
    th = np.array(th)
    return {"median_m": float(np.median(th)), "p90_m": float(np.percentile(th, 90)), "n_cells": int(len(th))}


def views_png(pts, cols, cams, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    sel = np.random.default_rng(0).choice(len(pts), min(len(pts), 150_000), replace=False)
    c = cols[sel] / 255.0 if cols is not None else "k"
    for a, (i, j, lab) in zip(ax, [(0, 1, "dessus (x, y)"), (0, 2, "côté (x, z)")]):
        a.scatter(pts[sel, i], pts[sel, j], c=c, s=0.3, linewidths=0)
        a.plot(cams[:, i], cams[:, j], "r.", ms=2, label="caméras")
        a.set_aspect("equal"); a.set_title(lab); a.set_xlabel("m"); a.legend(loc="upper right")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--voxel", type=float, default=0.01, help="taille des voxels en m (défaut 1 cm)")
    ap.add_argument("--max-cam-dist", type=float, default=4.0,
                    help="garde les points à moins de X m d'une caméra (visibilité sous l'eau limitée)")
    ap.add_argument("--poisson-depth", type=int, default=10)
    ap.add_argument("--density-quantile", type=float, default=0.05)
    ap.add_argument("--max-triangles", type=int, default=1_000_000)
    ap.add_argument("--crop-radius", type=float, default=None,
                    help="ne garde que les points à moins de R m de la statue (jumeau de la statue seule)")
    ap.add_argument("--out-name", default="twin", help="sous-dossier de sortie (défaut : twin)")
    ap.add_argument("--compare", type=Path, default=None,
                    help="run d'une autre méthode sur la même zone, dont le jumeau est déjà construit")
    args = ap.parse_args()

    run = args.run.resolve()
    out = run / args.out_name
    out.mkdir(exist_ok=True)
    meta, poses, pts, cols = load_run(run)
    s, R, t = gt_sim3(run, meta, poses)
    print(f"{run.relative_to(ROOT)} : {len(pts):,} points bruts | échelle du modèle vers les mètres x{s:.3f}")

    # 0. mise à l'échelle et géoréférencement par la NAVIGATION (poses de caméra du jeu de données) :
    #    l'échelle propre des modèles n'est pas assez fiable (x0,3 à x1,5 selon la séquence).
    #    La géométrie (forme, détails) vient uniquement des images.
    p = apply_sim3(s, R, t, pts)
    cams = apply_sim3(s, R, t, poses[:, :3, 3])

    # 1. nettoyage, en mètres
    p, c = crop_near_cameras(p, cols, cams, args.max_cam_dist)
    if args.crop_radius:
        m = np.linalg.norm(p - STATUE_GT, axis=1) < args.crop_radius
        p, c = p[m], (c[m] if c is not None else None)
    p, c = clean_cloud(p, c, voxel=args.voxel, nb_neighbors=20, std_ratio=2.0)
    print(f"  nuage : {len(p):,} points (voxel {args.voxel * 100:.0f} cm, < {args.max_cam_dist} m des caméras)")
    trimesh.PointCloud(p, colors=c).export(out / "twin_cloud.ply")
    inv = apply_sim3(1 / s, R.T, -(R.T @ t) / s, p)  # même nuage dans le repère et l'échelle du modèle
    trimesh.PointCloud(inv, colors=c).export(out / "twin_cloud_model_frame.ply")

    # 2. maillage (allégé pour rester manipulable)
    mesh, spacing = poisson_mesh(p, c, args.poisson_depth, args.density_quantile)
    if len(mesh.triangles) > args.max_triangles:
        mesh = mesh.simplify_quadric_decimation(args.max_triangles)
    mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(str(out / "twin_mesh.ply"), mesh)
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                         vertex_colors=(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
                         if mesh.has_vertex_colors() else None, process=False)
    tm.export(out / "twin_mesh.glb")
    print(f"  maillage : {len(mesh.vertices):,} sommets, {len(mesh.triangles):,} triangles")
    views_png(p, c, cams, out / "twin_views.png", f"{meta['method']} / {meta['sequence']} / {run.name} (m)")

    ext = np.percentile(p, 99, axis=0) - np.percentile(p, 1, axis=0)
    rep = {
        "run": str(run.relative_to(ROOT)), "method": meta["method"], "sequence": meta["sequence"],
        "n_images": int(len(poses)), "n_points_raw": int(len(pts)), "n_points_twin": int(len(p)),
        "n_mesh_vertices": int(len(mesh.vertices)), "n_mesh_triangles": int(len(mesh.triangles)),
        "extent_m": [round(float(e), 2) for e in ext],
        "mean_point_spacing_m": float(spacing),
        "points_within_1m_of_statue": int((np.linalg.norm(p - STATUE_GT, axis=1) < 1.0).sum()),
        "model_scale_to_metres": float(s),
        "seabed_layer_thickness": layer_thickness(p, exclude_center=STATUE_GT),
    }
    print("  épaisseur apparente du fond (case 10 cm, P90-P10) :", rep["seabed_layer_thickness"])
    if args.compare:  # accord géométrique avec le jumeau d'une autre méthode (déjà construit)
        other = trimesh.load(args.compare.resolve() / "twin" / "twin_cloud.ply")
        q = np.asarray(other.vertices)
        for thr in (0.05, 0.10, 0.20):
            rep[f"agreement@{int(thr * 100)}cm"] = cloud_metrics(p, q, thr)
        rep["compared_with"] = str(args.compare)
        print("  accord :", {k: round(v["chamfer_m"], 3) for k, v in rep.items() if k.startswith("agree")},
              {k: round(list(v.values())[-1], 3) for k, v in rep.items() if k.startswith("agree")})
    (out / "twin_report.json").write_text(json.dumps(rep, indent=2))
    print(f"  -> {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
