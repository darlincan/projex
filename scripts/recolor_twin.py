"""Recolore un jumeau avec les couleurs NATURELLES des photos (images « undist », sans correction de
couleur), sans toucher à la géométrie.

    poetry run python scripts/recolor_twin.py outputs/kaggle_phase7/outputs/must3r/FULL/merged_ba_mvs \
        --colmap outputs/kaggle_phase5/outputs/must3r/FULL/merged_ba/colmap

Principe : chaque point de <run>/twin/twin_cloud.ply (mètres, repère de la navigation) est projeté
dans les photos proches où il est VISIBLE (tampon de profondeur : on ignore les photos où un autre
point le cache). Sa couleur est la moyenne des pixels obtenus, pondérée pour favoriser les photos
prises de près et de face (moins d'eau traversée, donc moins de voile bleu-vert).
Poses et focale : celles du modèle COLMAP affiné (refine_poses.py), ramené dans le repère de la
navigation par une similitude sur les centres des caméras (comme build_twin.py).
Sortie : <run>/twin_natural/ (twin_cloud.ply, twin_mesh.ply/.glb, recolor_report.json).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.metrics import umeyama  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run dont le jumeau twin/ est déjà construit")
    ap.add_argument("--colmap", type=Path, default=None, help="modèle COLMAP (défaut : <run>/colmap)")
    ap.add_argument("--twin", default="twin")
    ap.add_argument("--variant", default="undist", help="images sources des couleurs")
    ap.add_argument("--max-dist", type=float, default=3.0, help="photos à moins de X m du point (m)")
    ap.add_argument("--depth-tol", type=float, default=0.03, help="tolérance de visibilité (m)")
    ap.add_argument("--zbuf-scale", type=int, default=4, help="tampon de profondeur 1/n de la résolution")
    args = ap.parse_args()

    run = args.run.resolve()
    meta = json.loads((run / "meta.json").read_text())
    seq = Sequence(Path(load_config()["benchmark"]["root"]) / meta["sequence"])
    src_dir = args.twin_dir = run / args.twin
    pc = trimesh.load(src_dir / "twin_cloud.ply")
    P = np.asarray(pc.vertices, dtype=np.float64)
    old = np.asarray(pc.colors)[:, :3]

    rec = pycolmap.Reconstruction(args.colmap or run / "colmap")
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = cam.params[:4]
    W, H = cam.width, cam.height
    gt = {lab: T for lab, T in zip(seq.labels, seq.gt_poses)}
    ims = [im for im in rec.images.values() if im.name[:-4] in gt]
    C = np.stack([im.projection_center() for im in ims])
    G = np.stack([gt[im.name[:-4]][:3, 3] for im in ims])
    s, Rs, ts = umeyama(C, G, with_scale=True)                  # COLMAP -> navigation (m)

    acc = np.zeros((len(P), 3)); wsum = np.zeros(len(P)); nview = np.zeros(len(P), int)
    tree = cKDTree(P)
    centre = P.mean(0); radius = np.linalg.norm(P - centre, axis=1).max()
    used = 0
    for im in ims:
        Rcw = im.cam_from_world().rotation.matrix(); tcw = im.cam_from_world().translation
        Rc2w = Rs @ Rcw.T                                       # orientation caméra -> navigation
        Cn = s * Rs @ im.projection_center() + ts               # centre en navigation (m)
        if np.linalg.norm(Cn - centre) > radius + args.max_dist:
            continue
        sel = np.array(tree.query_ball_point(Cn, args.max_dist), dtype=int)
        if len(sel) == 0:
            continue
        q = (P[sel] - Cn) @ Rc2w                                # coordonnées caméra (m)
        z = q[:, 2]
        ok = z > 0.1
        u = fx * q[:, 0] / np.where(ok, z, 1) + cx
        v = fy * q[:, 1] / np.where(ok, z, 1) + cy
        ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        if ok.sum() < 50:
            continue
        sel, z, u, v = sel[ok], z[ok], u[ok], v[ok]
        # tampon de profondeur à basse résolution : le point le plus proche par case gagne
        k = args.zbuf_scale
        ub, vb = (u // k).astype(int), (v // k).astype(int)
        zb = np.full((H // k + 1, W // k + 1), np.inf)
        np.minimum.at(zb, (vb, ub), z)
        vis = z <= zb[vb, ub] + args.depth_tol
        if vis.sum() < 50:
            continue
        img = cv2.imread(str(seq.root / args.variant / im.name))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
        sel, z, u, v = sel[vis], z[vis], u[vis], v[vis]
        col = img[np.round(v).astype(int), np.round(u).astype(int)]
        # poids : proche (moins d'eau) et de face (pixel bien résolu), bords d'image évités
        edge = np.minimum.reduce([u, W - u, v, H - v]) / (0.5 * min(W, H))
        w = np.clip(edge, 0.05, 1.0) / z ** 2
        np.add.at(acc, sel, col * w[:, None]); np.add.at(wsum, sel, w); np.add.at(nview, sel, 1)
        used += 1

    seen = wsum > 0
    new = old.astype(np.float64).copy()
    new[seen] = acc[seen] / wsum[seen, None]
    new = np.clip(new, 0, 255).astype(np.uint8)
    print(f"{used} photos utilisées | {seen.mean() * 100:.1f} % des points recolorés "
          f"| {np.median(nview[seen]):.0f} vues par point (médiane)")

    out = run / f"{args.twin}_natural"
    out.mkdir(exist_ok=True)
    trimesh.PointCloud(P, colors=new).export(out / "twin_cloud.ply")
    mesh = o3d.io.read_triangle_mesh(str(src_dir / "twin_mesh.ply"))
    _, nn = tree.query(np.asarray(mesh.vertices), workers=-1)
    mesh.vertex_colors = o3d.utility.Vector3dVector(new[nn] / 255.0)
    o3d.io.write_triangle_mesh(str(out / "twin_mesh.ply"), mesh)
    trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                    vertex_colors=new[nn], process=False).export(out / "twin_mesh.glb")
    rep = {"run": str(run.relative_to(ROOT)), "variant": args.variant, "photos_used": used,
           "recolored_fraction": float(seen.mean()), "views_per_point_median": float(np.median(nview[seen])),
           "sim3_colmap_to_nav_scale": float(s)}
    (out / "recolor_report.json").write_text(json.dumps(rep, indent=2))
    print(f"-> {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
