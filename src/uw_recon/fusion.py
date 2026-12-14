"""Cartes de points PAR VUE et fusion en un nuage (jumeau numérique).

Les modèles pointmaps prédisent, pour chaque image, un point 3D par pixel. Le nuage d'un run
est la fusion de ces cartes. Deux défauts dégradent cette fusion :
  1. les « rideaux » : aux discontinuités de profondeur (bord d'un objet devant le fond),
     le réseau interpole des points entre le premier plan et le fond ;
  2. les erreurs de pose : chaque vue dépose sa copie de la surface, décalée.
Garder les cartes dans le repère de la CAMÉRA (views.npz) permet de les refusionner
avec d'autres poses (poses affinées par ajustement de faisceaux, sous-cartes recalées...).

views.npz :
    pts_cam  (N,H,W,3) float16  points dans le repère de chaque caméra (unité du modèle)
    conf     (N,H,W)   float16  confiance par pixel
    colors   (N,H,W,3) uint8
"""
from pathlib import Path

import numpy as np


def to_camera_frame(pts_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    R, t = c2w[:3, :3], c2w[:3, 3]
    return (pts_world - t) @ R


def save_views(path: Path, pts_cam: list, conf: list, colors: list):
    np.savez_compressed(path, pts_cam=np.stack(pts_cam).astype(np.float16),
                        conf=np.stack(conf).astype(np.float16), colors=np.stack(colors).astype(np.uint8))


def load_views(path: Path) -> dict:
    v = np.load(path)
    return {k: v[k] for k in v.files}


def depth_edge_mask(depth: np.ndarray, rel: float = 0.03, dilate: int = 2) -> np.ndarray:
    """True sur les pixels proches d'une discontinuité de profondeur (« rideaux »).

    Un pixel est une discontinuité si sa profondeur diffère de plus de `rel` (relatif)
    d'un de ses 8 voisins ; on élargit ensuite la zone de `dilate` pixels.
    """
    import cv2
    d = depth.astype(np.float32)
    dmax = cv2.dilate(d, np.ones((3, 3), np.uint8))
    dmin = cv2.erode(d, np.ones((3, 3), np.uint8))
    edge = (dmax - dmin) > rel * np.maximum(d, 1e-6)
    if dilate > 0:
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((2 * dilate + 1,) * 2, np.uint8)) > 0
    return edge


def sparse_depth_scales(views: dict, sparse_path: Path, min_points: int = 30) -> tuple[np.ndarray, dict]:
    """Facteur d'échelle par vue = médiane(profondeur SfM / profondeur du modèle) aux points SfM.

    L'échelle des cartes de profondeur MUSt3R varie d'environ ±10 % d'une vue à l'autre ; ses propres
    poses compensent en partie, mais plus des poses affinées. sparse_depths.npz vient de refine_poses.py.
    """
    sp = np.load(sparse_path)
    H, W = views["conf"].shape[1:]
    sx = W / float(sp["image_size"][0])
    scales = np.ones(len(views["conf"]))
    spread = []
    for i in range(len(scales)):
        m = sp["view"] == i
        if m.sum() < min_points:
            continue
        u = np.clip((sp["uv"][m, 0] * sx).astype(int), 0, W - 1)
        v = np.clip((sp["uv"][m, 1] * sx).astype(int), 0, H - 1)
        zm = views["pts_cam"][i][v, u, 2].astype(np.float32)
        ok = zm > 0
        r = sp["depth"][m][ok] / zm[ok]
        if len(r) >= min_points:
            scales[i] = float(np.median(r))
            spread.append(float(np.subtract(*np.percentile(r, [75, 25])) / scales[i]))
    info = {"scale_median": float(np.median(scales)), "scale_p5": float(np.percentile(scales, 5)),
            "scale_p95": float(np.percentile(scales, 95)), "views_corrected": len(spread),
            "within_view_iqr_rel_median": float(np.median(spread)) if spread else None}
    return scales, info


def fuse(views: dict, poses_c2w: np.ndarray, min_conf: float, edge_rel: float | None = 0.03,
         edge_dilate: int = 2, max_depth: float | None = None, subsample: int = 1,
         depth_scales: np.ndarray | None = None):
    """Fusionne les cartes de points avec les poses données. Renvoie (points, couleurs uint8)."""
    pts, cols = [], []
    for i, T in enumerate(poses_c2w):
        pc = views["pts_cam"][i].astype(np.float32)
        if depth_scales is not None:
            pc = pc * depth_scales[i]
        m = views["conf"][i].astype(np.float32) >= min_conf
        z = pc[..., 2]
        m &= z > 0
        if edge_rel:
            m &= ~depth_edge_mask(z, edge_rel, edge_dilate)
        if max_depth:
            m &= z < max_depth
        if subsample > 1:
            sm = np.zeros_like(m); sm[::subsample, ::subsample] = True; m &= sm
        p = pc[m] @ T[:3, :3].T + T[:3, 3]
        pts.append(p); cols.append(views["colors"][i][m])
    return np.concatenate(pts), np.concatenate(cols)
