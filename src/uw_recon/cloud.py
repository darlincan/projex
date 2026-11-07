"""Post-traitement commun du nuage de points (production du jumeau numérique)."""
import numpy as np
import open3d as o3d


def clean_cloud(points: np.ndarray, colors: np.ndarray | None, voxel: float | None = None,
                nb_neighbors: int = 20, std_ratio: float = 2.0):
    """Sous-échantillonnage par voxels (optionnel) + suppression statistique des points aberrants.

    voxel : taille des voxels dans l'unité du nuage. None => auto (1/1000 de l'étendue).
    Renvoie (points, couleurs uint8).
    """
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    if voxel is None:
        ext = np.percentile(points, 98, axis=0) - np.percentile(points, 2, axis=0)
        voxel = float(np.linalg.norm(ext)) / 1000
    if voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    pts = np.asarray(pcd.points)
    cols = (np.asarray(pcd.colors) * 255).astype(np.uint8) if colors is not None else None
    return pts, cols
