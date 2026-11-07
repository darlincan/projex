"""Visualisation 3D interactive d'une prédiction au format standard (nuage + caméras).

    poetry run python scripts/visualize.py outputs/dust3r/S20/baseline_raw
    poetry run python scripts/visualize.py outputs/dust3r/S20/baseline_raw --gt   # + caméras GT alignées (vert)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.io import load_prediction  # noqa: E402
from uw_recon.metrics import umeyama  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir", type=Path)
    ap.add_argument("--gt", action="store_true", help="Afficher aussi les caméras GT (ramenées dans le repère prédit)")
    args = ap.parse_args()

    meta, poses, _ = load_prediction(args.pred_dir)
    geoms = [o3d.io.read_point_cloud(str(args.pred_dir / "cloud.ply"))]
    extent = np.linalg.norm(np.ptp(poses[:, :3, 3], axis=0)) or 1.0
    size = 0.03 * extent
    geoms += [o3d.geometry.TriangleMesh.create_coordinate_frame(size=size).transform(P) for P in poses]
    if args.gt:
        seq = Sequence(Path(load_config()["benchmark"]["root"]) / meta["sequence"])
        s, R, t = umeyama(seq.gt_poses[:, :3, 3], poses[:, :3, 3])   # GT -> repère prédit
        for c in s * seq.gt_poses[:, :3, 3] @ R.T + t:
            sp = o3d.geometry.TriangleMesh.create_sphere(radius=size * 0.3).translate(c)
            sp.paint_uniform_color([0.1, 0.7, 0.2])
            geoms.append(sp)
    o3d.visualization.draw_geometries(geoms, window_name=f"{meta['method']} {meta['sequence']} {args.pred_dir.name}")


if __name__ == "__main__":
    main()
