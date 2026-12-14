"""Reconstruction DENSE classique (COLMAP PatchMatch stéréo) à partir des poses affinées par refine_poses.py.

    python scripts/dense_mvs.py outputs/must3r/ZONE/twin_views_ba            # GPU CUDA requis (Kaggle)
    poetry run python scripts/build_twin.py outputs/must3r/ZONE/twin_views_ba_mvs --crop-radius 1.5 ...

Pourquoi : les cartes de points de MUSt3R (512 px) restent à ~4-9 cm de la géométrie réelle, même
avec des poses justes : trop pour les détails de la statue. Ici, chaque pixel des images 1024 px est
mis en correspondance entre vues voisines (PatchMatch, cohérence géométrique), puis les cartes de
profondeur sont fusionnées. MUSt3R a fourni les poses de départ, COLMAP les a affinées.

Sortie : <run>_mvs/ au format standard (cloud.ply dans le repère et les unités du run, mêmes poses),
évaluable et utilisable directement par build_twin.py. Nécessite pycolmap compilé avec CUDA
(paquet pycolmap-cuda12).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pycolmap
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.metrics import apply_sim3, umeyama  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run produit par refine_poses.py (contient colmap/)")
    ap.add_argument("--variant", default="undist_uwcc", help="images pour la stéréo (géométrie undist)")
    ap.add_argument("--only-sequence", default=None, help="ne densifier que les vues de cette séquence")
    ap.add_argument("--max-image-size", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--min-pixels", type=int, default=3, help="vues minimum par point fusionné")
    args = ap.parse_args()
    if not pycolmap.has_cuda:
        raise SystemExit("PatchMatch nécessite CUDA : pip install pycolmap-cuda12 (Kaggle, Colab)")

    run = args.run.resolve()
    meta = json.loads((run / "meta.json").read_text())
    cfg = load_config()
    seq = Sequence(Path(cfg["benchmark"]["root"]) / meta["sequence"])
    out = run.parent / f"{run.name}_mvs"
    ws = out / "mvs"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    t0 = time.time()

    names = [f"{lab}.jpg" for lab in meta["labels"]]
    if args.only_sequence:
        keep = set(Sequence(Path(cfg["benchmark"]["root"]) / args.only_sequence).labels)
        names = [n for n in names if n[:-4] in keep]
    rec = pycolmap.Reconstruction(run / "colmap")
    sparse = run / "colmap"
    if args.only_sequence:
        # modèle réduit aux vues gardées : sinon PatchMatch choisit comme vues sources des images
        # qui n'ont pas été extraites (« Missing image or map dependency ») et plante
        sub = pycolmap.Reconstruction(run / "colmap")
        keep_names = set(names)
        for fid in list(sub.reg_frame_ids()):
            if not any(sub.image(d.id).name in keep_names for d in sub.frame(fid).image_ids):
                sub.deregister_frame(fid)
        sparse = ws.parent / "sparse_subset"
        sparse.mkdir(exist_ok=True)
        sub.write(sparse)
        print(f"modèle réduit : {sub.num_reg_images()} vues sur {rec.num_reg_images()}")
    pycolmap.undistort_images(ws, sparse, seq.root / args.variant, image_names=names)
    print(f"espace de travail : {time.time() - t0:.0f} s")

    pm = pycolmap.PatchMatchOptions()
    pm.max_image_size = args.max_image_size
    pm.num_iterations = args.iterations
    pm.geom_consistency = True
    pm.window_radius = 5
    pm.filter_min_num_consistent = 2
    pycolmap.patch_match_stereo(ws, options=pm)
    print(f"PatchMatch : {time.time() - t0:.0f} s")

    fo = pycolmap.StereoFusionOptions()
    fo.max_image_size = args.max_image_size
    fo.min_num_pixels = args.min_pixels
    fused = pycolmap.stereo_fusion(ws / "fused.ply", ws, options=fo, output_type="PLY")
    print(f"fusion : {time.time() - t0:.0f} s")

    # nuage COLMAP -> repère et unités du run (similitude estimée sur les centres des caméras)
    poses = np.load(run / "poses_c2w.npy")
    src = np.stack([rec.find_image_with_name(f"{lab}.jpg").projection_center() for lab in meta["labels"]])
    s, R, t = umeyama(src, poses[:, :3, 3], with_scale=True)
    pc = trimesh.load(ws / "fused.ply")
    pts = apply_sim3(s, R, t, np.asarray(pc.vertices, np.float64))
    cols = np.asarray(pc.colors)[:, :3] if pc.colors is not None and len(pc.colors) else None
    trimesh.PointCloud(pts, colors=cols).export(out / "cloud.ply")
    shutil.copy(run / "poses_c2w.npy", out / "poses_c2w.npy")
    shutil.copy(run / "intrinsics.npy", out / "intrinsics.npy")
    for d in ("stereo/depth_maps", "stereo/normal_maps", "images"):   # gros fichiers intermédiaires
        shutil.rmtree(ws / d, ignore_errors=True)
    meta["params"]["dense_mvs"] = {"source_run": str(run.relative_to(ROOT)), "variant": args.variant,
                                   "only_sequence": args.only_sequence, "images": len(names),
                                   "max_image_size": args.max_image_size, "iterations": args.iterations,
                                   "min_pixels": args.min_pixels, "runtime_s": round(time.time() - t0, 1)}
    meta["n_points"] = int(len(pts))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"{len(pts):,} points, {time.time() - t0:.0f} s -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
