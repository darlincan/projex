"""Reconstruction 3D avec MASt3R (alignement global épars), au format standard du benchmark.

    poetry run python scripts/run_mast3r.py --sequence S20 --variant raw --name base_raw
    poetry run python scripts/run_mast3r.py --sequence SIRENE --variant clahe --shared-intrinsics --name adapted
    poetry run python scripts/run_benchmark.py --method mast3r            # tout le plan commun

Pipeline (identique à la démo officielle) : paires d'images -> MASt3R (pointmaps MÉTRIQUES + descripteurs)
-> appariements denses -> alignement 3D grossier (niter1) -> raffinement par erreur de reprojection
2D (niter2) -> nuage dense. Code officiel : third_party/mast3r (avec sa propre copie de dust3r).

Leviers propres à MASt3R pour le sous-marin :
  --scene-graph        paires locales (swin-K) ou toutes (complete)
  --shared-intrinsics  une seule caméra physique : intrinsèques partagées par toutes les images
  --matching-conf-thr  ne garder que les appariements sûrs (sable, eau libre...)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "mast3r"))
import mast3r.utils.path_to_dust3r  # noqa: E402,F401  (met la copie dust3r de MASt3R en tête du sys.path)
from dust3r.utils.image import load_images  # noqa: E402
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment  # noqa: E402
from mast3r.image_pairs import make_pairs  # noqa: E402
from mast3r.model import AsymmetricMASt3R  # noqa: E402

from uw_recon.runner import run  # noqa: E402

CKPT = ROOT / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"


def add_args(p):
    p.add_argument("--model", default=str(CKPT))
    p.add_argument("--scene-graph", default="swin-3-noncyclic")
    p.add_argument("--shared-intrinsics", action="store_true")
    p.add_argument("--matching-conf-thr", type=float, default=0.0)
    p.add_argument("--lr1", type=float, default=0.07)
    p.add_argument("--niter1", type=int, default=300)
    p.add_argument("--lr2", type=float, default=0.01)
    p.add_argument("--niter2", type=int, default=300)


def reconstruct(files, args, cfg):
    device = args.device
    model = AsymmetricMASt3R.from_pretrained(args.model).to(device).eval()
    imgs = load_images(files, size=args.size, verbose=False)
    pairs = make_pairs(imgs, scene_graph=args.scene_graph, prefilter=None, symmetrize=True)
    print(f"{len(imgs)} images, {len(pairs)} paires (graphe {args.scene_graph})")

    # cache des sorties du réseau, propre à ces images et à ce graphe (réutilisé si on relance)
    key = json.dumps([files, args.model, args.size, args.scene_graph])
    cache_dir = ROOT / "outputs" / "cache" / f"mast3r_{hashlib.md5(key.encode()).hexdigest()[:10]}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    scene = sparse_global_alignment(
        files, pairs, str(cache_dir), model,
        lr1=args.lr1, niter1=args.niter1, lr2=args.lr2, niter2=args.niter2, device=device,
        opt_depth=True, shared_intrinsics=args.shared_intrinsics, matching_conf_thr=args.matching_conf_thr)

    poses = scene.get_im_poses().detach().cpu().numpy()
    K = np.stack([k.detach().cpu().numpy() for k in scene.intrinsics])
    H, W = scene.imgs[0].shape[:2]

    pts3d, _, confs = scene.get_dense_pts3d(clean_depth=True)
    # Les confiances denses de cette version de MASt3R sont dans [0, 1] (médiane ~0.27 sur nos images) :
    # le seuil 1.5 de la démo viderait le nuage. Ce seuil n'influe que sur le nuage, pas sur les poses.
    thr = 0.2 if args.min_conf is None else args.min_conf
    pts, cols = [], []
    for p, c, im in zip(pts3d, confs, scene.imgs):
        m = (c.detach().cpu().numpy() > thr).ravel()
        pts.append(p.detach().cpu().numpy().reshape(-1, 3)[m])
        cols.append((np.asarray(im).reshape(-1, 3)[m] * 255).astype(np.uint8))
    del model
    torch.cuda.empty_cache()
    return {"poses_c2w": poses, "intrinsics": K, "image_size": (W, H),
            "points": np.concatenate(pts), "colors": np.concatenate(cols),
            "metric": True,                      # MASt3R est entraîné à prédire une échelle métrique
            "params": {"conf_thr_used": thr, "n_pairs": len(pairs)}}


if __name__ == "__main__":
    run("mast3r", reconstruct, __doc__, add_args)
