"""Reconstruction avec VGGT (Meta, CVPR 2025), par blocs recalés, au format standard du benchmark.

    python scripts/run_vggt.py --sequence ZONE --variant undist --name c_undist [--save-views]

VGGT prédit en une passe, pour toutes les images d'un bloc : poses, intrinsèques, cartes de
profondeur (+ confiance). Pas de paires ni d'optimisation globale. Les séquences longues sont
découpées en blocs (src/uw_recon/chunked.py). Installation : pip install git+https://github.com/facebookresearch/vggt
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.chunked import reconstruct_chunked  # noqa: E402
from uw_recon.runner import run  # noqa: E402


def add_args(p):
    p.add_argument("--model", default="facebook/VGGT-1B")
    p.add_argument("--chunk", type=int, default=48)
    p.add_argument("--overlap", type=int, default=16)
    p.add_argument("--conf-pct", type=float, default=50.0, help="garde les pixels au-dessus de ce percentile de confiance")
    p.add_argument("--edge-rel", type=float, default=0.03)
    p.add_argument("--save-views", action="store_true")


def make_infer(model, device):
    from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: F401  (vérifie l'install)
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    @torch.no_grad()
    def infer(imgs):
        x = imgs.to(device)
        with torch.autocast("cuda", dtype=dtype, enabled=device == "cuda"):
            pred = model(x)
        H, W = x.shape[-2:]
        ext, K = pose_encoding_to_extri_intri(pred["pose_enc"], (H, W))
        ext, K = ext[0].float().cpu().numpy(), K[0].float().cpu().numpy()
        depth = pred["depth"][0, ..., 0].float().cpu().numpy()             # (n,H,W)
        conf = pred["depth_conf"][0].float().cpu().numpy()
        n = len(depth)
        c2w = np.tile(np.eye(4), (n, 1, 1))
        for i in range(n):
            w2c = np.eye(4); w2c[:3] = ext[i]; c2w[i] = np.linalg.inv(w2c)
        v, u = np.mgrid[0:H, 0:W].astype(np.float32)
        X = np.empty((n, H, W, 3), np.float32)
        for i in range(n):
            X[i, ..., 0] = (u - K[i, 0, 2]) / K[i, 0, 0] * depth[i]
            X[i, ..., 1] = (v - K[i, 1, 2]) / K[i, 1, 1] * depth[i]
            X[i, ..., 2] = depth[i]
        del pred
        torch.cuda.empty_cache()
        return c2w, X, conf, K[:, 0, 0]
    return infer


def reconstruct(files, args, cfg):
    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained(args.model).to(args.device).eval()
    infer = make_infer(model, args.device)
    chunk = args.chunk
    while True:
        try:
            r = reconstruct_chunked(files, infer, chunk, min(args.overlap, chunk // 3), args.conf_pct,
                                    args.edge_rel, args.save_views)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); chunk = int(chunk * 0.75)
            print(f"mémoire GPU insuffisante : blocs de {chunk} images")
            if chunk < 8:
                raise
    del model
    torch.cuda.empty_cache()
    r["params"]["model"] = args.model
    return r


if __name__ == "__main__":
    run("vggt", reconstruct, __doc__, add_args)
