"""Reconstruction avec pi^3 (Pi3, 2025 : géométrie visuelle « sans vue de référence »), par blocs recalés.

    python scripts/run_pi3.py --sequence ZONE --variant undist --name c_undist [--save-views]

pi^3 prédit pour chaque image d'un bloc une pose caméra->monde, une carte de points locale (repère
caméra) et une confiance ; contrairement à VGGT, aucune image n'est privilégiée comme référence.
La focale n'est pas prédite : on l'estime à partir des points locaux (uw_recon.chunked).
Code : git clone https://github.com/yyfz/Pi3 third_party/pi3 (ou variable PI3_DIR).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, os.environ.get("PI3_DIR", str(ROOT / "third_party" / "pi3")))
from uw_recon.chunked import focal_from_local_points, reconstruct_chunked  # noqa: E402
from uw_recon.runner import run  # noqa: E402


def add_args(p):
    p.add_argument("--model", default="yyfz233/Pi3")
    p.add_argument("--chunk", type=int, default=48)
    p.add_argument("--overlap", type=int, default=16)
    p.add_argument("--conf-pct", type=float, default=50.0)
    p.add_argument("--edge-rel", type=float, default=0.03)
    p.add_argument("--save-views", action="store_true")


def make_infer(model, device):
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    @torch.no_grad()
    def infer(imgs):
        x = imgs.to(device)[None]
        with torch.autocast("cuda", dtype=dtype, enabled=device == "cuda"):
            res = model(x)
        c2w = res["camera_poses"][0].float().cpu().numpy().astype(np.float64)
        X = res["local_points"][0].float().cpu().numpy()
        conf = torch.sigmoid(res["conf"][0, ..., 0].float()).cpu().numpy()
        del res
        torch.cuda.empty_cache()
        H, W = X.shape[1:3]
        return c2w, X, conf, focal_from_local_points(X, conf, W, H)
    return infer


def reconstruct(files, args, cfg):
    from pi3.models.pi3 import Pi3
    model = Pi3.from_pretrained(args.model).to(args.device).eval()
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
    run("pi3", reconstruct, __doc__, add_args)
