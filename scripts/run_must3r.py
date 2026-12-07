"""Reconstruction 3D avec MUSt3R (multi-vues avec mémoire), au format standard du benchmark.

    poetry run python scripts/run_must3r.py --sequence S20 --variant raw --name base_raw
    poetry run python scripts/run_must3r.py --sequence L200 --variant clahe --num-mem 50 --name long
    poetry run python scripts/run_benchmark.py --method must3r            # tout le plan commun

Pipeline (mode hors ligne « linseq » de la démo officielle) : N images clés réparties
régulièrement dans la séquence sont encodées dans la MÉMOIRE du réseau, puis toutes
les images sont « rendues » dans ce repère commun. Il n'y a ni paires ni optimisation globale :
c'est pourquoi MUSt3R est le candidat naturel pour les longues séquences.
Code officiel : third_party/must3r (avec sa propre copie de dust3r).

Leviers propres à MUSt3R :
  --num-mem       nombre d'images clés en mémoire (plus = plus précis, mais plus de VRAM)
  --refinements   itérations de raffinement de la mémoire
  --amp fp16      demi-précision (moins de mémoire GPU)

Remarque : la recherche d'images de MUSt3R (mode « retrieval ») demande les paquets faiss et asmk,
qui ne sont pas installés dans le projet. Le mode « linseq » utilisé ici n'en a pas besoin.
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "must3r"))
import must3r.tools.path_to_dust3r  # noqa: E402,F401  (met la copie dust3r de MUSt3R en tête du sys.path)

try:  # la recherche d'images (faiss + asmk) est optionnelle : on la neutralise si elle manque
    import must3r.retrieval.processor  # noqa: F401
except ImportError:
    stub = types.ModuleType("must3r.retrieval.processor")
    stub.Retriever = type("Retriever", (), {"__init__": lambda self, *a, **k: (_ for _ in ()).throw(
        ImportError("Mode retrieval indisponible : installer faiss-cpu et asmk"))})
    sys.modules["must3r.retrieval.processor"] = stub
from must3r.demo.inference import must3r_inference  # noqa: E402
from must3r.model import load_model  # noqa: E402

from uw_recon.fusion import depth_edge_mask, save_views, to_camera_frame  # noqa: E402
from uw_recon.runner import run  # noqa: E402

CKPT = ROOT / "checkpoints" / "MUSt3R_512.pth"


def add_args(p):
    p.add_argument("--model", default=str(CKPT))
    p.add_argument("--num-mem", type=int, default=50, help="Images clés en mémoire (plafonné à N)")
    p.add_argument("--refinements", type=int, default=0)
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    p.add_argument("--save-views", action="store_true",
                   help="Enregistre les cartes de points par vue (views.npz), pour refusionner (scripts/fuse_views.py)")
    p.add_argument("--edge-rel", type=float, default=None,
                   help="Retire les « rideaux » aux bords des objets (ex. 0.03) ; défaut : pas de filtre")


def reconstruct(files, args, cfg):
    device = args.device
    model = load_model(args.model, device=device, img_size=args.size, verbose=False)
    n_mem = min(args.num_mem, len(files))
    scene = must3r_inference(model, None, device, args.size, False if args.amp == "none" else args.amp,
                             files, n_mem, max_bs=1, init_num_images=2, batch_num_views=1,
                             render_once=False, is_sequence=True,
                             num_refinements_iterations=args.refinements, verbose=True)

    # MUSt3R réordonne les images (images clés d'abord) : on revient à l'ordre du benchmark
    order = [scene.image_list.index(f) for f in files]
    # confiances MUSt3R dans [1, ~3.3] (médiane ~2.3 sur nos images) ; n'influe que sur le nuage
    thr = 1.5 if args.min_conf is None else args.min_conf
    poses, Ks, pts, cols = [], [], [], []
    v_pts, v_conf, v_col = [], [], []
    for i in order:
        H, W = (int(v) for v in scene.true_shape[i])
        f = float(scene.focals[i])
        c2w = np.asarray(scene.cams2world[i], dtype=np.float64)
        poses.append(c2w)
        Ks.append(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]))
        x = scene.x_out[i]
        p3 = x["pts3d"].float().numpy().reshape(H, W, 3)
        cf = x["conf"].float().numpy().reshape(H, W)
        col = (np.asarray(scene.imgs[i]).reshape(H, W, 3) * 255).astype(np.uint8)
        pc = to_camera_frame(p3.reshape(-1, 3), c2w).reshape(H, W, 3)
        m = cf >= thr
        if args.edge_rel:
            m &= ~depth_edge_mask(pc[..., 2], args.edge_rel)
        pts.append(p3[m])
        cols.append(col[m])
        if args.save_views:
            v_pts.append(pc); v_conf.append(cf); v_col.append(col)
    del model
    torch.cuda.empty_cache()
    H, W = (int(v) for v in scene.true_shape[0])
    out = {"poses_c2w": np.stack(poses), "intrinsics": np.stack(Ks), "image_size": (W, H),
           "points": np.concatenate(pts), "colors": np.concatenate(cols),
           "metric": False,   # à vérifier expérimentalement : sim3_scale proche de 1 => échelle métrique
           "params": {"conf_thr_used": thr, "num_mem_used": n_mem}}
    if args.save_views:
        out["save_extra"] = lambda d: save_views(d / "views.npz", v_pts, v_conf, v_col)
    return out


if __name__ == "__main__":
    run("must3r", reconstruct, __doc__, add_args)
