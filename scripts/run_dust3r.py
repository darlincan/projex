"""Reconstruction 3D avec DUSt3R, avec les adaptations sous-marines.
Les résultats sont écrits au FORMAT STANDARD du benchmark (voir src/uw_recon/io.py).

Exemples :
    # baseline (zéro adaptation) sur la séquence courte
    poetry run python scripts/run_dust3r.py --sequence S20 --variant raw --name baseline

    # version adaptée : correction couleur, fermeture de boucle par recherche d'images, focale consensus
    poetry run python scripts/run_dust3r.py --sequence M50 --variant uwcc --retrieval-k 3 \
        --focal consensus --name adapted

    # sur un dossier d'images quelconque (hors benchmark : pas d'évaluation possible)
    poetry run python scripts/run_dust3r.py --images data/subset --name essai

Adaptations proposées (chacune activable séparément, pour les études d'ablation) :
  --variant         prétraitement couleur (raw / wb / clahe / uwcc), fait par prepare_benchmark.py
  --scene-graph     paires locales : swin-K = chaque image avec ses K voisines
  --retrieval-k     + K paires « lointaines » par image, choisies par similarité des
                    descripteurs de l'encodeur DUSt3R : fermetures de boucle entre
                    passages qui se recouvrent (typique des relevés en « tondeuse »)
  --pair-conf-ratio supprime les paires lointaines dont la confiance moyenne est faible
                    (fausses correspondances : sable uniforme, eau libre...)
  --focal           free      : une focale libre par image (comportement DUSt3R d'origine)
                    prior     : focale imposée, calculée depuis l'EXIF et la réfraction de l'eau
                    consensus : 1er alignement libre -> focale médiane -> imposée à toutes
                                les images (une seule caméra physique) -> 2e alignement
  --clean           nettoyage statistique du nuage final (jumeau numérique)
"""
import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "dust3r"))   # sans installation (Colab, Kaggle)

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402

from uw_recon.cloud import clean_cloud  # noqa: E402
from uw_recon.config import load_config, focal_prior_px  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.io import Prediction, save_prediction  # noqa: E402

# Le checkpoint DUSt3R contient un argparse.Namespace : autorisé pour torch.load sécurisé (PyTorch >= 2.6)
torch.serialization.add_safe_globals([argparse.Namespace])
IMG_EXT = {".jpg", ".jpeg", ".png"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sequence", help="Séquence du benchmark (S20, M50, L200...)")
    src.add_argument("--images", type=Path, help="Dossier d'images quelconque")
    p.add_argument("--variant", default="raw", help="Prétraitement (benchmark seulement)")
    p.add_argument("--name", default="run", help="Nom du run (sous-dossier de sortie)")
    p.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "dust3r")
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"),
                   help="Checkpoint local (.pth) ou nom Hugging Face")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--scene-graph", default="swin-3-noncyclic")
    p.add_argument("--retrieval-k", type=int, default=0)
    p.add_argument("--retrieval-min-gap", type=int, default=5,
                   help="Écart minimal d'indices pour qu'une paire soit considérée comme « lointaine »")
    p.add_argument("--pair-conf-ratio", type=float, default=0.5)
    p.add_argument("--focal", choices=["free", "prior", "consensus"], default="free")
    p.add_argument("--niter", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--min-conf", type=float, default=3.0, help="Seuil de confiance pour garder un point")
    p.add_argument("--clean", action="store_true", help="Nettoyage statistique du nuage")
    p.add_argument("--align-device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--no-cache", action="store_true", help="Ne pas réutiliser les prédictions du réseau en cache")
    return p.parse_args()


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- graphe de paires
def local_pairs(n: int, scene_graph: str) -> set[tuple[int, int]]:
    """Paires (i<j) du graphe de scène local."""
    if scene_graph == "complete":
        return {(i, j) for i in range(n) for j in range(i + 1, n)}
    kind, k = scene_graph.split("-")[:2]
    k = int(k)
    offs = range(1, k + 1) if kind == "swin" else [2 ** e for e in range(k)]  # swin / logwin
    return {(i, i + o) for i in range(n) for o in offs if i + o < n}


@torch.no_grad()
def retrieval_pairs(model, images, k: int, min_gap: int, device) -> tuple[set, np.ndarray]:
    """Descripteur global = moyenne des tokens de l'encodeur ViT (normalisée L2).
    Pour chaque image : les k images les plus similaires avec |i - j| >= min_gap."""
    feats = []
    for im in images:
        x, _, _ = model._encode_image(im["img"].to(device), torch.as_tensor(im["true_shape"]).to(device))
        f = x.mean(1).squeeze(0)
        feats.append(torch.nn.functional.normalize(f, dim=0).float().cpu())
    F = torch.stack(feats)
    sim = (F @ F.T).numpy()
    n = len(images)
    pairs = set()
    for i in range(n):
        cand = [j for j in np.argsort(-sim[i]) if abs(i - j) >= min_gap]
        for j in cand[:k]:
            pairs.add((min(i, j), max(i, j)))
    return pairs, sim


def select_output(output: dict, keep: np.ndarray) -> dict:
    """Garde un sous-ensemble des paires dans la sortie collatée de dust3r.inference."""
    idx = torch.from_numpy(np.where(keep)[0])
    out = {}
    for key in ("view1", "view2", "pred1", "pred2"):
        out[key] = {k: (v[idx] if torch.is_tensor(v) else [v[i] for i in idx.tolist()])
                    for k, v in output[key].items()}
    return out


def filter_far_pairs(output: dict, far: set, ratio: float) -> tuple[dict, dict]:
    """Supprime les paires lointaines dont la confiance moyenne est faible par rapport aux paires locales."""
    i1, i2 = list(output["view1"]["idx"]), list(output["view2"]["idx"])
    c = (output["pred1"]["conf"].mean((1, 2)) + output["pred2"]["conf"].mean((1, 2))).numpy() / 2
    is_far = np.array([(min(a, b), max(a, b)) in far for a, b in zip(i1, i2)])
    if not is_far.any():
        return output, {"far_pairs": 0}
    ref = np.median(c[~is_far])
    # on décide par paire non orientée (les 2 sens sont gardés ou supprimés ensemble)
    score = {}
    for a, b, ci, f in zip(i1, i2, c, is_far):
        if f:
            score.setdefault((min(a, b), max(a, b)), []).append(ci)
    bad = {p for p, v in score.items() if np.mean(v) < ratio * ref}
    keep = np.array([(min(a, b), max(a, b)) not in bad for a, b in zip(i1, i2)])
    stats = {"far_pairs": len(score), "far_pairs_rejected": len(bad), "local_conf_median": float(ref)}
    return select_output(output, keep), stats


# ----------------------------------------------------------------------------- réseau + alignement
def run_network(args, files, device):
    model = AsymmetricCroCo3DStereo.from_pretrained(args.model).to(device).eval()
    images = load_images(files, size=args.size, verbose=False)
    n = len(images)
    loc = local_pairs(n, args.scene_graph)
    far, sim = set(), None
    if args.retrieval_k > 0:
        far, sim = retrieval_pairs(model, images, args.retrieval_k, args.retrieval_min_gap, device)
        far -= loc
    all_pairs = sorted(loc | far)
    pairs = [(images[i], images[j]) for i, j in all_pairs] + [(images[j], images[i]) for i, j in all_pairs]
    print(f"{n} images | {len(loc)} paires locales + {len(far)} paires de fermeture de boucle "
          f"-> {len(pairs)} inférences (symétrisées)")
    output = inference(pairs, model, device, batch_size=1, verbose=True)
    del model
    free_gpu()
    return output, far, sim


def align(output, n, device, args, preset_focal=None):
    if n <= 2:
        return global_aligner(output, device=device, mode=GlobalAlignerMode.PairViewer)
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
    if preset_focal is not None:
        scene.preset_focal([preset_focal] * n)
    scene.compute_global_alignment(init="mst", niter=args.niter, schedule="cosine", lr=args.lr)
    return scene


def align_with_fallback(output, n, args, device, preset_focal=None):
    dev = device if args.align_device == "auto" else args.align_device
    if dev == "cuda":
        try:
            return align(output, n, "cuda", args, preset_focal), "cuda"
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            # selon l'endroit, PyTorch lève OutOfMemoryError ou AcceleratorError (sous-classe de RuntimeError)
            msg = str(e).lower()
            if "out of memory" not in msg and "unknown error" not in msg:
                raise
            print(f"Échec de l'alignement sur GPU ({msg.splitlines()[0][:80]}) : bascule sur le CPU")
            try:
                free_gpu()
            except Exception:
                pass  # contexte CUDA possiblement corrompu : l'alignement CPU n'en a pas besoin
    return align(output, n, "cpu", args, preset_focal), "cpu"


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config()

    if args.sequence:
        seq = Sequence(Path(cfg["benchmark"]["root"]) / args.sequence)
        files, labels, seq_name = seq.image_paths(args.variant), seq.labels, seq.name
    else:
        files = sorted(str(f) for f in args.images.iterdir()
                       if f.suffix.lower() in IMG_EXT and not f.name.startswith("."))
        labels, seq_name = [Path(f).stem for f in files], args.images.name
    out_dir = args.out_root / seq_name / args.name
    print(f"Appareil : {device} | séquence {seq_name} ({len(files)} images) | sortie {out_dir}")

    # --- 1. Inférence du réseau sur les paires (mise en cache : c'est l'étape la plus coûteuse)
    key = json.dumps([files, args.model, args.size, args.scene_graph, args.retrieval_k, args.retrieval_min_gap])
    cache = ROOT / "outputs" / "cache" / f"dust3r_{seq_name}_{hashlib.md5(key.encode()).hexdigest()[:10]}.pt"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if cache.exists() and not args.no_cache:
        print(f"Prédictions rechargées depuis {cache}")
        c = torch.load(cache, weights_only=False)
        output, far, sim, t_inf, peak_inf = c["output"], c["far"], c["sim"], c["t_inf"], c["peak"]
    else:
        output, far, sim = run_network(args, files, device)
        t_inf = time.time() - t0
        peak_inf = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"output": output, "far": far, "sim": sim, "t_inf": t_inf, "peak": peak_inf}, cache)

    pair_stats = {}
    if far:
        output, pair_stats = filter_far_pairs(output, far, args.pair_conf_ratio)
        print(f"Fermetures de boucle : {pair_stats}")

    # --- 2. Alignement global (poses + profondeurs + focales)
    n = len(files)
    t1 = time.time()
    focal_used = None
    if args.focal == "prior":
        focal_used = focal_prior_px(cfg, args.size)
    scene, align_dev = align_with_fallback(output, n, args, device, preset_focal=focal_used)
    if args.focal == "consensus" and n > 2:
        f_free = scene.get_focals().detach().cpu().numpy().ravel()
        focal_used = float(np.median(f_free))
        print(f"Focale consensus = {focal_used:.1f} px (dispersion libre : {f_free.std():.1f} px)")
        del scene
        free_gpu()
        scene, align_dev = align_with_fallback(output, n, args, device, preset_focal=focal_used)
    t_align = time.time() - t1

    # --- 3. Export au format standard
    scene.min_conf_thr = float(scene.conf_trf(torch.tensor(args.min_conf)))
    masks = [m.detach().cpu().numpy() for m in scene.get_masks()]
    pts3d = [p.detach().cpu().numpy() for p in scene.get_pts3d()]
    pts = np.concatenate([p[m] for p, m in zip(pts3d, masks)])
    cols = (np.clip(np.concatenate([np.asarray(im)[m] for im, m in zip(scene.imgs, masks)]), 0, 1) * 255
            ).astype(np.uint8)
    if args.clean:
        pts, cols = clean_cloud(pts, cols)
    H, W = scene.imgs[0].shape[:2]
    pred = Prediction(
        poses_c2w=scene.get_im_poses().detach().cpu().numpy(),
        intrinsics=scene.get_intrinsics().detach().cpu().numpy(),
        labels=labels, method="dust3r", sequence=seq_name,
        variant=args.variant if args.sequence else "custom",
        intrinsics_image_size=(W, H), metric=False,
        runtime_s={"inference": round(t_inf, 1), "alignment": round(t_align, 1),
                   "total": round(t_inf + t_align, 1)},
        peak_gpu_mem_mb=peak_inf,
        params={**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "focal_used_px": focal_used, "align_device": align_dev, **pair_stats},
        points=pts, colors=cols,
    )
    save_prediction(pred, out_dir)
    print(f"{len(pts):,} points | inférence {t_inf:.0f}s, alignement {t_align:.0f}s -> {out_dir}")
    if args.sequence:
        print(f"Évaluer : poetry run python scripts/evaluate.py {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
