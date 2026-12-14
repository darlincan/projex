"""PHASE 8 (A) : 3D Gaussian Splatting AVEC MODÈLE DE L'EAU, initialisé par nos poses et notre nuage MVS.

    python scripts/train_splat.py --colmap outputs/must3r/FULL/merged_ba/colmap \
        --init-run outputs/must3r/FULL/merged_ba_mvs --sequence ZONE6 --out outputs/splat/ZONE6_water
    python scripts/train_splat.py ... --dry-run        # vérifie données et alignements, sans GPU ni gsplat

Principe
  * La scène est un ensemble de gaussiennes 3D (position, taille, orientation, opacité, couleur) optimisées
    par descente de gradient pour reproduire les photos (rendu différentiable, bibliothèque gsplat).
  * Départ : poses COLMAP affinées (phase 5, 0,7 cm sur ZONE6) + nuage MVS de la phase 7 (au lieu de
    DUSt3R/MASt3R comme InstantSplat : nos poses sont meilleures).
  * Modèle de l'eau (type SeaThru-NeRF / WaterSplatting, version globale) : pour un pixel de profondeur z,
        photo = J · exp(-βD z) + B∞ · (1 - exp(-βB z))
    J = couleur « hors de l'eau » portée par les gaussiennes, βD (atténuation), βB (diffusion) et B∞
    (couleur de l'eau au loin) sont appris, par canal RVB. Rendre J seul = la scène sans l'eau.
  * Évaluation : 1 photo sur 8 n'est jamais vue pendant l'apprentissage ; PSNR / SSIM / LPIPS du rendu
    (avec eau) contre ces photos.
Sortie (<out>/) : splat.ply (format 3DGS standard, couleurs SANS eau ; ouvrable dans SuperSplat),
water.json, metrics.json, test_*.png (photo | rendu avec eau | rendu sans eau), orbit_*.png.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.metrics import apply_sim3, umeyama  # noqa: E402

STATUE_GT = np.array([-1.98, 3.06, -4.17])
SH_C0 = 0.28209479177387814


# ----------------------------------------------------------------------------- données
def load_scene(args):
    import pycolmap
    import trimesh
    from scipy.spatial import cKDTree

    seq = Sequence(Path(load_config()["benchmark"]["root"]) / args.sequence)
    keep = set(seq.labels)
    gt = {lab: T for lab, T in zip(seq.labels, seq.gt_poses)}
    rec = pycolmap.Reconstruction(args.colmap)
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = cam.params[:4]
    W, H = int(cam.width), int(cam.height)
    ims = sorted([im for im in rec.images.values() if im.name[:-4] in keep], key=lambda im: im.name)
    w2c, names = [], []
    for im in ims:
        T = np.eye(4)
        T[:3, :3] = im.cam_from_world().rotation.matrix()
        T[:3, 3] = im.cam_from_world().translation
        w2c.append(T); names.append(im.name)
    w2c = np.stack(w2c)
    C = np.stack([im.projection_center() for im in ims])
    # COLMAP -> navigation (m) : sert UNIQUEMENT au cadrage (seuils en mètres, statue, verticale)
    s_nav, R_nav, t_nav = umeyama(C, np.stack([gt[n[:-4]][:3, 3] for n in names]), with_scale=True)

    # initialisation : nuage MVS (repère du run) ramené dans le repère COLMAP
    meta = json.loads((args.init_run / "meta.json").read_text())
    run_C = np.load(args.init_run / "poses_c2w.npy")[:, :3, 3]
    pos = {lab: i for i, lab in enumerate(meta["labels"])}
    all_ims = {im.name[:-4]: im for im in rec.images.values()}
    common = [lab for lab in meta["labels"] if lab in all_ims]
    s1, R1, t1 = umeyama(run_C[[pos[c] for c in common]],
                         np.stack([all_ims[c].projection_center() for c in common]), with_scale=True)
    pc = trimesh.load(args.init_run / "cloud.ply")
    P = apply_sim3(s1, R1, t1, np.asarray(pc.vertices, dtype=np.float64))
    col = np.asarray(pc.colors)[:, :3].astype(np.float32) / 255.0
    # zone utile : à moins de --crop-m mètres d'une caméra de la séquence
    d, _ = cKDTree(C).query(P, workers=-1)
    m = d * s_nav < args.crop_m
    P, col = P[m], col[m]
    # sous-échantillonnage par voxels (taille en mètres convertie en unités COLMAP)
    vox = args.init_voxel_m / s_nav
    key = np.floor(P / vox).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    P, col = P[first], col[first]
    # couleurs du nuage MVS = images corrigées (grises) : point de départ seulement, J est appris
    return dict(seq=seq, names=names, w2c=w2c, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
                W=W, H=H, C=C, s_nav=s_nav, R_nav=R_nav, t_nav=t_nav, P=P, col=col)


def load_images(sc, variant):
    out = []
    for n in sc["names"]:
        im = cv2.imread(str(sc["seq"].root / variant / n))
        if im is None:
            raise FileNotFoundError(sc["seq"].root / variant / n)
        if im.shape[:2] != (sc["H"], sc["W"]):
            im = cv2.resize(im, (sc["W"], sc["H"]), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def look_at(eye, target, up):
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, eye
    return np.linalg.inv(c2w)


# ----------------------------------------------------------------------------- apprentissage
def train(args, sc):
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from pytorch_msssim import ssim
    from scipy.spatial import cKDTree

    dev = "cuda"
    torch.manual_seed(0)
    imgs = load_images(sc, args.variant)
    n = len(imgs)
    test = np.arange(n)[::8]
    train_ids = np.setdiff1d(np.arange(n), test)
    viewmats = torch.tensor(sc["w2c"], dtype=torch.float32, device=dev)
    K = torch.tensor(sc["K"], dtype=torch.float32, device=dev)
    W, H = sc["W"], sc["H"]
    scene_scale = float(np.linalg.norm(sc["C"] - sc["C"].mean(0), axis=1).max()) * 1.1

    P = torch.tensor(sc["P"], dtype=torch.float32, device=dev)
    dist, _ = cKDTree(sc["P"]).query(sc["P"], k=4, workers=-1)
    s0 = torch.tensor(np.log(np.clip(dist[:, 1:].mean(1), 1e-7, None)), dtype=torch.float32, device=dev)
    N = len(P)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(P),
        "scales": torch.nn.Parameter(s0[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        "sh0": torch.nn.Parameter(((torch.tensor(sc["col"], device=dev) - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    mean_decay = 0.01 ** (1.0 / args.steps)
    strategy = DefaultStrategy(refine_stop_iter=int(args.steps * 0.5), reset_every=3000, verbose=False)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)

    # eau : βD, βB (softplus, en 1/unité COLMAP), B∞ (sigmoïde) ; init ≈ eau claire verte
    s = sc["s_nav"]
    water = torch.nn.ParameterDict({
        "bD": torch.nn.Parameter(torch.tensor([0.4, 0.10, 0.15], device=dev) * s),
        "bB": torch.nn.Parameter(torch.tensor([0.3, 0.20, 0.20], device=dev) * s),
        "Binf": torch.nn.Parameter(torch.logit(torch.tensor([0.05, 0.45, 0.40], device=dev))),
    })
    wopt = torch.optim.Adam(water.values(), lr=args.water_lr) if args.water else None

    def render(vm, Kk, sh_deg, with_water=True, w=W, h=H):
        out, alpha, info = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
            vm[None], Kk[None], w, h, sh_degree=sh_deg, render_mode="RGB+ED", near_plane=0.01, far_plane=1e10, packed=False)
        J, z, a = out[0, ..., :3], out[0, ..., 3:4], alpha[0]
        if not (args.water and with_water):
            return J.clamp(0, 1), J, a, info
        bD, bB = F.softplus(water["bD"]), F.softplus(water["bB"])
        Binf = torch.sigmoid(water["Binf"])
        img = J * torch.exp(-bD * z) + a * Binf * (1 - torch.exp(-bB * z)) + (1 - a) * Binf
        return img.clamp(0, 1), J, a, info

    t0 = time.time()
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        i = int(rng.choice(train_ids))
        gt = torch.tensor(imgs[i], device=dev).float() / 255.0
        sh_deg = min(step // 1000, 3)
        img, J, a, info = render(viewmats[i], K, sh_deg)
        strategy.step_pre_backward(params, opts, state, step, info)
        l1 = (img - gt).abs().mean()
        ss = ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], data_range=1.0, size_average=True)
        loss = 0.8 * l1 + 0.2 * (1 - ss)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if wopt is not None and step >= args.water_start:
            wopt.step()
        if wopt is not None:
            wopt.zero_grad(set_to_none=True)
        for g in opts["means"].param_groups:
            g["lr"] *= mean_decay
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 1000 == 0 or step == args.steps - 1:
            print(f"step {step:6d} | loss {loss.item():.4f} | {len(params['means']):,} gaussiennes | "
                  f"{time.time() - t0:.0f} s", flush=True)
    train_s = time.time() - t0

    # ------------------------------------------------------------------ évaluation + rendus
    import lpips
    lp = lpips.LPIPS(net="alex").to(dev)
    out = args.out
    res = []
    with torch.no_grad():
        for k, i in enumerate(test):
            gt = torch.tensor(imgs[i], device=dev).float() / 255.0
            img, J, a, _ = render(viewmats[i], K, 3)
            mse = ((img - gt) ** 2).mean().item()
            x, y = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
            res.append({"name": sc["names"][i], "psnr": -10 * math.log10(max(mse, 1e-10)),
                        "ssim": ssim(x, y, data_range=1.0).item(),
                        "lpips": lp(x * 2 - 1, y * 2 - 1).item()})
            if k % max(1, len(test) // 8) == 0:
                row = np.concatenate([imgs[i], (img.cpu().numpy() * 255).astype(np.uint8),
                                      (J.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)], 1)
                cv2.imwrite(str(out / f"test_{sc['names'][i][:-4]}.png"), cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
        # orbite autour de la statue (cadrage en mètres via la navigation)
        Rn, tn, sn = sc["R_nav"], sc["t_nav"], sc["s_nav"]
        statue = Rn.T @ (STATUE_GT - tn) / sn
        up = Rn.T @ np.array([0.0, 0.0, 1.0])
        tiles = []
        for az in range(0, 360, 45):
            a_ = math.radians(az); el = math.radians(30)
            off = np.array([math.cos(a_) * math.cos(el), math.sin(a_) * math.cos(el), math.sin(el)]) * 2.2
            eye = statue + Rn.T @ off / sn
            vm = torch.tensor(look_at(eye, statue, up), dtype=torch.float32, device=dev)
            img, J, _, _ = render(vm, K, 3)
            tiles.append(np.concatenate([(img.cpu().numpy() * 255).astype(np.uint8),
                                         (J.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)], 0))
        grid = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
        cv2.imwrite(str(out / "orbit_statue.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    metrics = {"psnr": float(np.mean([r["psnr"] for r in res])), "ssim": float(np.mean([r["ssim"] for r in res])),
               "lpips": float(np.mean([r["lpips"] for r in res])), "n_test": int(len(test)),
               "n_train": int(len(train_ids)), "n_gaussians": int(len(params["means"])),
               "n_init": int(N), "steps": args.steps, "train_s": round(train_s, 1), "water": args.water,
               "variant": args.variant, "per_view": res}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if args.water:
        wj = {k: (F.softplus(water[k]) / s if k != "Binf" else torch.sigmoid(water[k])).tolist() for k in water}
        wj["units"] = "bD, bB en 1/m ; Binf couleur RVB [0,1]"
        (out / "water.json").write_text(json.dumps(wj, indent=2))
    print(f"TEST ({len(test)} vues jamais vues) : PSNR {metrics['psnr']:.2f} dB | SSIM {metrics['ssim']:.3f} | "
          f"LPIPS {metrics['lpips']:.3f} | {metrics['n_gaussians']:,} gaussiennes | {train_s:.0f} s", flush=True)
    export_ply(params, out / "splat.ply")


def export_ply(params, path):
    """Format 3DGS standard (repère COLMAP) : x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3."""
    import torch
    with torch.no_grad():
        m = params["means"].cpu().numpy()
        dc = params["sh0"][:, 0, :].cpu().numpy()
        rest = params["shN"].transpose(1, 2).reshape(len(m), -1).cpu().numpy()
        op = params["opacities"][:, None].cpu().numpy()
        sc = params["scales"].cpu().numpy()
        q = torch.nn.functional.normalize(params["quats"], dim=-1).cpu().numpy()
    data = np.concatenate([m, np.zeros_like(m), dc, rest, op, sc, q], 1).astype(np.float32)
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(data)
    header += "".join(f"property float {n}\n" for n in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode()); f.write(data.tobytes())
    print(f"-> {path} ({len(data):,} gaussiennes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--colmap", type=Path, required=True, help="modèle COLMAP affiné (refine_poses.py)")
    ap.add_argument("--init-run", type=Path, required=True, help="run MVS (cloud.ply, poses_c2w.npy, meta.json)")
    ap.add_argument("--sequence", default="ZONE6")
    ap.add_argument("--variant", default="undist", help="photos d'apprentissage (couleurs naturelles)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--crop-m", type=float, default=4.0, help="points à moins de X m d'une caméra")
    ap.add_argument("--init-voxel-m", type=float, default=0.02)
    ap.add_argument("--no-water", dest="water", action="store_false")
    ap.add_argument("--water-lr", type=float, default=1e-3)
    ap.add_argument("--water-start", type=int, default=500)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sc = load_scene(args)
    print(f"{len(sc['names'])} images {sc['W']}x{sc['H']} | init {len(sc['P']):,} points "
          f"| échelle COLMAP -> m x{sc['s_nav']:.3f}")
    if args.dry_run:
        imgs = load_images(sc, args.variant)
        # contrôle : le nuage initial se reprojette-t-il dans les images ? (part de points dans l'image)
        w2c, K = sc["w2c"][0], sc["K"]
        q = sc["P"] @ w2c[:3, :3].T + w2c[:3, 3]
        q = q[q[:, 2] > 0]
        uv = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        inside = ((uv[:, 0] >= 0) & (uv[:, 0] < sc["W"]) & (uv[:, 1] >= 0) & (uv[:, 1] < sc["H"])).sum()
        print(f"images chargées {imgs.shape} | points de l'init visibles dans la vue 0 : {inside:,}")
        return
    train(args, sc)


if __name__ == "__main__":
    main()
