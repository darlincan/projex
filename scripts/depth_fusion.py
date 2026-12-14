"""PISTE B : profondeur APPRISE haute résolution, recalée sur le MVS, puis fusion TSDF.

    python scripts/depth_fusion.py <run_mvs> --sequence ZONE6 --models moge dav2 --out outputs/depthfusion/ZONE6

<run_mvs> : run MVS (cloud.ply + poses_c2w.npy + intrinsics.npy + meta.json), ex. phase 7
           outputs/kaggle_phase7/outputs/must3r/FULL/merged_ba_mvs (poses BA du site complet).

Principe, pour chaque photo de la séquence :
  1. profondeur MVS « éparse » : le nuage MVS (repère navigation, m) est projeté dans la photo avec un
     tampon de profondeur (GPU) ; les points cachés qui fuient entre deux points proches sont rejetés ;
  2. profondeur apprise dense (MoGe-2 : profondeur ; Depth Anything V2 : disparité relative) ;
  3. recalage : ajustement affine global robuste (en profondeur pour MoGe, en disparité pour DAV2),
     puis correction lisse d'échelle locale (grille de 64 px, convolution normalisée) : le MVS fixe
     les basses fréquences et la métrique, le réseau apporte le détail fin et remplit les trous ;
     évaluation honnête : ajusté sur la moitié des blocs de 32 px, mesuré sur l'autre (AbsRel) ;
  4. fusion TSDF (Open3D, voxels 1 cm) avec les couleurs NATURELLES des photos ; on n'intègre que les
     pixels proches d'un support MVS (pas la pleine eau).
Sorties par modèle dans <out>/<modèle>/ : twin_mesh.ply/.glb (statue, rayon --crop-radius), mesh_zone.ply
(toute la zone, décimé), metrics.json, depth_examples.png ; et <out>/summary.json.
Métriques face au jumeau MVS de phase 7 (twin/twin_cloud.ply) : précision (B -> MVS), complétude
(MVS -> B), couverture vue de dessus (cases de 2 cm occupées) et épaisseur du fond.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.metrics import umeyama  # noqa: E402
from build_twin import STATUE_GT, layer_thickness  # noqa: E402


# ----------------------------------------------------------------------------- données
def robust_sim3(src, dst, thr=0.10, iters=3):
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, t = umeyama(src[keep], dst[keep], with_scale=True)
        res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        keep = res < max(thr, np.median(res) * 3)
    return s, R, t, res


def load_scene(run, seq, max_cam_dist):
    meta = json.loads((run / "meta.json").read_text())
    labels = meta["labels"]
    poses = np.load(run / "poses_c2w.npy"); Ks = np.load(run / "intrinsics.npy")
    idx = {lab: i for i, lab in enumerate(labels)}
    sel = [idx[lab] for lab in seq.labels if lab in idx]
    gt = {lab: T for lab, T in zip(seq.labels, seq.gt_poses)}
    used = [labels[i] for i in sel]
    s, R, t, res = robust_sim3(poses[sel, :3, 3], np.stack([gt[lab][:3, 3] for lab in used]))
    print(f"Sim3 run->nav : échelle {s:.3f}, résidu médian {np.median(res)*100:.2f} cm, "
          f"{(res > 0.10).sum()} caméras > 10 cm", flush=True)
    c2w = []
    for i in sel:
        T = np.eye(4); T[:3, :3] = R @ poses[i, :3, :3]; T[:3, 3] = s * R @ poses[i, :3, 3] + t
        c2w.append(T)
    c2w = np.stack(c2w)
    pc = trimesh.load(run / "cloud.ply")
    P = (s * (R @ np.asarray(pc.vertices, dtype=np.float64).T)).T + t
    d, _ = cKDTree(c2w[:, :3, 3]).query(P, k=1, workers=-1)
    P = P[d <= max_cam_dist].astype(np.float32)
    print(f"nuage MVS : {len(P):,} points à moins de {max_cam_dist} m des caméras", flush=True)
    return used, c2w, Ks[sel], P, res


# ----------------------------------------------------------------------------- profondeur MVS
def mvs_depth(Pg, c2w, K, W, H, dev, zmax, leak=0.05):
    """Tampon de profondeur des points MVS (torch). Retourne une carte (H,W) avec 0 = pas de mesure."""
    Rw = torch.as_tensor(c2w[:3, :3].T, dtype=torch.float32, device=dev)
    tc = torch.as_tensor(c2w[:3, 3], dtype=torch.float32, device=dev)
    q = (Pg - tc) @ Rw.T
    z = q[:, 2]
    ok = (z > 0.1) & (z < zmax)
    q, z = q[ok], z[ok]
    u = torch.round(K[0, 0] * q[:, 0] / z + K[0, 2]).long()
    v = torch.round(K[1, 1] * q[:, 1] / z + K[1, 2]).long()
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[ok], v[ok], z[ok]
    zb = torch.full((H * W,), float("inf"), device=dev)
    zb.scatter_reduce_(0, v * W + u, z, reduce="amin")
    D = zb.view(H, W)
    # rejette les points d'arrière-plan visibles entre deux points du premier plan
    mn = -F.max_pool2d(-D[None, None].nan_to_num(posinf=1e6), 7, 1, 3)[0, 0]
    D = torch.where(D > mn * (1 + leak), torch.full_like(D, float("inf")), D)
    D = torch.where(torch.isinf(D), torch.zeros_like(D), D)
    return D.cpu().numpy()


# ----------------------------------------------------------------------------- modèles appris
class MoGe:
    name, space = "moge", "depth"

    def __init__(self, dev):
        from moge.model.v2 import MoGeModel
        self.m = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, rgb, K):
        fov_x = float(np.degrees(2 * np.arctan(rgb.shape[1] / (2 * K[0, 0]))))
        x = torch.as_tensor(rgb, dtype=torch.float32, device=self.dev).permute(2, 0, 1) / 255
        out = self.m.infer(x, fov_x=fov_x)
        d = out["depth"].float().cpu().numpy()
        m = out["mask"].cpu().numpy().astype(bool) if "mask" in out else np.isfinite(d)
        d[~m | ~np.isfinite(d)] = 0
        return d


class DAV2:
    name, space = "dav2", "disparity"

    def __init__(self, dev):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        rid = "depth-anything/Depth-Anything-V2-Large-hf"
        self.proc = AutoImageProcessor.from_pretrained(rid)
        self.m = AutoModelForDepthEstimation.from_pretrained(rid).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, rgb, K):
        inp = self.proc(images=rgb, return_tensors="pt").to(self.dev)
        pd = self.m(**inp).predicted_depth[:, None]
        return F.interpolate(pd, size=rgb.shape[:2], mode="bicubic", align_corners=False)[0, 0].float().cpu().numpy()


class Fake:
    """Pour le test local (--dry-run) : la profondeur MVS lissée et bruitée, mise à une échelle fausse."""
    name, space = "fake", "depth"

    def __init__(self, dev):
        self.last = None

    def __call__(self, rgb, K):
        D = self.last.copy()
        m = D > 0
        w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 15); d = cv2.GaussianBlur(D, (0, 0), 15)
        return np.where(w > 1e-3, d / np.maximum(w, 1e-3), 0) * 0.7 + 0.3


MODELS = {"moge": MoGe, "dav2": DAV2, "fake": Fake}


# ----------------------------------------------------------------------------- recalage
def irls_affine(x, y, iters=5):
    a, b = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)[0]
    for _ in range(iters):
        r = np.abs(a * x + b - y); c = 1.4826 * np.median(r) + 1e-9
        w = 1 / np.maximum(1, r / c)
        A = np.stack([x * w, w], 1); a, b = np.linalg.lstsq(A, y * w, rcond=None)[0]
    return a, b


def smooth_field(val, w, cell, shape):
    """Médiane par case de cell px puis convolution normalisée (comble les cases vides)."""
    H, W = shape
    gh, gw = (H + cell - 1) // cell, (W + cell - 1) // cell
    G = np.ones((gh, gw), np.float32); C = np.zeros((gh, gw), np.float32)
    ys, xs = np.nonzero(w)
    gi, gj = ys // cell, xs // cell
    key = gi * gw + gj
    order = np.argsort(key); key, v = key[order], val[ys, xs][order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    for k, g in zip(key[np.r_[0, cuts]], np.split(v, cuts)):
        if len(g) >= 20:
            G[k // gw, k % gw] = np.median(g); C[k // gw, k % gw] = 1
    num = cv2.GaussianBlur(G * C, (0, 0), 1.5); den = cv2.GaussianBlur(C, (0, 0), 1.5)
    S = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 1.0)
    sup = cv2.resize(den, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(S.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC), sup


def align(pred, D, space, mask_fit, cell):
    """Recale pred sur D (D>0 = mesure MVS). Retourne (profondeur globale, profondeur corrigée, support)."""
    fit = mask_fit & (pred > 0) & np.isfinite(pred)
    if fit.sum() < 500:
        return None
    if space == "depth":
        a, b = irls_affine(pred[fit], D[fit])
        Dg = a * pred + b
    else:
        a, b = irls_affine(pred[fit], 1 / D[fit])
        Dg = 1 / np.maximum(a * pred + b, 1e-3)
    Dg = np.where(pred > 0, Dg, 0).astype(np.float32)
    ok = fit & (Dg > 0.05)
    ratio = np.zeros_like(D); ratio[ok] = D[ok] / Dg[ok]
    S, sup = smooth_field(ratio, ok, cell, D.shape)
    return Dg, (Dg * S).astype(np.float32), sup


def edge_mask(D, tol):
    """Pixels près d'une discontinuité de profondeur (écart relatif > tol avec un voisin), dilatés."""
    Dc = np.where(D > 0, D, np.nan).astype(np.float32)
    big = np.nan_to_num(Dc, nan=0); small = np.nan_to_num(Dc, nan=1e6)
    mx = cv2.dilate(big, np.ones((3, 3), np.uint8)); mn = cv2.erode(small, np.ones((3, 3), np.uint8))
    with np.errstate(invalid="ignore", divide="ignore"):
        bad = ((mx - mn) / np.maximum(mn, 1e-3) > tol) & (D > 0)
    return cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def absrel(Dp, D, m):
    m = m & (Dp > 0)
    return float(np.median(np.abs(Dp[m] - D[m]) / D[m])) if m.sum() > 100 else None


# ----------------------------------------------------------------------------- métriques maillage
def mesh_metrics(mesh, ref_pts, crop_r, n=400_000):
    if len(mesh.triangles) == 0:
        return {}
    pts = np.asarray(mesh.sample_points_uniformly(n).points)
    pts = pts[np.linalg.norm(pts - STATUE_GT, axis=1) < crop_r]
    ref = ref_pts[np.linalg.norm(ref_pts - STATUE_GT, axis=1) < crop_r]
    d_acc, _ = cKDTree(ref).query(pts, workers=-1)
    d_cmp, _ = cKDTree(pts).query(ref, workers=-1)

    def cover(p, cell=0.02):
        ij = np.unique(np.floor(p[:, :2] / cell).astype(np.int64), axis=0)
        return len(ij) * cell * cell
    return {"accuracy_median_m": float(np.median(d_acc)), "accuracy_p90_m": float(np.percentile(d_acc, 90)),
            "frac_within_2cm_of_mvs": float((d_acc < 0.02).mean()),
            "completeness_mvs_within_2cm": float((d_cmp < 0.02).mean()),
            "top_cover_m2": cover(pts), "top_cover_mvs_m2": cover(ref),
            "seabed_layer_thickness": layer_thickness(pts, exclude_center=STATUE_GT)}


def colorize(d, vmax):
    x = np.clip(d / vmax, 0, 1)
    c = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)
    c[d <= 0] = 0
    return c


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--sequence", default="ZONE6")
    ap.add_argument("--variant", default="undist")
    ap.add_argument("--models", nargs="+", default=["moge", "dav2"])
    ap.add_argument("--out", type=Path, default=Path("outputs/depthfusion/ZONE6"))
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--trunc", type=float, default=0.04)
    ap.add_argument("--zmax", type=float, default=4.0, help="profondeur max intégrée (m)")
    ap.add_argument("--cell", type=int, default=64, help="taille de la grille de correction (px)")
    ap.add_argument("--min-support", type=float, default=0.3, help="support MVS minimal d'un pixel fusionné")
    ap.add_argument("--crop-radius", type=float, default=1.5)
    ap.add_argument("--min-views", type=float, default=2.0, help="poids TSDF minimal (≈ nb de vues) d'une surface")
    ap.add_argument("--max-cam-dist", type=float, default=4.0)
    ap.add_argument("--max-views", type=int, default=0, help="0 = toutes")
    ap.add_argument("--near-statue", type=float, default=0, help="ne garde que les vues à moins de R m de la statue")
    ap.add_argument("--edge-tol", type=float, default=0.03, help="saut relatif de profondeur considéré comme un bord")
    ap.add_argument("--no-mvs", action="store_true", help="pas de volume témoin MVS seul")
    ap.add_argument("--dry-run", action="store_true", help="test local : modèle « fake », 8 vues, CPU")
    args = ap.parse_args()
    if args.dry_run:
        args.models, args.max_views = ["fake"], args.max_views or 8
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    run = args.run.resolve()
    seq = Sequence(Path(load_config()["benchmark"]["root"]) / args.sequence)
    labels, c2w, Ks, P, cam_res = load_scene(run, seq, args.max_cam_dist)
    ref = np.asarray(trimesh.load(run / "twin" / "twin_cloud.ply").vertices) if (run / "twin" / "twin_cloud.ply").exists() else None
    Pg = torch.as_tensor(P, device=dev)

    models = {}
    for name in args.models:
        try:
            models[name] = MODELS[name](dev); print(f"modèle {name} chargé", flush=True)
        except Exception as e:  # un modèle qui ne s'installe pas ne bloque pas l'autre
            print(f"!! modèle {name} indisponible : {e!r}", flush=True)
    if not models:
        raise SystemExit("aucun modèle")
    o3c = o3d.core
    odev = o3c.Device("CPU:0")
    # VoxelBlockGrid (API tensorielle) : le ScalableTSDFVolume classique d'Open3D 0.20 rend un maillage vide
    # volumes : "mvs" (profondeur MVS seule, témoin), "<modèle>" (profondeur apprise, bords masqués),
    # "<modèle>_hybrid" (MVS là où il existe, profondeur apprise pour combler les trous)
    names = (["mvs"] if not args.no_mvs else []) + [v for n in models for v in (n, f"{n}_hybrid")]
    vols = {n: o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=args.voxel, block_resolution=8,
        block_count=100_000, device=odev) for n in names}
    trunc_mult = args.trunc / args.voxel
    stats = {n: [] for n in names}
    examples = {n: [] for n in names}
    order = np.arange(len(labels))
    if args.near_statue:
        order = order[np.linalg.norm(c2w[:, :3, 3] - STATUE_GT, axis=1) < args.near_statue]
    if args.max_views:
        order = order[np.linspace(0, len(order) - 1, args.max_views).astype(int)]
    ex_ids = set(order[np.linspace(0, len(order) - 1, 4).astype(int)].tolist())
    skip_cam = cam_res > 0.10                       # caméras mal posées : pas de fusion

    for k, i in enumerate(order):
        img = cv2.imread(str(seq.root / args.variant / f"{labels[i]}.jpg"))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        K = Ks[i].copy(); sc = W / (2 * K[0, 2]); K[:2] *= sc
        D = mvs_depth(Pg, c2w[i], torch.as_tensor(K, dtype=torch.float32), W, H, dev, args.zmax + 1)
        has = D > 0
        yy, xx = np.mgrid[0:H, 0:W]
        blk = ((yy // 32 + xx // 32) % 2 == 0)
        def integrate(name, Df):
            if skip_cam[i] or (Df > 0).sum() < 2000:
                return
            Dt = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(Df, dtype=np.float32))).to(odev)
            Ct = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb, dtype=np.float32) / 255)).to(odev)
            Kt = o3c.Tensor(K.astype(np.float64)); Et = o3c.Tensor(np.linalg.inv(c2w[i]))
            try:
                fb = vols[name].compute_unique_block_coordinates(Dt, Kt, Et, 1.0, args.zmax, trunc_mult)
                vols[name].integrate(fb, Dt, Ct, Kt, Kt, Et, 1.0, args.zmax, trunc_mult)
            except RuntimeError as e:  # vue sans bloc touché : on l'ignore
                print(f"  vue {labels[i]} ignorée ({name}) : {str(e)[:80]}", flush=True)
        Dm = np.where(D < args.zmax, D, 0)
        if "mvs" in vols:
            integrate("mvs", Dm)
        for n, m in models.items():
            if n == "fake":
                m.last = D
            pred = m(rgb, K)
            half = align(pred, D, m.space, has & blk, args.cell)
            full = align(pred, D, m.space, has, args.cell)
            if half is None or full is None:
                continue
            st = {"label": labels[i], "mvs_px_frac": float(has.mean()),
                  "absrel_global_test": absrel(half[0], D, has & ~blk),
                  "absrel_local_test": absrel(half[1], D, has & ~blk)}
            stats[n].append(st)
            Dg, Dl, sup = full
            Df = np.where((sup >= args.min_support) & (Dl > 0.1) & (Dl < args.zmax), Dl, 0).astype(np.float32)
            Df[edge_mask(Df, args.edge_tol)] = 0        # pixels « volants » aux bords de la statue
            stats[f"{n}_hybrid"].append(st)
            integrate(n, Df)
            integrate(f"{n}_hybrid", np.where(Dm > 0, Dm, Df))
            if i in ex_ids:
                vmax = np.percentile(Dl[Dl > 0], 95) if (Dl > 0).any() else 4
                err = np.zeros_like(D); err[has] = np.abs(Dl[has] - D[has]) / D[has]
                e = cv2.applyColorMap((np.clip(err / 0.1, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                e[~has] = 0
                examples[n].append(np.concatenate([img, colorize(D, vmax), colorize(Df, vmax), e], 1))
        if k % 50 == 0:
            msg = " | ".join(f"{n} AbsRel {stats[n][-1]['absrel_local_test']:.3f}" for n in models
                             if stats[n] and stats[n][-1]["absrel_local_test"] is not None)
            print(f"[{k + 1}/{len(order)}] {time.time() - t0:.0f} s | MVS {has.mean() * 100:.0f} % px | {msg}", flush=True)

    if "mvs" in stats:
        stats["mvs"] = [{"label": labels[i], "mvs_px_frac": None, "absrel_global_test": None,
                         "absrel_local_test": None} for i in order]
    summary = {"run": str(run), "sequence": args.sequence, "n_views": int(len(order)),
               "cams_skipped": int(skip_cam[order].sum()), "voxel_m": args.voxel, "models": {}}
    for n in names:
        out = args.out / n; out.mkdir(parents=True, exist_ok=True)
        if examples[n]:
            ex = np.concatenate([cv2.resize(e, (2048, 384)) for e in examples[n]], 0)
            cv2.imwrite(str(out / "depth_examples.png"), ex)
        mesh = vols[n].extract_triangle_mesh(weight_threshold=args.min_views).to_legacy()
        mesh.compute_vertex_normals()
        print(f"{n} : maillage {len(mesh.triangles):,} triangles", flush=True)
        V = np.asarray(mesh.vertices)
        crop = mesh.select_by_index(np.flatnonzero(np.linalg.norm(V - STATUE_GT, axis=1) < args.crop_radius))
        crop.remove_unreferenced_vertices()
        o3d.io.write_triangle_mesh(str(out / "twin_mesh.ply"), crop)
        cv = (np.asarray(crop.vertex_colors) * 255).astype(np.uint8)
        trimesh.Trimesh(np.asarray(crop.vertices), np.asarray(crop.triangles), vertex_colors=cv,
                        process=False).export(out / "twin_mesh.glb")
        zone = mesh.simplify_quadric_decimation(min(len(mesh.triangles), 3_000_000)) \
            if len(mesh.triangles) > 3_000_000 else mesh
        o3d.io.write_triangle_mesh(str(out / "mesh_zone.ply"), zone)
        s = stats[n]
        g = [x["absrel_global_test"] for x in s if x["absrel_global_test"] is not None]
        loc = [x["absrel_local_test"] for x in s if x["absrel_local_test"] is not None]
        met = {"model": n, "views": len(s),
               "absrel_test_global_median": float(np.median(g)) if g else None,
               "absrel_test_local_median": float(np.median(loc)) if loc else None,
               "mvs_pixel_fraction_median": float(np.median([x["mvs_px_frac"] for x in s if x["mvs_px_frac"] is not None]))
               if s and s[0]["mvs_px_frac"] is not None else None,
               "twin_triangles": int(len(crop.triangles)), "zone_triangles": int(len(mesh.triangles))}
        if ref is not None:
            met.update(mesh_metrics(crop, ref, args.crop_radius))
        met["per_view"] = s
        (out / "metrics.json").write_text(json.dumps(met, indent=2))
        summary["models"][n] = {k: v for k, v in met.items() if k != "per_view"}
        print(json.dumps(summary["models"][n], indent=1), flush=True)
    summary["time_s"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"-> {args.out}/ en {summary['time_s']} s", flush=True)


if __name__ == "__main__":
    main()
