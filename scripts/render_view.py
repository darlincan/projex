"""Rendu d'un ou plusieurs jumeaux depuis le point de vue d'une VRAIE photo, à côté de la photo.

    poetry run python scripts/render_view.py --image 70 --out results/statue_view_0070.png \
        outputs/must3r/ZONE/statue_must3r/twin outputs/must3r/ZONE/statue_ba_scaled/twin
    # vues VIRTUELLES en orbite autour de la statue (angles qu'aucune photo n'a pris)
    poetry run python scripts/render_view.py --orbit 4 --out results/statue_orbit.png <twin> [<twin>...]

Le nuage twin_cloud.ply est dans le repère de la navigation (mètres) : on le projette avec la pose de
navigation de la photo et la focale officielle (images « undist »), avec un tampon de profondeur.
Ombrage : la couleur est modulée par l'orientation locale de la surface (normales estimées dans
l'image), pour voir le relief malgré les couleurs uniformes de l'eau.
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import label_for_index, load_gt_poses  # noqa: E402


def render(pts, cols, c2w, f, W, H, splat=1, normals=None):
    w2c = np.linalg.inv(c2w)
    pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
    m = pc[:, 2] > 0.05
    pc, cols = pc[m], cols[m]
    nc = normals[m] @ w2c[:3, :3].T if normals is not None else None
    u = np.round(f * pc[:, 0] / pc[:, 2] + W / 2).astype(int)
    v = np.round(f * pc[:, 1] / pc[:, 2] + H / 2).astype(int)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, cols = u[m], v[m], pc[m, 2], cols[m]
    if nc is not None:   # ombrage par les normales du maillage, orientées vers la caméra
        nc = nc[m]
        nc = np.where((nc * pc[m]).sum(1, keepdims=True) > 0, -nc, nc)
        light = np.array([0.4, -0.5, -0.75]); light /= np.linalg.norm(light)
        cols = (np.clip(nc @ light, 0.12, 1.0)[:, None] * 255).repeat(3, 1).astype(np.uint8)
    order = np.argsort(-z)                       # du plus loin au plus proche : le proche écrase
    depth = np.full((H, W), np.inf, np.float32)
    img = np.zeros((H, W, 3), np.uint8)
    for du in range(-splat, splat + 1):
        for dv in range(-splat, splat + 1):
            uu, vv = np.clip(u + du, 0, W - 1), np.clip(v + dv, 0, H - 1)
            uu, vv, zz, cc = uu[order], vv[order], z[order], cols[order]
            closer = zz < depth[vv, uu]
            depth[vv[closer], uu[closer]] = zz[closer]
            img[vv[closer], uu[closer]] = cc[closer]
    valid = np.isfinite(depth)
    d = np.where(valid, depth, 0).astype(np.float32)
    d = cv2.medianBlur(d, 5)
    gx, gy = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=5)
    n = np.dstack([-gx * f / np.maximum(d, 1e-3), -gy * f / np.maximum(d, 1e-3), np.ones_like(d) * 32])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([0.4, -0.5, 0.75]); light /= np.linalg.norm(light)
    shade = np.clip(n @ light, 0.15, 1.0)
    gray = np.clip(shade * 255, 0, 255).astype(np.uint8)
    gray[~valid] = 255
    return img, gray, valid


def look_at(eye, target, up=(0, 0, 1)):
    """Pose caméra -> monde (OpenCV : x droite, y bas, z devant) regardant target depuis eye."""
    fwd = np.asarray(target, float) - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, eye
    return T


STATUE = np.array([-1.98, 3.06, -4.17])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("twins", nargs="+", type=Path, help="dossiers twin/ (contenant twin_cloud.ply)")
    ap.add_argument("--image", type=int, default=70, help="numéro de la photo (point de vue)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--orbit", type=int, default=0, help="nombre de vues virtuelles autour de la statue")
    ap.add_argument("--elev", type=float, default=30.0, help="élévation des vues virtuelles (degrés)")
    ap.add_argument("--dist", type=float, default=2.2, help="distance des vues virtuelles (m)")
    args = ap.parse_args()
    if args.orbit:
        return orbit(args)

    cfg = load_config()
    lab = label_for_index(args.image)
    c2w = load_gt_poses(cfg["dataset"]["gt_poses_xml"])[lab]
    photo = cv2.imread(str(Path(cfg["benchmark"]["root"]) / "FULL" / "undist" / f"{lab}.jpg"))[..., ::-1]
    H, W = photo.shape[0] * args.width // photo.shape[1], args.width
    photo = cv2.resize(photo, (W, H))
    f = cfg["camera"]["calibration"]["f"] * W / cfg["camera"]["width"]

    fig, ax = plt.subplots(len(args.twins) + 1, 2, figsize=(12, 4.6 * (len(args.twins) + 1)), squeeze=False)
    ax[0, 0].imshow(photo); ax[0, 0].set_title(f"photo {args.image:04d} (point de vue du rendu)")
    ax[0, 1].axis("off")
    for k, t in enumerate(args.twins, 1):
        pc = trimesh.load(t / "twin_cloud.ply")
        img, gray, _ = render(np.asarray(pc.vertices), np.asarray(pc.colors)[:, :3], c2w, f, W, H)
        name = f"{t.parent.name}/{t.name}" if t.name != "twin" else t.parent.name
        ax[k, 0].imshow(img); ax[k, 0].set_title(f"{name} : couleurs")
        ax[k, 1].imshow(gray, cmap="gray", vmin=0, vmax=255); ax[k, 1].set_title(f"{name} : relief (ombrage)")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=80)
    print("->", args.out)


def orbit(args):
    cfg = load_config()
    W, H = args.width, args.width * 3 // 4
    f = cfg["camera"]["calibration"]["f"] * W / cfg["camera"]["width"]
    target = STATUE + np.array([0, 0, -0.4])
    el = np.radians(args.elev)
    eyes = [target + args.dist * np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
            for a in np.linspace(0, 2 * np.pi, args.orbit, endpoint=False)]
    fig, ax = plt.subplots(len(args.twins), args.orbit, figsize=(4.2 * args.orbit, 3.4 * len(args.twins)),
                           squeeze=False)
    for k, t in enumerate(args.twins):
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(t / "twin_mesh.ply"))
        mesh = mesh.subdivide_midpoint(1) if len(mesh.vertices) < 2_000_000 else mesh
        mesh.compute_vertex_normals()
        P, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
        name = t.parent.name if t.name == "twin" else f"{t.parent.name}/{t.name}"
        for j, eye in enumerate(eyes):
            img, _, _ = render(P, np.zeros_like(P, np.uint8), look_at(eye, target), f, W, H, splat=2, normals=N)
            img[img.sum(2) == 0] = 255
            ax[k, j].imshow(img)
            ax[k, j].set_title(f"{name} | azimut {360 * j // args.orbit}°", fontsize=9)
            ax[k, j].set_xticks([]); ax[k, j].set_yticks([])
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=70)
    print("->", args.out)


if __name__ == "__main__":
    main()
