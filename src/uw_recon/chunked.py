"""Reconstruction PAR BLOCS pour les modèles « feed-forward » sans mémoire (VGGT, pi^3).

Ces réseaux traitent toutes les images d'un coup : la mémoire GPU croît avec le nombre d'images
(~11 Go pour 50 images sur VGGT). Une séquence longue est donc découpée en blocs qui se recouvrent
(ex. 48 images dont 16 communes avec le bloc suivant). Chaque bloc a son propre repère et sa propre
échelle ; on recale le bloc k sur les blocs déjà placés par une similitude Sim(3) estimée sur les
cartes de points des images COMMUNES, pixel à pixel (des milliers de points 3D, pas seulement les
centres des caméras, qui sont presque alignés le long de la trajectoire).

Interface : chaque modèle fournit `infer(images) -> (c2w (n,4,4), pts_cam (n,H,W,3), conf (n,H,W))`.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from .fusion import depth_edge_mask, save_views
from .metrics import umeyama

W_NET, H_NET = 504, 378   # multiples de 14 et rapport 4:3 exact (pas de recadrage, focale isotrope)


def load_images(files, W=W_NET, H=H_NET):
    cols = []
    for f in files:
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        cols.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    cols = np.stack(cols)
    return torch.from_numpy(cols).permute(0, 3, 1, 2).float() / 255, cols


def chunk_ranges(n, size, overlap):
    if n <= size:
        return [(0, n)]
    step = size - overlap
    r, s = [], 0
    while True:
        e = min(s + size, n)
        r.append((max(0, e - size), e))
        if e == n:
            return r
        s += step


def _sim3_from_pointmaps(src, dst, w, n_max=30000, iters=4):
    """Sim(3) robuste src -> dst (points (M,3) appariés), pondération par tirage."""
    rng = np.random.default_rng(0)
    p = w / w.sum()
    idx = rng.choice(len(src), min(n_max, len(src)), replace=False, p=p)
    a, b = src[idx], dst[idx]
    keep = np.ones(len(a), bool)
    for _ in range(iters):
        s, R, t = umeyama(a[keep], b[keep], with_scale=True)
        r = np.linalg.norm((s * (R @ a.T)).T + t - b, axis=1)
        keep = r <= 2.5 * np.median(r[keep])
    return s, R, t, float(np.median(r[keep]))


def to_world(pc, c2w):
    return pc @ c2w[:3, :3].T + c2w[:3, 3]


def reconstruct_chunked(files, infer, chunk=48, overlap=16, conf_pct=50.0, edge_rel=None,
                        save_view_maps=False, log=print):
    """Renvoie le dict attendu par uw_recon.runner.run (poses, intrinsèques, nuage...)."""
    imgs, cols = load_images(files)
    n, H, W = len(files), imgs.shape[2], imgs.shape[3]
    ranges = chunk_ranges(n, chunk, overlap)
    log(f"{n} images en {len(ranges)} bloc(s) de {chunk} (recouvrement {overlap}), {W}x{H}")
    c2w = np.zeros((n, 4, 4)); pc = np.zeros((n, H, W, 3), np.float32); cf = np.zeros((n, H, W), np.float32)
    fx = np.zeros(n)
    owner = -np.ones(n, int)
    report, t0 = [], time.time()
    for k, (s, e) in enumerate(ranges):
        P, X, C, F = infer(imgs[s:e])
        if k == 0:
            S, R, t, res = 1.0, np.eye(3), np.zeros(3), 0.0
        else:
            ov = [i for i in range(s, e) if owner[i] >= 0]
            src, dst, ww = [], [], []
            for i in ov:
                j = i - s
                thr_a = np.percentile(C[j], conf_pct); thr_b = np.percentile(cf[i], conf_pct)
                m = (C[j] >= thr_a) & (cf[i] >= thr_b) & (X[j][..., 2] > 0) & (pc[i][..., 2] > 0)
                src.append(to_world(X[j][m], P[j])); dst.append(to_world(pc[i][m], c2w[i]))
                ww.append(np.minimum(C[j][m], cf[i][m]))
            S, R, t, res = _sim3_from_pointmaps(np.concatenate(src), np.concatenate(dst), np.concatenate(ww))
        T = np.eye(4); T[:3, :3] = S * R; T[:3, 3] = t
        mid = (s + e) / 2
        for j, i in enumerate(range(s, e)):
            # une image commune à deux blocs garde la pose du bloc où elle est la plus centrale
            if owner[i] >= 0:
                so, eo = ranges[owner[i]]
                if abs(i - (so + eo) / 2) <= abs(i - mid):
                    continue
            Pi = T @ P[j]
            Pi[:3, :3] /= S                                   # rotation pure
            c2w[i] = Pi; pc[i] = X[j] * S; cf[i] = C[j]; fx[i] = F[j]; owner[i] = k
        report.append({"chunk": k, "range": [int(s), int(e)], "scale_to_global": float(S),
                       "align_residual_median": res})
        log(f"  bloc {k + 1}/{len(ranges)} [{s}:{e}] échelle {S:.3f} résidu {res:.4f} ({time.time() - t0:.0f} s)")

    pts, pcol, Ks = [], [], []
    for i in range(n):
        m = (cf[i] >= np.percentile(cf[i], conf_pct)) & (pc[i][..., 2] > 0)
        if edge_rel:
            m &= ~depth_edge_mask(pc[i][..., 2], edge_rel)
        m[1::2, :] = False; m[:, 1::2] = False               # 1 pixel sur 4 dans le nuage
        pts.append(to_world(pc[i][m], c2w[i])); pcol.append(cols[i][m])
        Ks.append(np.array([[fx[i], 0, W / 2], [0, fx[i], H / 2], [0, 0, 1]]))
    out = {"poses_c2w": c2w, "intrinsics": np.stack(Ks), "image_size": (W, H),
           "points": np.concatenate(pts).astype(np.float32), "colors": np.concatenate(pcol),
           "metric": False, "params": {"chunks": report, "chunk": chunk, "overlap": overlap}}
    if save_view_maps:
        out["save_extra"] = lambda d: save_views(d / "views.npz", list(pc), list(cf), list(cols))
    return out


def focal_from_local_points(X, conf, W, H):
    """Focale (px) qui projette au mieux les points caméra X (n,H,W,3) sur leurs pixels (centre fixe)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    a = np.stack([u - W / 2, v - H / 2], -1)
    out = []
    for x, c in zip(X, conf):
        m = (x[..., 2] > 1e-6) & (c >= np.percentile(c, 50))
        b = x[m][:, :2] / x[m][:, 2:3]
        out.append(float((a[m] * b).sum() / (b * b).sum()))
    return np.array(out)
