"""Métriques communes (identiques pour les 3 méthodes).

Poses (vérité terrain disponible, en mètres) :
  - ATE  : Absolute Trajectory Error. On cherche la similitude Sim(3)
           (échelle s, rotation R, translation t) qui superpose au mieux les
           centres caméra prédits sur la GT (Umeyama 1991), puis on mesure
           l'écart résiduel de chaque caméra, en MÈTRES.
  - Échelle : s indique comment passer des unités du modèle aux mètres.
           Pour une méthode métrique, s devrait valoir 1 (erreur = |s - 1|).
  - RRA / RTA @ τ : pourcentage de paires d'images dont l'erreur de
           rotation (RRA) ou de direction de translation (RTA) relatives est < τ°.
  - mAA@30 : aire sous la courbe de précision min(RRA, RTA) pour τ = 1..30°
           (métrique standard de DUSt3R, MASt3R et MUSt3R).
  - RPE  : erreurs relatives entre images consécutives (dérive locale).

Nuage de points (si un nuage de référence est fourni) :
  - accuracy, completeness, Chamfer distance, F-score@τ.
"""
import numpy as np
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------------- Sim(3)
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Trouve s, R, t minimisant ||dst - (s R src + t)||². src, dst : (N,3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim3(s, R, t, pts: np.ndarray) -> np.ndarray:
    return s * pts @ R.T + t


def align_poses(pred_c2w: np.ndarray, s, R, t) -> np.ndarray:
    """Applique la similitude aux poses (rotation + centre ; l'échelle ne touche que les centres)."""
    out = pred_c2w.copy()
    out[:, :3, :3] = R @ pred_c2w[:, :3, :3]
    out[:, :3, 3] = apply_sim3(s, R, t, pred_c2w[:, :3, 3])
    return out


# ----------------------------------------------------------------------------- outils
def _rot_angle_deg(R: np.ndarray) -> np.ndarray:
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _vec_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def relative_poses(c2w: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """T_ij = inv(T_i) @ T_j : pose de la caméra j exprimée dans le repère de la caméra i."""
    inv = np.linalg.inv(c2w)
    return inv[pairs[:, 0]] @ c2w[pairs[:, 1]]


# ----------------------------------------------------------------------------- métriques de poses
def pose_metrics(pred_c2w: np.ndarray, gt_c2w: np.ndarray, metric: bool = False,
                 rra_rta_thresholds=(5, 15, 30), maa_max=30,
                 ate_inlier_thresholds=(0.05, 0.10, 0.25)) -> dict:
    n = len(gt_c2w)
    assert pred_c2w.shape == gt_c2w.shape, (pred_c2w.shape, gt_c2w.shape)
    res: dict = {"n_images": n}
    finite = np.isfinite(pred_c2w).all(axis=(1, 2))
    res["registration_rate"] = float(finite.mean())
    if finite.sum() < 3:
        return res
    pred_c2w, gt_c2w = pred_c2w[finite], gt_c2w[finite]

    # --- ATE après Sim(3)
    cp, cg = pred_c2w[:, :3, 3], gt_c2w[:, :3, 3]
    s, R, t = umeyama(cp, cg, with_scale=True)
    err = np.linalg.norm(apply_sim3(s, R, t, cp) - cg, axis=1)
    path_len = float(np.linalg.norm(np.diff(cg, axis=0), axis=1).sum())
    res.update({
        "ate_rmse_m": float(np.sqrt((err ** 2).mean())),
        "ate_median_m": float(np.median(err)),
        "ate_max_m": float(err.max()),
        "ate_rmse_pct_path": float(100 * np.sqrt((err ** 2).mean()) / max(path_len, 1e-9)),
        "gt_path_length_m": path_len,
        "sim3_scale": s,                       # unités du modèle -> mètres
    })
    for thr in ate_inlier_thresholds:
        res[f"cams_within_{int(thr * 100)}cm"] = float((err < thr).mean())
    # Échelle métrique (Q4) : on évalue aussi SANS corriger l'échelle, pour toutes les méthodes.
    # Pour une méthode non métrique (DUSt3R), ces deux valeurs sont simplement mauvaises : c'est attendu.
    s1, R1, t1 = umeyama(cp, cg, with_scale=False)
    err1 = np.linalg.norm(apply_sim3(1.0, R1, t1, cp) - cg, axis=1)
    res["ate_rmse_m_noscale"] = float(np.sqrt((err1 ** 2).mean()))
    res["metric_scale_error"] = float(abs(s - 1.0))
    res["claims_metric"] = bool(metric)

    # --- erreurs relatives sur toutes les paires (indépendantes du repère et de l'échelle)
    ii, jj = np.triu_indices(len(gt_c2w), k=1)
    pairs = np.stack([ii, jj], 1)
    rp, rg = relative_poses(pred_c2w, pairs), relative_poses(gt_c2w, pairs)
    rot_err = _rot_angle_deg(np.swapaxes(rp[:, :3, :3], 1, 2) @ rg[:, :3, :3])
    trans_err = _vec_angle_deg(rp[:, :3, 3], rg[:, :3, 3])
    for thr in rra_rta_thresholds:
        res[f"RRA@{thr}"] = float((rot_err < thr).mean())
        res[f"RTA@{thr}"] = float((trans_err < thr).mean())
    worst = np.maximum(rot_err, trans_err)
    res[f"mAA@{maa_max}"] = float(np.mean([(worst < t_).mean() for t_ in range(1, maa_max + 1)]))
    res["rot_err_median_deg"] = float(np.median(rot_err))
    res["trans_dir_err_median_deg"] = float(np.median(trans_err))

    # --- RPE entre images consécutives (dérive locale), translation remise en mètres
    cons = np.stack([np.arange(len(gt_c2w) - 1), np.arange(1, len(gt_c2w))], 1)
    rp, rg = relative_poses(pred_c2w, cons), relative_poses(gt_c2w, cons)
    res["rpe_rot_deg"] = float(np.mean(_rot_angle_deg(np.swapaxes(rp[:, :3, :3], 1, 2) @ rg[:, :3, :3])))
    res["rpe_trans_m"] = float(np.mean(np.linalg.norm(s * rp[:, :3, 3] - rg[:, :3, 3], axis=1)))
    return res


def intrinsics_summary(K: np.ndarray, image_size, full_long_side: int) -> dict:
    """Focale médiane prédite, ramenée à la résolution native (pour comparer à l'a priori)."""
    W, H = image_size
    f = np.sqrt(K[:, 0, 0] * K[:, 1, 1])
    k = full_long_side / max(W, H)
    return {"focal_median_px_fullres": float(np.median(f) * k),
            "focal_std_px_fullres": float(np.std(f) * k)}


# ----------------------------------------------------------------------------- métriques de nuage
def cloud_metrics(pred_pts: np.ndarray, ref_pts: np.ndarray, threshold: float,
                  max_points: int = 200_000, seed: int = 0) -> dict:
    """Pred et ref doivent déjà être dans le même repère (mètres)."""
    rng = np.random.default_rng(seed)
    if len(pred_pts) > max_points:
        pred_pts = pred_pts[rng.choice(len(pred_pts), max_points, replace=False)]
    if len(ref_pts) > max_points:
        ref_pts = ref_pts[rng.choice(len(ref_pts), max_points, replace=False)]
    d_acc, _ = cKDTree(ref_pts).query(pred_pts)    # précision : pred -> ref
    d_comp, _ = cKDTree(pred_pts).query(ref_pts)   # complétude : ref -> pred
    prec, rec = (d_acc < threshold).mean(), (d_comp < threshold).mean()
    return {
        "accuracy_m": float(np.mean(d_acc)),
        "completeness_m": float(np.mean(d_comp)),
        "chamfer_m": float((np.mean(d_acc) + np.mean(d_comp)) / 2),
        f"precision@{threshold}": float(prec),
        f"recall@{threshold}": float(rec),
        f"fscore@{threshold}": float(2 * prec * rec / max(prec + rec, 1e-12)),
    }
