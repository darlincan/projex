"""Corrections couleur sous-marines (indépendantes du modèle).

Pourquoi ? L'eau absorbe d'abord le rouge, puis le vert. Les images ont donc
une forte dominante verte ou bleue, avec peu de contraste. Les réseaux pointmaps,
entraînés sur des images terrestres, voient alors des statistiques de couleur
qu'ils n'ont jamais rencontrées. Ces corrections rapprochent les images du
domaine d'entraînement, sans réentraîner le réseau.

Toutes les fonctions prennent et renvoient une image RGB uint8 (H, W, 3).
"""
import cv2
import numpy as np


def _to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def gray_world(img: np.ndarray) -> np.ndarray:
    """Balance des blancs « gray-world » : la moyenne de chaque canal est
    ramenée à la moyenne globale."""
    f = _to_float(img)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    return _to_uint8(f * (means.mean() / means))


def compensate_channels(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Compensation des canaux atténués, à partir du canal vert (le mieux préservé).

    Ancuti et al., « Color Balance and Fusion for Underwater Image Enhancement »,
    IEEE TIP 2018 :  I_c' = I_c + alpha * (mean(I_g) - mean(I_c)) * (1 - I_c) * I_g
    Appliquée au rouge, ainsi qu'au bleu si ce canal est lui aussi déficitaire.
    """
    f = _to_float(img)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mg = g.mean()
    out = f.copy()
    for c, ch in ((0, r), (2, b)):
        if ch.mean() < mg:
            out[..., c] = ch + alpha * (mg - ch.mean()) * (1 - ch) * g
    return _to_uint8(out)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Égalisation adaptative du contraste, appliquée seulement à la luminance
    (canal L de l'espace Lab) pour ne pas modifier les couleurs."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def uwcc(img: np.ndarray) -> np.ndarray:
    """Chaîne complète : compensation rouge/bleu -> gray-world -> CLAHE."""
    return clahe(gray_world(compensate_channels(img)))


def undistort(img: np.ndarray, calib: dict, full_width: int) -> np.ndarray:
    """Corrige la distorsion du grand-angle GoPro (modèle de Brown, calibration Metashape).

    Les modèles pointmaps supposent une caméra sténopé (pinhole) parfaite. Or le
    grand-angle GoPro courbe fortement les lignes (k1 = -0.22), ce qui viole cette hypothèse.
    Image de sortie : même taille et même focale, point principal recentré.
    Conversion Metashape -> OpenCV : p1_cv = P2 et p2_cv = P1.
    """
    h, w = img.shape[:2]
    s = w / full_width                               # l'image a déjà été réduite
    f = calib["f"] * s
    K = np.array([[f, 0, w / 2 + calib["cx"] * s], [0, f, h / 2 + calib["cy"] * s], [0, 0, 1]])
    dist = np.array([calib["k1"], calib["k2"], calib["p2"], calib["p1"], calib["k3"]])
    K_new = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_32FC1)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


VARIANTS = {
    "raw": lambda im: im,
    "wb": gray_world,
    "clahe": clahe,
    "uwcc": uwcc,
}


def apply_variant(img: np.ndarray, variant: str, calib: dict | None = None,
                  full_width: int | None = None) -> np.ndarray:
    """variant : 'raw', 'wb', 'clahe', 'uwcc', 'undist' ou 'undist_<couleur>' (ex. 'undist_uwcc')."""
    if variant.startswith("undist"):
        if calib is None:
            raise ValueError("La variante 'undist' nécessite la calibration (configs/benchmark.yaml)")
        img = undistort(img, calib, full_width)
        variant = variant[len("undist"):].lstrip("_") or "raw"
    if variant not in VARIANTS:
        raise ValueError(f"Variante inconnue '{variant}'. Choix : {list(VARIANTS)} (+ préfixe 'undist_')")
    return VARIANTS[variant](img)


def resize_long_side(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
