"""Simulateur physique de dégradation sous-marine, pour le fine-tuning.

Idée clé : il n'existe presque pas de données sous-marines annotées en 3D.
En revanche, il existe beaucoup de données TERRESTRES avec une vérité 3D
(profondeur et poses), comme celles qui ont servi à entraîner DUSt3R.
La dégradation sous-marine est surtout PHOTOMÉTRIQUE : on peut la simuler
à partir de la profondeur, sans toucher à la géométrie, donc les annotations
3D restent valides. On obtient ainsi des paires « sous-marines » annotées
gratuitement, utilisables pour fine-tuner n'importe lequel des 3 modèles.

Modèle de formation d'image révisé (Akkaynak & Treibitz, CVPR 2018) :
    I_c = J_c · exp(-βD_c · z)  +  B∞_c · (1 - exp(-βB_c · z))
          \\__ signal atténué __/     \\______ rétrodiffusion ______/
Effets ajoutés : flou de diffusion vers l'avant, éclairage artificiel non
uniforme (spot), caustiques, neige marine (particules) et bruit de capteur.

La réfraction à travers un hublot plan agit surtout comme un zoom
(f_eau ≈ 1.33 · f_air). On la simule en multipliant la focale des
annotations : voir `simulate_flat_port`.
"""
import cv2
import numpy as np

# Plages de coefficients (m^-1) par canal R, G, B : des eaux claires et
# océaniques jusqu'aux eaux côtières turbides (inspiré des types de Jerlov).
WATER_PRESETS = {
    "clear":   {"beta_d": (0.35, 0.06, 0.04), "beta_b": (0.30, 0.05, 0.04), "B_inf": (0.05, 0.30, 0.45)},
    "coastal": {"beta_d": (0.55, 0.12, 0.18), "beta_b": (0.45, 0.10, 0.15), "B_inf": (0.06, 0.40, 0.35)},
    "turbid":  {"beta_d": (0.80, 0.30, 0.45), "beta_b": (0.70, 0.25, 0.40), "B_inf": (0.10, 0.45, 0.30)},
}


def _caustics(h, w, rng, scale=0.05, strength=0.25):
    """Motif de caustiques : somme de sinusoïdes déformées, mise au carré."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pat = np.zeros((h, w), np.float32)
    for _ in range(4):
        th = rng.uniform(0, np.pi)
        fr = rng.uniform(0.5, 1.5) * scale * 2 * np.pi
        warp = 8 * np.sin(fr * 0.3 * (xx * np.sin(th) - yy * np.cos(th)) + rng.uniform(0, 6))
        pat += np.sin(fr * (xx * np.cos(th) + yy * np.sin(th)) + warp)
    pat = (pat / 4) ** 2
    return 1 + strength * (pat / (pat.max() + 1e-6) - 0.5)


def simulate_underwater(rgb: np.ndarray, depth: np.ndarray, water: str | None = None,
                        rng: np.random.Generator | None = None, depth_scale: float = 1.0,
                        artificial_light: bool | None = None, caustics: bool | None = None,
                        marine_snow: bool | None = None) -> np.ndarray:
    """rgb : (H,W,3) uint8 ou float [0,1] ; depth : (H,W) distance caméra en mètres (0/NaN = invalide).

    depth_scale permet de simuler une scène plus ou moins lointaine (z_eff = depth * depth_scale).
    Les effets à None sont tirés au hasard (augmentation de données).
    """
    rng = rng or np.random.default_rng()
    J = rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float32)
    h, w = depth.shape
    z = np.nan_to_num(depth.astype(np.float32), nan=0.0) * depth_scale
    z[z <= 0] = z[z > 0].max() if (z > 0).any() else 5.0   # pixels invalides = arrière-plan lointain

    p = WATER_PRESETS[water or rng.choice(list(WATER_PRESETS))]
    jitter = lambda v: np.array(v, np.float32) * rng.uniform(0.7, 1.3, 3).astype(np.float32)
    bd, bb, Binf = jitter(p["beta_d"]), jitter(p["beta_b"]), np.clip(jitter(p["B_inf"]), 0, 1)

    # 1) éclairage : soleil (uniforme, + caustiques) ou spot artificiel (décroissance radiale)
    if artificial_light is None:
        artificial_light = rng.random() < 0.3
    light = np.ones((h, w), np.float32)
    if artificial_light:
        cy, cx = h * rng.uniform(0.3, 0.7), w * rng.uniform(0.3, 0.7)
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / (0.5 * max(h, w)) ** 2
        light = (1.4 * np.exp(-r2 * rng.uniform(0.8, 2.0)) / (1 + 0.1 * z ** 2)).astype(np.float32)
    elif caustics if caustics is not None else rng.random() < 0.4:
        light = _caustics(h, w, rng, scale=rng.uniform(0.02, 0.08))
    J = J * light[..., None]

    # 2) atténuation + rétrodiffusion
    zz = z[..., None]
    I = J * np.exp(-bd * zz) + Binf * (1 - np.exp(-bb * zz))

    # 3) diffusion vers l'avant : flou croissant avec la distance (2 niveaux mélangés)
    sigma = float(np.clip(np.median(z) * rng.uniform(0.2, 0.6), 0.1, 3.0))
    blurred = cv2.GaussianBlur(I, (0, 0), sigma)
    a = np.clip(z / (z.max() + 1e-6), 0, 1)[..., None]
    I = (1 - a) * I + a * blurred

    # 4) neige marine : petites taches claires et floues
    if marine_snow if marine_snow is not None else rng.random() < 0.5:
        snow = np.zeros((h, w), np.float32)
        n = int(rng.uniform(50, 400) * h * w / (512 * 384))
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        snow[ys, xs] = rng.uniform(0.3, 1.0, n)
        snow = cv2.GaussianBlur(snow, (0, 0), rng.uniform(0.7, 1.8)) * 6
        I = I + np.clip(snow, 0, 0.6)[..., None] * Binf[None, None] * 1.5

    # 5) bruit de capteur
    I = I + rng.normal(0, rng.uniform(0.005, 0.02), I.shape).astype(np.float32)
    return (np.clip(I, 0, 1) * 255 + 0.5).astype(np.uint8)


def simulate_flat_port(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, n_water: float = 1.333):
    """Approximation paraxiale d'un hublot plan : l'angle de champ est réduit d'un
    facteur ~n, ce qui équivaut à un zoom (focale × n), centré sur le point principal.
    On recadre l'image et la profondeur, puis on les ré-agrandit : (rgb, depth, K) restent cohérents.
    (Les effets non paraxiaux, c'est-à-dire la caméra non centrale, sont ignorés.)
    """
    h, w = depth.shape
    cx, cy = K[0, 2], K[1, 2]
    hw, hh = w / (2 * n_water), h / (2 * n_water)
    x0, y0 = int(round(cx - hw)), int(round(cy - hh))
    x1, y1 = int(round(cx + hw)), int(round(cy + hh))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    sx, sy = w / (x1 - x0), h / (y1 - y0)
    rgb2 = cv2.resize(rgb[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)
    depth2 = cv2.resize(depth[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_NEAREST)
    K2 = K.copy().astype(np.float64)
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (cx - x0) * sx
    K2[1, 2] = (cy - y0) * sy
    return rgb2, depth2, K2
