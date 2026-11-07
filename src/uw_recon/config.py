"""Lecture du protocole commun."""
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"


def load_config(path: Path | str | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    # chemins relatifs -> absolus (par rapport à la racine du projet)
    for key in ("images_dir", "gt_poses_xml"):
        cfg["dataset"][key] = str(PROJECT_ROOT / cfg["dataset"][key])
    cfg["benchmark"]["root"] = str(PROJECT_ROOT / cfg["benchmark"]["root"])
    return cfg


def focal_prior_px(cfg: dict, long_side: int, underwater: bool = True) -> float:
    """Focale a priori (pixels) pour une image dont le côté long vaut `long_side`.

    Si la calibration est connue : sa focale. Sinon, à partir de l'EXIF :
    équivalent 35 mm -> pixels via la diagonale (24x36 mm => 43.27 mm), puis,
    sous l'eau derrière un hublot plan, × indice de réfraction (~1.333).
    """
    cam = cfg["camera"]
    w, h = cam["width"], cam["height"]
    if cam.get("calibration"):
        return float(cam["calibration"]["f"] * long_side / max(w, h))
    f_full = cam["focal_35mm_equiv"] / 43.27 * np.hypot(w, h)
    if underwater:
        f_full *= cam["water_refraction_index"]
    return float(f_full * long_side / max(w, h))
