"""FORMAT STANDARD DES PRÉDICTIONS — le contrat entre les 3 méthodes.

Chaque méthode (DUSt3R, MASt3R, MUSt3R) écrit ses résultats dans un dossier :

    outputs/<methode>/<SEQUENCE>/<nom_du_run>/
        poses_c2w.npy    (N,4,4) float64 : caméra -> monde, convention OpenCV,
                         dans l'ORDRE de benchmark/<SEQUENCE>/images.txt
        intrinsics.npy   (N,3,3) float64 : matrices K, en pixels de l'image
                         de taille meta["intrinsics_image_size"] = [W, H]
        cloud.ply        nuage de points coloré (dans le repère des poses)
        meta.json        voir `save_prediction`

L'unité des poses est libre (DUSt3R n'est pas métrique) : l'évaluation
estime une similitude Sim(3). Si la méthode prétend être métrique
(MASt3R...), mettre metric=True : l'erreur d'échelle sera alors interprétée.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class Prediction:
    poses_c2w: np.ndarray                    # (N,4,4)
    intrinsics: np.ndarray                   # (N,3,3)
    labels: list[str]
    method: str
    sequence: str
    variant: str
    intrinsics_image_size: tuple[int, int]   # (W, H)
    metric: bool = False
    runtime_s: dict = field(default_factory=dict)       # {"inference":..,"alignment":..,"total":..}
    peak_gpu_mem_mb: float | None = None
    params: dict = field(default_factory=dict)          # hyperparamètres du run
    points: np.ndarray | None = None                    # (P,3)
    colors: np.ndarray | None = None                    # (P,3) uint8


def save_prediction(pred: Prediction, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(pred.labels)
    assert pred.poses_c2w.shape == (n, 4, 4), pred.poses_c2w.shape
    assert pred.intrinsics.shape == (n, 3, 3), pred.intrinsics.shape
    np.save(out / "poses_c2w.npy", pred.poses_c2w.astype(np.float64))
    np.save(out / "intrinsics.npy", pred.intrinsics.astype(np.float64))
    if pred.points is not None and len(pred.points):
        trimesh.PointCloud(pred.points, colors=pred.colors).export(out / "cloud.ply")
    meta = {
        "method": pred.method,
        "sequence": pred.sequence,
        "variant": pred.variant,
        "labels": pred.labels,
        "intrinsics_image_size": list(pred.intrinsics_image_size),
        "metric": pred.metric,
        "runtime_s": pred.runtime_s,
        "peak_gpu_mem_mb": pred.peak_gpu_mem_mb,
        "params": pred.params,
        "n_points": 0 if pred.points is None else int(len(pred.points)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return out


def load_prediction(pred_dir: str | Path) -> tuple[dict, np.ndarray, np.ndarray]:
    d = Path(pred_dir)
    meta = json.loads((d / "meta.json").read_text())
    return meta, np.load(d / "poses_c2w.npy"), np.load(d / "intrinsics.npy")
