"""Vérité terrain et séquences figées du benchmark."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def load_gt_poses(xml_path: str | Path) -> dict[str, np.ndarray]:
    """Lit le XML de poses (format SEAL/Metashape) -> {label: pose 4x4 caméra->monde}."""
    root = ET.parse(xml_path).getroot()
    poses = {}
    for cam in root.findall("camera"):
        T = np.array(cam.find("transform").text.split(), dtype=np.float64).reshape(4, 4)
        poses[cam.get("label")] = T
    return poses


def sequence_indices(seq_cfg: dict) -> list[int]:
    if "indices" in seq_cfg:          # liste explicite (ex. SIRENE)
        return list(seq_cfg["indices"])
    return list(range(seq_cfg["start"], seq_cfg["stop"], seq_cfg["step"]))


def label_for_index(idx: int) -> str:
    return f"SR202204_LDM-S_D01_{idx:04d}"


class Sequence:
    """Une séquence préparée par scripts/prepare_benchmark.py :

    benchmark/<SEQ>/
        images.txt          liste ordonnée des labels (référence pour TOUTES les méthodes)
        gt_poses.npy        (N,4,4) caméra->monde, en mètres
        info.json
        <variante>/xxx.jpg  images prétraitées (raw, wb, clahe, uwcc)
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.name = self.root.name
        self.labels = (self.root / "images.txt").read_text().split()
        self.gt_poses = np.load(self.root / "gt_poses.npy")
        self.info = json.loads((self.root / "info.json").read_text())

    def __len__(self) -> int:
        return len(self.labels)

    def image_paths(self, variant: str = "raw") -> list[str]:
        d = self.root / variant
        if not d.is_dir():
            raise FileNotFoundError(f"Variante '{variant}' absente : lance scripts/prepare_benchmark.py")
        return [str(d / f"{lab}.jpg") for lab in self.labels]
