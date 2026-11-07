"""Prépare le benchmark commun : séquences figées, vérité terrain et variantes de prétraitement.

À lancer UNE fois par membre du groupe (le résultat est déterministe) :
    poetry run python scripts/prepare_benchmark.py                 # toutes les séquences
    poetry run python scripts/prepare_benchmark.py --sequences S20 M50 --variants raw uwcc

Produit benchmark/<SEQ>/{images.txt, gt_poses.npy, info.json, <variante>/*.jpg}
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import label_for_index, load_gt_poses, sequence_indices  # noqa: E402
from uw_recon.preprocess import apply_variant, resize_long_side  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    gt = load_gt_poses(cfg["dataset"]["gt_poses_xml"])
    img_dir = Path(cfg["dataset"]["images_dir"])
    root = Path(cfg["benchmark"]["root"])
    long_side = cfg["benchmark"]["stored_long_side"]
    seqs = args.sequences or list(cfg["sequences"])
    variants = args.variants or cfg["preprocessing"]

    for name in seqs:
        scfg = cfg["sequences"][name]
        labels = [label_for_index(i) for i in sequence_indices(scfg)]
        labels = [lab for lab in labels if lab in gt and (img_dir / f"{lab}.JPG").exists()]
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "images.txt").write_text("\n".join(labels) + "\n")
        poses = np.stack([gt[lab] for lab in labels])
        np.save(out / "gt_poses.npy", poses)
        steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        info = {**scfg, "name": name, "n_images": len(labels),
                "gt_path_length_m": float(steps.sum()), "gt_mean_step_m": float(steps.mean())}
        (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        print(f"[{name}] {len(labels)} images, trajet GT {steps.sum():.1f} m")

        for v in variants:
            vdir = out / v
            vdir.mkdir(exist_ok=True)
            todo = [lab for lab in labels if args.overwrite or not (vdir / f"{lab}.jpg").exists()]
            for lab in tqdm(todo, desc=f"  {name}/{v}", leave=False):
                bgr = cv2.imread(str(img_dir / f"{lab}.JPG"), cv2.IMREAD_COLOR)
                # on réduit AVANT la correction (plus rapide, et identique pour tous)
                rgb = resize_long_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), long_side)
                rgb = apply_variant(rgb, v, cfg["camera"].get("calibration"), cfg["camera"]["width"])
                cv2.imwrite(str(vdir / f"{lab}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    main()
