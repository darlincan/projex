"""Évaluation COMMUNE d'une ou plusieurs prédictions au format standard.

    poetry run python scripts/evaluate.py outputs/dust3r/S20/baseline_raw
    poetry run python scripts/evaluate.py outputs/*/M50/*            # tout évaluer d'un coup
    poetry run python scripts/evaluate.py <pred> --ref-cloud ref.ply   # + métriques de nuage

Écrit dans chaque dossier de prédiction :
    metrics.json      toutes les métriques (lues ensuite par compare.py)
    trajectory.png    vue de dessus : trajectoire prédite (alignée Sim(3)) et vérité terrain
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.io import load_prediction  # noqa: E402
from uw_recon.metrics import (align_poses, apply_sim3, cloud_metrics, intrinsics_summary,  # noqa: E402
                              pose_metrics, umeyama)


def plot_trajectory(gt_c2w, pred_aligned, title, path):
    cg, cp = gt_c2w[:, :3, 3], pred_aligned[:, :3, 3]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(cg[:, 0], cg[:, 1], "-", color="#1b7f3b", lw=2, label="Vérité terrain")
    ax.plot(cp[:, 0], cp[:, 1], "-", color="#c2410c", lw=1.5, label="Prédiction (Sim(3))")
    for a, b in zip(cg, cp):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#999", lw=0.5)
    ax.scatter(cg[0, 0], cg[0, 1], c="k", marker="o", zorder=5, label="Départ")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(pred_dir: Path, cfg: dict, ref_cloud: Path | None) -> dict:
    meta, poses, K = load_prediction(pred_dir)
    seq = Sequence(Path(cfg["benchmark"]["root"]) / meta["sequence"])
    if meta["labels"] != seq.labels:
        raise ValueError(f"{pred_dir} : l'ordre des images ne correspond pas à {seq.root}/images.txt")
    ev = cfg["evaluation"]
    res = {
        "method": meta["method"], "sequence": meta["sequence"], "variant": meta["variant"],
        "run": pred_dir.name, "pred_dir": str(pred_dir),
        **pose_metrics(poses, seq.gt_poses, metric=meta.get("metric", False),
                       rra_rta_thresholds=ev["rra_rta_thresholds_deg"],
                       maa_max=ev["maa_max_threshold_deg"],
                       ate_inlier_thresholds=ev["ate_inlier_thresholds_m"]),
        **intrinsics_summary(K, meta["intrinsics_image_size"], cfg["camera"]["width"]),
        "runtime_total_s": meta["runtime_s"].get("total"),
        "peak_gpu_mem_mb": meta.get("peak_gpu_mem_mb"),
        "n_points": meta.get("n_points"),
    }
    s, R, t = umeyama(poses[:, :3, 3], seq.gt_poses[:, :3, 3])
    plot_trajectory(seq.gt_poses, align_poses(poses, s, R, t),
                    f"{meta['method']} | {meta['sequence']} | {meta['variant']} | {pred_dir.name}\n"
                    f"ATE = {res['ate_rmse_m'] * 100:.1f} cm   mAA@30 = {res['mAA@30']:.3f}",
                    pred_dir / "trajectory.png")

    if ref_cloud is not None and (pred_dir / "cloud.ply").exists():
        pc = np.asarray(trimesh.load(pred_dir / "cloud.ply").vertices)
        ref = np.asarray(trimesh.load(ref_cloud).vertices)
        res.update(cloud_metrics(apply_sim3(s, R, t, pc), ref, ev["cloud_fscore_threshold_m"]))

    (pred_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred_dirs", nargs="+", type=Path)
    ap.add_argument("--ref-cloud", type=Path, default=None,
                    help="Nuage de référence (.ply, en mètres, dans le repère de la GT)")
    args = ap.parse_args()
    cfg = load_config()
    for d in args.pred_dirs:
        if not (d / "meta.json").exists():
            continue
        r = evaluate(d, cfg, args.ref_cloud)
        print(f"{d}:  ATE {r['ate_rmse_m'] * 100:6.1f} cm ({r['ate_rmse_pct_path']:.1f} % du trajet) | "
              f"RRA@5 {r['RRA@5']:.3f} RTA@5 {r['RTA@5']:.3f} mAA@30 {r['mAA@30']:.3f} | "
              f"échelle x{r['sim3_scale']:.3f} | focale {r['focal_median_px_fullres']:.0f} px | "
              f"{r['runtime_total_s']} s")


if __name__ == "__main__":
    main()
