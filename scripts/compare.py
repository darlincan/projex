"""Tableau comparatif de TOUS les runs évalués (toutes méthodes, toutes séquences).

    poetry run python scripts/compare.py                       # cherche outputs/**/metrics.json
    poetry run python scripts/compare.py --sequence M50
    poetry run python scripts/compare.py --roots outputs ../collegue/outputs

Sorties : results/comparison.csv, results/comparison.md, results/ate_<SEQ>.png
Chaque membre du groupe peut copier ses dossiers outputs/<methode>/ dans un dépôt
commun : le tableau les agrège automatiquement.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLS = ["method", "sequence", "variant", "run", "n_images", "ate_rmse_m", "ate_median_m", "ate_rmse_pct_path",
        "cams_within_10cm", "RRA@5", "RTA@5", "RRA@15", "RTA@15", "mAA@30", "rpe_rot_deg", "rpe_trans_m",
        "sim3_scale", "metric_scale_error", "ate_rmse_m_noscale", "focal_median_px_fullres", "runtime_total_s", "peak_gpu_mem_mb",
        "n_points", "chamfer_m", "fscore@0.05", "dir"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="*", type=Path, default=[ROOT / "outputs"])
    ap.add_argument("--sequence", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    rows = []
    for r in args.roots:
        for p in sorted(r.rglob("metrics.json")):
            row = json.loads(p.read_text())
            # dossier réel du run (deux runs peuvent avoir le même nom : local / sortie d'un kernel Kaggle)
            d = p.parent.resolve()
            row["dir"] = str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d)
            rows.append(row)
    if not rows:
        raise SystemExit("Aucun metrics.json trouvé : lance d'abord scripts/evaluate.py")
    df = pd.DataFrame(rows)
    if args.sequence:
        df = df[df.sequence == args.sequence]
    df = df[[c for c in COLS if c in df.columns]].sort_values(["sequence", "ate_rmse_m"])

    args.out.mkdir(exist_ok=True)
    df.to_csv(args.out / "comparison.csv", index=False)
    fmt = df.copy()
    for c in fmt.select_dtypes("number").columns:
        fmt[c] = fmt[c].map(lambda v: f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}")
    fmt = fmt.fillna("").astype(str)
    md = ["| " + " | ".join(fmt.columns) + " |", "|" + "---|" * len(fmt.columns)]
    md += ["| " + " | ".join(r) + " |" for r in fmt.values.tolist()]
    (args.out / "comparison.md").write_text("\n".join(md) + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    for seq, d in df.groupby("sequence"):
        d = d.sort_values("ate_rmse_m")
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.2))
        labels = [f"{m} / {v} / {r}" for m, v, r in zip(d.method, d.variant, d.run)]
        ax.barh(labels, d.ate_rmse_m * 100, color="#2563eb")
        ax.invert_yaxis()
        ax.set_xlabel("ATE RMSE (cm) — plus bas = meilleur")
        ax.set_title(f"Séquence {seq}")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out / f"ate_{seq}.png", dpi=120)
        plt.close(fig)
    print(f"\n-> {args.out}/comparison.csv, comparison.md, ate_<SEQ>.png")


if __name__ == "__main__":
    main()
