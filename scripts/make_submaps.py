"""Découpe le site complet en SOUS-CARTES denses et chevauchantes (comme ZONE), pour MUSt3R.

    poetry run python scripts/make_submaps.py              # écrit SUB1..SUBk + FULL dans configs/benchmark.yaml
    poetry run python scripts/make_submaps.py --k 7 --margin 1.0 --dry-run

Pourquoi : MUSt3R est précis localement (quelques cm sur la statue) mais dérive sur les longues
séquences (L200 : ATE 3,5 m). On le fait tourner sur des zones d'environ 250 images (6 min et
~6 Go de GPU chacune sur Kaggle), puis on recale les zones entre elles grâce aux images
communes (scripts/merge_submaps.py) et on affine tout par ajustement de faisceaux.

Découpage : k-moyennes sur la position (x, y) des caméras ; chaque zone reçoit aussi les images
à moins de `margin` m de sa frontière, ce qui crée les recouvrements. Comme pour ZONE, les
positions de navigation servent uniquement à découper (rôle d'un plan de plongée).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import load_gt_poses  # noqa: E402

BEGIN, END = "  # >>> sous-cartes (scripts/make_submaps.py)", "  # <<< sous-cartes"


def fmt(idx: list[int]) -> str:
    lines, cur = [], []
    for i in idx:
        cur.append(str(i))
        if len(cur) == 20:
            lines.append(", ".join(cur)); cur = []
    if cur:
        lines.append(", ".join(cur))
    return "[" + (",\n              ").join(lines) + "]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--margin", type=float, default=1.0, help="recouvrement (m)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    gt = load_gt_poses(cfg["dataset"]["gt_poses_xml"])
    labels = sorted(gt)
    idx = np.array([int(lab[-4:]) for lab in labels])
    xy = np.stack([gt[lab][:3, 3] for lab in labels])[:, :2]
    cent, _ = kmeans2(xy, args.k, minit="++", seed=args.seed)
    cent = cent[np.lexsort((cent[:, 1], cent[:, 0]))]        # ordre stable : d'ouest en est
    D = np.linalg.norm(xy[:, None] - cent[None], axis=-1)
    members = [D[:, k] <= D.min(1) + args.margin for k in range(args.k)]
    assert np.any(members, axis=0).all()

    blocks = [BEGIN,
              f"  # {args.k} zones, recouvrement {args.margin} m. FULL = les {len(idx)} images (fusion finale)."]
    for k, m in enumerate(members):
        others = [f"SUB{j + 1}:{int((m & members[j]).sum())}" for j in range(args.k)
                  if j != k and (m & members[j]).sum()]
        print(f"SUB{k + 1}: {m.sum()} images, centre {cent[k].round(1)}, communes {' '.join(others)}")
        blocks.append(f"  SUB{k + 1}:\n    description: \"Sous-carte {k + 1}/{args.k} ({m.sum()} images)\"\n"
                      f"    indices: {fmt(idx[m].tolist())}")
    blocks.append(f"  FULL:  {{start: 0, stop: {len(idx)}, step: 1, description: \"Site complet "
                  f"({len(idx)} images) : fusion des sous-cartes\"}}")
    blocks.append(END)
    if args.dry_run:
        return
    path = ROOT / "configs" / "benchmark.yaml"
    text = path.read_text()
    new = "\n".join(blocks) + "\n"
    if BEGIN in text:
        text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n", lambda _: new, text, flags=re.S)
    else:
        text = text.replace("\n# Variantes de prétraitement", "\n" + new + "\n# Variantes de prétraitement", 1)
    path.write_text(text)
    print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
