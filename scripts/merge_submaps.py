"""Recale les sous-cartes MUSt3R entre elles et les fusionne en un seul run sur le site complet (FULL).

    poetry run python scripts/merge_submaps.py --runs outputs/must3r/SUB*/sub_undist_ref1 --name merged
    poetry run python scripts/refine_poses.py outputs/must3r/FULL/merged          # ajustement de faisceaux global

Principe (sans vérité terrain) :
  1. graphe des sous-cartes : deux sous-cartes sont reliées si elles partagent des images ;
  2. arbre couvrant de poids maximal (on recale d'abord les paires qui partagent le plus d'images),
     racine = la sous-carte la plus connectée ;
  3. pour chaque arête, similitude Sim(3) entre les centres des caméras communes (Umeyama robuste :
     on retire les caméras incohérentes puis on réestime), composée jusqu'à la racine ;
  4. chaque image prend la pose de la sous-carte où elle est la plus « centrale » (la plus proche
     du centre de cette sous-carte), car les bords d'une sous-carte sont les moins bien contraints ;
  5. les cartes de points par vue (views.npz) sont remises à l'échelle de la racine.
Sortie : outputs/must3r/FULL/<name>/ au format standard + views.npz + merge_report.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.fusion import fuse, load_views  # noqa: E402
from uw_recon.metrics import apply_sim3, umeyama  # noqa: E402


def robust_sim3(src, dst, iters=3, k=2.5):
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, t = umeyama(src[keep], dst[keep], with_scale=True)
        r = np.linalg.norm(apply_sim3(s, R, t, src) - dst, axis=1)
        new = r <= max(k * np.median(r[keep]), 1e-9)
        if new.sum() < 6 or (new == keep).all():
            break
        keep = new
    return (s, R, t), r, keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--name", default="merged")
    ap.add_argument("--min-shared", type=int, default=15)
    ap.add_argument("--preview-subsample", type=int, default=4, help="1 pixel sur n² dans le nuage d'aperçu")
    args = ap.parse_args()

    cfg = load_config()
    full = Sequence(Path(cfg["benchmark"]["root"]) / "FULL")
    subs = []
    for r in args.runs:
        r = r.resolve()
        meta = json.loads((r / "meta.json").read_text())
        subs.append({"run": r, "name": meta["sequence"], "labels": meta["labels"],
                     "poses": np.load(r / "poses_c2w.npy"), "K": np.load(r / "intrinsics.npy"), "meta": meta})
    n = len(subs)
    pos = [{lab: i for i, lab in enumerate(s["labels"])} for s in subs]
    shared = np.array([[len(set(pos[a]) & set(pos[b])) if a != b else 0 for b in range(n)] for a in range(n)])

    # arbre couvrant de poids maximal (Prim), racine = la plus connectée
    root = int(np.argmax((shared >= args.min_shared).sum(1) * 1e6 + shared.sum(1)))
    sim = {root: (1.0, np.eye(3), np.zeros(3))}        # sous-carte -> repère racine
    edges = []
    while len(sim) < n:
        cand = [(shared[a, b], a, b) for a in sim for b in range(n) if b not in sim and shared[a, b] >= args.min_shared]
        if not cand:
            raise SystemExit(f"Sous-cartes non reliées : {[subs[b]['name'] for b in range(n) if b not in sim]}")
        w, a, b = max(cand)
        common = sorted(set(pos[a]) & set(pos[b]))
        src = np.stack([subs[b]["poses"][pos[b][c]][:3, 3] for c in common])
        dst = np.stack([subs[a]["poses"][pos[a][c]][:3, 3] for c in common])
        (s, R, t), res, keep = robust_sim3(src, dst)
        sa, Ra, ta = sim[a]                                # composition : b -> a -> racine
        sim[b] = (sa * s, Ra @ R, sa * Ra @ t + ta)
        scale_a = np.median(np.linalg.norm(dst - dst.mean(0), axis=1))
        edges.append({"parent": subs[a]["name"], "child": subs[b]["name"], "shared": int(w),
                      "kept": int(keep.sum()), "scale": round(float(s), 4),
                      "residual_median_rel": round(float(np.median(res[keep]) / scale_a), 4)})
        print(f"{subs[b]['name']} -> {subs[a]['name']} : {w} images communes ({keep.sum()} gardées), "
              f"échelle x{s:.3f}, résidu médian {np.median(res[keep]) / scale_a * 100:.1f} % de l'étendue")

    # centre de chaque sous-carte dans le repère racine
    def to_root(k, T):
        s, R, t = sim[k]
        out = np.eye(4)
        out[:3, :3] = R @ T[:3, :3]
        out[:3, 3] = s * R @ T[:3, 3] + t
        return out
    centers = [np.mean([to_root(k, T)[:3, 3] for T in subs[k]["poses"]], axis=0) for k in range(n)]

    poses, Ks, src_of, scales = [], [], [], []
    for lab in full.labels:
        ks = [k for k in range(n) if lab in pos[k]]
        if not ks:
            raise SystemExit(f"{lab} n'appartient à aucune sous-carte")
        cands = [(np.linalg.norm(to_root(k, subs[k]["poses"][pos[k][lab]])[:3, 3] - centers[k]), k) for k in ks]
        k = min(cands)[1]
        poses.append(to_root(k, subs[k]["poses"][pos[k][lab]]))
        Ks.append(subs[k]["K"][pos[k][lab]])
        src_of.append(k); scales.append(sim[k][0])
    poses, Ks = np.stack(poses), np.stack(Ks)

    out = subs[root]["run"].parents[1] / "FULL" / args.name
    out.mkdir(parents=True, exist_ok=True)
    # cartes de points par vue, remises à l'échelle de la racine
    # tableaux préalloués, remplis sous-carte par sous-carte (une seule sous-carte en mémoire à la fois)
    src_of_a, views = np.array(src_of), None
    for k in range(n):
        idx = np.flatnonzero(src_of_a == k)
        if not len(idx):
            continue
        v = load_views(subs[k]["run"] / "views.npz")
        if views is None:
            N = len(full.labels)
            views = {key: np.empty((N,) + v[key].shape[1:], v[key].dtype) for key in ("pts_cam", "conf", "colors")}
        for j in idx:
            i = pos[k][full.labels[j]]
            views["pts_cam"][j] = (v["pts_cam"][i].astype(np.float32) * scales[j]).astype(np.float16)
            views["conf"][j] = v["conf"][i]; views["colors"][j] = v["colors"][i]
        del v
    np.savez(out / "views.npz", **views)
    np.save(out / "poses_c2w.npy", poses)
    np.save(out / "intrinsics.npy", Ks)
    p, c = fuse(views, poses, min_conf=1.5, subsample=args.preview_subsample)
    trimesh.PointCloud(p, colors=c).export(out / "cloud.ply")
    m0 = subs[root]["meta"]
    meta = {"method": m0.get("method", "must3r"), "sequence": "FULL", "variant": m0["variant"], "labels": full.labels,
            "intrinsics_image_size": m0["intrinsics_image_size"], "metric": False,
            "runtime_s": {"submaps_total": round(sum(s["meta"]["runtime_s"].get("total", 0) for s in subs), 1)},
            "peak_gpu_mem_mb": max(s["meta"].get("peak_gpu_mem_mb") or 0 for s in subs),
            "params": {"merge": {"root": subs[root]["name"], "edges": edges,
                                 "runs": [str(s["run"].relative_to(ROOT)) for s in subs],
                                 "images_per_submap_used": {subs[k]["name"]: int(np.sum(np.array(src_of) == k))
                                                            for k in range(n)}}},
            "n_points": int(len(p))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (out / "metrics.json").unlink(missing_ok=True)
    print(f"{len(full.labels)} images, racine {subs[root]['name']} -> {out.relative_to(ROOT)}")
    print(f"Évaluer : poetry run python scripts/evaluate.py {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
