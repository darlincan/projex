"""Affine les poses d'un run par AJUSTEMENT DE FAISCEAUX (COLMAP), en partant des poses du modèle.

    poetry run python scripts/refine_poses.py outputs/must3r/STATUE/statue_undist_ref1
    poetry run python scripts/refine_poses.py outputs/must3r/ZONE/twin_views --feature-variant undist_uwcc

Principe : MUSt3R donne de bonnes poses LOCALES mais leur cohérence globale (entre passages)
est limitée (20-30 cm sur ZONE). On garde ces poses comme point de départ, et on les affine
avec des correspondances classiques entre images en pleine résolution :
    1. points SIFT sur les images 1024 px (corrigées de la distorsion => caméra sténopé)
    2. appariement des seules paires PROCHES d'après les poses MUSt3R (vues voisines et
       orientées pareil) : pas de recherche exhaustive, et pas de paires absurdes
    3. triangulation avec les poses MUSt3R fixées (seuil de reprojection large au 1er tour)
    4. ajustement de faisceaux (poses + points + focale), puis re-triangulation et nouveau
       tour avec des seuils stricts
Les poses GT ne sont utilisées nulle part (seulement par evaluate.py ensuite).

Sortie : un run <run>_ba/ au format standard (mêmes unités et même repère que le run d'origine),
avec views.npz lié au run d'origine si présent -> scripts/fuse_views.py pour refaire le nuage.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_recon.config import load_config  # noqa: E402
from uw_recon.dataset import Sequence  # noqa: E402
from uw_recon.metrics import umeyama, apply_sim3  # noqa: E402


def pose_pairs(poses: np.ndarray, k: int, max_angle: float, seq_window: int) -> set[tuple[int, int]]:
    """Paires à apparier : les k vues les plus proches (centres) dont l'axe optique diffère de
    moins de max_angle degrés, plus les voisines dans l'ordre de la séquence."""
    C, Z = poses[:, :3, 3], poses[:, :3, 2]
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    cos = np.clip(Z @ Z.T, -1, 1)
    D[np.degrees(np.arccos(cos)) > max_angle] = np.inf
    np.fill_diagonal(D, np.inf)
    pairs = set()
    for i in range(len(poses)):
        for j in np.argsort(D[i])[:k]:
            if np.isfinite(D[i, j]):
                pairs.add((min(i, j), max(i, j)))
        for j in range(i + 1, min(i + 1 + seq_window, len(poses))):
            pairs.add((i, j))
    return pairs


def to_rigid(c2w: np.ndarray) -> pycolmap.Rigid3d:
    w2c = np.linalg.inv(c2w)
    return pycolmap.Rigid3d(w2c[:3, :4])


def from_rigid(cam_from_world) -> np.ndarray:
    T = np.eye(4)
    T[:3, :4] = cam_from_world.matrix()
    return np.linalg.inv(T)


def triangulate(rec, db, img_dir, work, max_err):
    opt = pycolmap.IncrementalPipelineOptions()
    opt.triangulation.complete_max_reproj_error = max_err
    opt.triangulation.merge_max_reproj_error = max_err
    opt.triangulation.create_max_angle_error = 2.0 if max_err <= 4 else 4.0
    opt.mapper.filter_max_reproj_error = max_err
    work.mkdir(parents=True, exist_ok=True)
    return pycolmap.triangulate_points(rec, db, img_dir, work, clear_points=True, options=opt,
                                       refine_intrinsics=False)


def bundle_adjust(rec, refine_focal: bool, huber: float):
    opt = pycolmap.BundleAdjustmentOptions()
    opt.refine_focal_length = refine_focal
    opt.refine_principal_point = False
    opt.refine_extra_params = False
    opt.print_summary = False
    opt.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    opt.ceres.loss_function_scale = huber
    opt.ceres.solver_options.max_num_iterations = 100
    pycolmap.bundle_adjustment(rec, opt)


def filter_points(rec, max_err: float) -> int:
    """Supprime les points 3D mal conditionnés (erreur de reprojection > max_err px) après l'ajustement."""
    rec.update_point_3d_errors()
    bad = [pid for pid, p in rec.points3D.items() if not np.isfinite(p.error) or p.error > max_err]
    for pid in bad:
        rec.delete_point3D(pid)
    return len(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--feature-variant", default="undist_uwcc",
                    help="images utilisées pour les points SIFT (même géométrie que undist ; couleurs corrigées)")
    ap.add_argument("--k", type=int, default=20, help="voisines appariées par image")
    ap.add_argument("--max-angle", type=float, default=70.0)
    ap.add_argument("--seq-window", type=int, default=3)
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--rounds", nargs="*", type=float, default=[16.0, 4.0],
                    help="seuils de reprojection (px) des tours triangulation + ajustement")
    ap.add_argument("--name", default=None, help="nom du run de sortie (défaut : <run>_ba)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu",
                    help="SIFT et appariement (cpu : mêmes résultats partout)")
    args = ap.parse_args()

    run = args.run.resolve()
    meta = json.loads((run / "meta.json").read_text())
    cfg = load_config()
    seq = Sequence(Path(cfg["benchmark"]["root"]) / meta["sequence"])
    assert seq.labels == meta["labels"]
    img_dir = seq.root / args.feature_variant
    if not img_dir.is_dir():
        raise SystemExit(f"{img_dir} absent : scripts/prepare_benchmark.py --sequences {seq.name} "
                         f"--variants {args.feature_variant}")
    poses0 = np.load(run / "poses_c2w.npy")
    names = [f"{lab}.jpg" for lab in seq.labels]
    out = run.parent / (args.name or f"{run.name}_ba")
    work = out / "colmap"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    db = work / "database.db"
    t0 = time.time()

    # 1. caméra sténopé : calibration officielle ramenée à 1024 px (images undist : point principal centré)
    import cv2
    h, w = cv2.imread(str(img_dir / names[0])).shape[:2]
    cam = cfg["camera"]
    f = cam["calibration"]["f"] * w / cam["width"]
    reader = pycolmap.ImageReaderOptions(camera_model="PINHOLE", camera_params=f"{f},{f},{w / 2},{h / 2}")
    ext = pycolmap.FeatureExtractionOptions()
    ext.sift.max_num_features = args.max_features
    ext.sift.peak_threshold = 0.004        # images sous-marines peu contrastées
    pycolmap.extract_features(db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext,
                              device=getattr(pycolmap.Device, args.device))
    print(f"points SIFT : {time.time() - t0:.0f} s")

    # 2. appariement guidé par les poses du modèle
    pairs = pose_pairs(poses0, args.k, args.max_angle, args.seq_window)
    (work / "pairs.txt").write_text("".join(f"{names[i]} {names[j]}\n" for i, j in sorted(pairs)))
    pycolmap.match_image_pairs(db, pairing_options=pycolmap.ImportedPairingOptions(
        match_list_path=str(work / "pairs.txt")), device=getattr(pycolmap.Device, args.device))
    print(f"appariement de {len(pairs)} paires : {time.time() - t0:.0f} s")

    # 3. reconstruction initialisée avec les poses du modèle
    database = pycolmap.Database.open(str(db))
    cams = database.read_all_cameras()
    by_name = {im.name: im for im in database.read_all_images()}
    kps = {im.image_id: database.read_keypoints(im.image_id)[:, :2].astype(np.float64)
           for im in by_name.values()}
    database.close()
    rec = pycolmap.Reconstruction()
    for c in cams:
        rec.add_camera_with_trivial_rig(c)
    for n, T in zip(names, poses0):
        im = by_name[n]
        rec.add_image_with_trivial_frame(
            pycolmap.Image(name=n, keypoints=kps[im.image_id], camera_id=im.camera_id, image_id=im.image_id),
            to_rigid(T))

    stats = []
    for r, err in enumerate(args.rounds):
        rec = triangulate(rec, db, img_dir, work / f"tri{r}", err)
        n_pts, mre = rec.num_points3D(), rec.compute_mean_reprojection_error()
        bundle_adjust(rec, refine_focal=r > 0, huber=max(err / 4, 1.0))
        n_bad = filter_points(rec, err)
        bundle_adjust(rec, refine_focal=r > 0, huber=max(err / 4, 1.0))
        s = {"round": r, "max_reproj_px": err, "points3D": n_pts, "points_removed": n_bad,
             "reproj_before_px": round(mre, 3),
             "reproj_after_px": round(rec.compute_mean_reprojection_error(), 3),
             "mean_track_length": round(rec.compute_mean_track_length(), 2)}
        stats.append(s)
        print(s, f"{time.time() - t0:.0f} s")

    # 4. poses affinées, ramenées dans le repère et les unités du run d'origine (sans la GT)
    poses = np.stack([from_rigid(rec.find_image_with_name(n).cam_from_world()) for n in names])
    s_, R_, t_ = umeyama(poses[:, :3, 3], poses0[:, :3, 3], with_scale=True)
    poses[:, :3, 3] = apply_sim3(s_, R_, t_, poses[:, :3, 3])
    poses[:, :3, :3] = R_ @ poses[:, :3, :3]
    move = np.linalg.norm(poses[:, :3, 3] - poses0[:, :3, 3], axis=1)
    print(f"déplacement des caméras (unités du run) : médiane {np.median(move):.3f}, max {move.max():.3f}")

    np.save(out / "poses_c2w.npy", poses)
    cam = rec.cameras[cams[0].camera_id]
    shutil.copy(run / "intrinsics.npy", out / "intrinsics.npy")
    if (run / "views.npz").exists():
        dst = out / "views.npz"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(Path("..") / run.name / "views.npz")
    for f_ in ("cloud.ply", "metrics.json"):
        (out / f_).unlink(missing_ok=True)
    rec.write(work)
    for d in work.glob("tri*"):           # modèles intermédiaires des tours
        shutil.rmtree(d, ignore_errors=True)
    rec.export_PLY(str(out / "sparse_colmap.ply"))
    # profondeur des points SfM dans chaque vue (unités du run) : sert à recaler l'échelle de
    # chaque carte de profondeur du modèle (scripts/fuse_views.py)
    vi, uv, zz = [], [], []
    for k, n in enumerate(names):
        im = rec.find_image_with_name(n)
        T = im.cam_from_world().matrix()
        for p2 in im.points2D:
            if p2.has_point3D():
                vi.append(k); uv.append(p2.xy)
                zz.append((T[:, :3] @ rec.points3D[p2.point3D_id].xyz + T[:, 3])[2] * s_)
    np.savez_compressed(out / "sparse_depths.npz", view=np.array(vi, np.int32), uv=np.array(uv, np.float32),
                        depth=np.array(zz, np.float32), image_size=np.array([w, h]))
    meta["params"]["bundle_adjustment"] = {
        "source_run": str(run.relative_to(ROOT)), "feature_variant": args.feature_variant,
        "pairs": len(pairs), "rounds": stats, "focal_px_1024": cam.params[0],
        "focal_px_1024_init": f, "camera_move_median": float(np.median(move)),
        "runtime_s": round(time.time() - t0, 1)}
    meta["runtime_s"] = {**meta.get("runtime_s", {}), "bundle_adjustment": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"focale {f:.0f} -> {cam.params[0]:.0f} px (1024 px) | -> {out.relative_to(ROOT)}")
    print(f"Évaluer : poetry run python scripts/evaluate.py {out.relative_to(ROOT)}")
    if (out / "views.npz").exists():
        print(f"Nuage : poetry run python scripts/fuse_views.py {out.relative_to(ROOT)} --name {out.name}_fused")


if __name__ == "__main__":
    main()
