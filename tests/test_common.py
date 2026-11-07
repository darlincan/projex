"""Tests de cohérence des outils communs.  Lancer : poetry run python tests/test_common.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uw_recon.metrics import pose_metrics, umeyama  # noqa: E402
from uw_recon.preprocess import VARIANTS  # noqa: E402
from uw_recon.uwsim import simulate_flat_port, simulate_underwater  # noqa: E402


def random_traj(n=30, seed=0):
    rng = np.random.default_rng(seed)
    P = np.tile(np.eye(4), (n, 1, 1))
    P[:, :3, :3] = Rotation.random(n, random_state=seed).as_matrix()
    P[:, :3, 3] = np.cumsum(rng.normal(0, 0.3, (n, 3)), 0)
    return P


def test_sim3_invariance():
    gt = random_traj()
    S = np.eye(4)
    S[:3, :3] = Rotation.random(random_state=1).as_matrix()
    S[:3, 3] = [5, -2, 1]
    scale = 0.37
    pred = S @ gt                     # changement de repère rigide...
    pred[:, :3, 3] *= scale           # ... et d'échelle : doit donner une erreur nulle
    m = pose_metrics(pred, gt)
    assert m["ate_rmse_m"] < 1e-9, m["ate_rmse_m"]
    assert abs(m["sim3_scale"] - 1 / scale) < 1e-9
    assert m["mAA@30"] == 1.0 and m["RRA@5"] == 1.0 and m["RTA@5"] == 1.0
    assert m["rpe_trans_m"] < 1e-9


def test_noise_detected():
    gt = random_traj()
    pred = gt.copy()
    pred[:, :3, 3] += np.random.default_rng(0).normal(0, 0.1, (len(gt), 3))
    m = pose_metrics(pred, gt)
    assert 0.05 < m["ate_rmse_m"] < 0.2, m["ate_rmse_m"]


def test_umeyama():
    x = np.random.default_rng(0).normal(size=(50, 3))
    R = Rotation.random(random_state=3).as_matrix()
    s, R2, t = umeyama(x, 2.0 * x @ R.T + 1.0)
    assert abs(s - 2) < 1e-9 and np.allclose(R2, R) and np.allclose(t, 1.0)


def test_preprocess_and_sim():
    rng = np.random.default_rng(0)
    img = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    for f in VARIANTS.values():
        assert f(img).shape == img.shape and f(img).dtype == np.uint8
    depth = np.full((96, 128), 3.0, np.float32)
    out = simulate_underwater(img, depth, rng=rng)
    assert out.shape == img.shape and out.dtype == np.uint8
    # loin => l'image converge vers la couleur de l'eau (contraste réduit)
    far = simulate_underwater(img, depth * 30, water="turbid", rng=rng, marine_snow=False)
    assert far.std() < img.std()
    K = np.array([[100, 0, 64], [0, 100, 48], [0, 0, 1]], float)
    _, d2, K2 = simulate_flat_port(img, depth, K)
    assert d2.shape == depth.shape and abs(K2[0, 0] / K[0, 0] - 1.333) < 0.03


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK  {name}")
