import numpy as np
import synthetic

from nadir import sfm


def _angle(Ra, Rb):
    return np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform([-25, -25, -6], [25, 25, 6], (300, 3))
    R1, C1 = synthetic.look_down(0, (1.5, -1)), np.array([0.0, 0, 60])
    R2, C2 = synthetic.look_down(7, (-2, 0.5)), np.array([18.0, 4, 62])
    return X, (R1, -R1 @ C1), (R2, -R2 @ C2)


def test_relative_pose_exact_on_noiseless_data():
    X, (R1, t1), (R2, t2) = _scene()
    xn1, _ = sfm.project_points(R1, t1, X)
    xn2, _ = sfm.project_points(R2, t2, X)
    R, t, inl = sfm.relative_pose(xn1, xn2, 1e-6)
    R_true = R2 @ R1.T
    t_true = t2 - R_true @ t1
    assert inl.all()
    assert _angle(R, R_true) < 1e-6
    assert np.arccos(np.clip(t @ t_true / np.linalg.norm(t_true), -1, 1)) < 1e-6


def test_dlt_triangulation_exact():
    X, (R1, t1), (R2, t2) = _scene(1)
    xn = np.stack([sfm.project_points(R1, t1, X)[0], sfm.project_points(R2, t2, X)[0]], 1)
    P = np.stack([np.hstack([R1, t1[:, None]]), np.hstack([R2, t2[:, None]])])
    assert np.abs(sfm.triangulate(P, xn) - X).max() < 1e-6
    # a third, missing view must not change the answer
    P3 = np.concatenate([P, P[:1]])
    xn3 = np.concatenate([xn, np.full((len(X), 1, 2), 99.0)], 1)
    valid = np.array([[True, True, False]] * len(X))
    assert np.abs(sfm.triangulate(P3, xn3, valid) - X).max() < 1e-6
